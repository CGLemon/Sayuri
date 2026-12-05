import logging
from itertools import repeat

import torch

# Ported from KataGo's python/muon/muon.py (see LICENSE in this directory), with the weight
# decay floor of later KataGo versions and per-head splitting added.

def zeropower_via_newtonschulz5(G, steps: int):
    # The quintic coefficients maximize the slope at zero instead of converging to UV^T. The
    # result is closer to US'V^T with S'_ii ~ Uniform(0.5, 1.5), which does not hurt training.
    assert G.ndim >= 2
    a, b, c = (3.4445, -4.7750,  2.0315)
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

# Coefficients from https://arxiv.org/abs/2505.16932, damped below for numerical stability.
_POLAR_EXPRESS_COEFFS = [
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
]
_POLAR_EXPRESS_COEFFS = [
    (a / 1.01, b / 1.01**3, c / 1.01**5)
    for (a, b, c) in _POLAR_EXPRESS_COEFFS[:-1]
] + [_POLAR_EXPRESS_COEFFS[-1]]

def zeropower_via_polar_express(G, steps: int):
    assert G.ndim >= 2
    X = G.bfloat16()
    if G.size(-2) > G.size(-1):
        X = X.mT

    # Ensure spectral norm is at most 1
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)
    hs = _POLAR_EXPRESS_COEFFS[:steps] + list(
        repeat(_POLAR_EXPRESS_COEFFS[-1], steps - len(_POLAR_EXPRESS_COEFFS))
    )
    for a, b, c in hs:
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if G.size(-2) > G.size(-1):
        X = X.mT
    return X

def _aurora_polar(update, ns_steps=5, pp_iterations=2, pp_beta=0.5, eps=1e-7, use_polar_express=False):
    # Leverage-uniform polar factor of Aurora, see https://tilderesearch.com/blog/aurora. A
    # non-square matrix is preconditioned to equal row norms before the polar step, which keeps
    # MLP neurons from dying.
    m, n = update.size(-2), update.size(-1)
    if m == n:
        if use_polar_express:
            return zeropower_via_polar_express(update, steps=ns_steps)
        else:
            return zeropower_via_newtonschulz5(update, steps=ns_steps)

    transposed = m < n
    if transposed:
        update = update.mT
        m, n = n, m

    G32 = update.to(torch.float32)
    target_row_sq = n / m
    row_norm = G32.norm(dim=-1, keepdim=True).clamp_(min=eps)
    D = 1.0 / row_norm
    for k in range(pp_iterations):
        scaled = D * G32
        if use_polar_express:
            U = zeropower_via_polar_express(scaled, steps=ns_steps)
        else:
            U = zeropower_via_newtonschulz5(scaled, steps=ns_steps)
        if k < pp_iterations - 1:
            row_sq = U.to(torch.float32).pow(2).sum(dim=-1, keepdim=True).clamp_(min=eps * eps)
            D = D * (target_row_sq / row_sq).pow(pp_beta)

    if transposed:
        U = U.mT
    return U

def adam_update(grad, buf1, buf2, step, betas, eps):
    buf1.lerp_(grad, 1 - betas[0])
    buf2.lerp_(grad.square(), 1 - betas[1])
    buf1c = buf1 / (1 - betas[0]**step)
    buf2c = buf2 / (1 - betas[1]**step)
    return buf1c / (buf2c.sqrt() + eps)

zeropower_via_newtonschulz5_compiled = torch.compile(zeropower_via_newtonschulz5)
zeropower_via_polar_express_compiled = torch.compile(zeropower_via_polar_express)
_aurora_polar_compiled = torch.compile(_aurora_polar)

class MuonWithAuxAdam(torch.optim.Optimizer):
    # split_specs maps a Muon parameter to (num_splits, split_dim), e.g. one block per attention
    # head, and each block is orthogonalized on its own.
    #
    # Without use_batched_muon_ns nothing is compiled, for setups where torch.compile does not work.
    def __init__(self, param_groups, adam_betas=(0.95, 0.995), adam_eps=1e-6,
                 use_aurora=False, aurora_pp_iterations=2, aurora_pp_beta=0.5, aurora_eps=1e-7,
                 ns_steps=5, use_polar_express=True,
                 use_batched_muon_ns=True, use_foreach_aux_adam=True, muon_ns_batch_size=32,
                 split_specs=None):
        self.use_aurora = use_aurora
        self.aurora_pp_iterations = aurora_pp_iterations
        self.aurora_pp_beta = aurora_pp_beta
        self.aurora_eps = aurora_eps
        self.ns_steps = ns_steps
        self.use_polar_express = use_polar_express
        self.use_batched_muon_ns = use_batched_muon_ns
        self.use_foreach_aux_adam = use_foreach_aux_adam
        self.muon_ns_batch_size = int(muon_ns_batch_size)
        if self.use_batched_muon_ns and self.muon_ns_batch_size <= 0:
            raise ValueError(f"MuonNsBatchSize must be positive, got {self.muon_ns_batch_size}")
        # Not saved in the state dict, so the caller sets the floors again at every startup.
        self.weight_decay_floor_norms = {}
        for group in param_groups:
            assert "use_muon" in group
            if group["use_muon"]:
                group["lr"] = group.get("lr", 0.02)
                group["momentum"] = group.get("momentum", 0.95)
                group["weight_decay"] = group.get("weight_decay", 0)
            else:
                group["lr"] = group.get("lr", 3e-4)
                group["betas"] = group.get("betas", adam_betas)
                group["eps"] = group.get("eps", adam_eps)
                group["weight_decay"] = group.get("weight_decay", 0)
        super().__init__(param_groups, dict())

        muon_params = set()
        for group in self.param_groups:
            if group["use_muon"]:
                for p in group["params"]:
                    if p.ndim not in (2, 4):
                        raise ValueError(f"Muon needs 2D or 4D parameters, got shape {tuple(p.shape)}")
                    muon_params.add(p)
        self.split_specs = dict(split_specs) if split_specs else {}
        for p, (num_splits, split_dim) in self.split_specs.items():
            if p not in muon_params or p.ndim != 2 or p.shape[split_dim] % num_splits != 0:
                raise ValueError(
                    f"Cannot split the parameter of shape {tuple(p.shape)} into {num_splits} blocks"
                    f" along dim {split_dim}, it must be a 2D Muon parameter divisible by the blocks"
                )

    def load_state_dict(self, state_dict):
        # A state dict whose groups or tensor shapes do not match these parameters came from
        # another network or optimizer. Momentum and Adam moments are short-lived, so drop them
        # and start fresh instead of failing. torch also takes each group's group_name and
        # use_muon from the state dict by position, so those must match as well.
        saved_groups = state_dict["param_groups"]
        if len(saved_groups) != len(self.param_groups) or any(
            len(saved["params"]) != len(group["params"])
            or saved.get("group_name") != group.get("group_name")
            or saved.get("use_muon") != group.get("use_muon")
            for saved, group in zip(saved_groups, self.param_groups)
        ):
            logging.warning(
                "Optimizer state dict has a different parameter group layout than this optimizer,"
                " dropping optimizer state"
            )
            return
        param_of_id = {}
        for saved, group in zip(saved_groups, self.param_groups):
            for param_id, p in zip(saved["params"], group["params"]):
                param_of_id[param_id] = p
        for param_id, state in state_dict["state"].items():
            p = param_of_id.get(param_id)
            if p is None:
                logging.warning(f"Optimizer state refers to unknown parameter id {param_id}, dropping optimizer state")
                return
            for key, value in state.items():
                if not isinstance(value, torch.Tensor):
                    continue
                if tuple(value.shape) != tuple(p.shape):
                    logging.warning(
                        f"Optimizer state {key} of shape {tuple(value.shape)} does not match its parameter of shape "
                        f"{tuple(p.shape)}, dropping optimizer state"
                    )
                    return
        super().load_state_dict(state_dict)

    def set_weight_decay_floor_norms(self, floor_norms):
        params = set()
        for group in self.param_groups:
            params.update(group["params"])
        for p in floor_norms:
            if p not in params:
                raise ValueError("Weight decay floor given for a tensor that is not an optimizer parameter")
        self.weight_decay_floor_norms = {p: float(f) for p, f in floor_norms.items() if float(f) > 0.0}

    def _apply_updates_with_weight_decay(self, params, updates, lr, weight_decay):
        # p -= lr * (update + d * p). d is weight_decay for a plain parameter, and
        # weight_decay * max(0, r - floor) / r per output channel of norm r for a parameter with
        # a floor, so that an unused channel never decays to zero, which Muon cannot recover from.
        #
        # The decay is folded into the update instead of p *= 1 - lr * weight_decay, because
        # that factor rounds to 1 in fp32 when lr * weight_decay is below about 3e-8, as it is
        # during warmup and at the end of the schedule.
        if len(params) == 0:
            return
        updates = [u if u.dtype == p.dtype else u.to(p.dtype) for p, u in zip(params, updates)]
        if weight_decay != 0.0:
            if len(self.weight_decay_floor_norms) == 0:
                torch._foreach_add_(updates, params, alpha=weight_decay)
            else:
                is_floored = [p.dim() >= 2 and p in self.weight_decay_floor_norms for p in params]
                plain_params = [p for p, f in zip(params, is_floored) if not f]
                plain_updates = [u for u, f in zip(updates, is_floored) if not f]
                floored_params = [p for p, f in zip(params, is_floored) if f]
                floored_updates = [u for u, f in zip(updates, is_floored) if f]
                if len(plain_params) > 0:
                    torch._foreach_add_(plain_updates, plain_params, alpha=weight_decay)
                if len(floored_params) > 0:
                    floors = [self.weight_decay_floor_norms[p] for p in floored_params]
                    norms = [
                        torch.linalg.vector_norm(p, dim=tuple(range(1, p.dim())), dtype=torch.float32)
                        for p in floored_params
                    ]
                    fractions = torch._foreach_sub(norms, floors)
                    torch._foreach_clamp_min_(fractions, 0.0)
                    torch._foreach_clamp_min_(norms, floors)
                    torch._foreach_div_(fractions, norms)
                    torch._foreach_mul_(fractions, weight_decay)
                    torch._foreach_addcmul_(floored_updates, floored_params, [
                        f.to(p.dtype).view(-1, *([1] * (p.dim() - 1))) for f, p in zip(fractions, floored_params)
                    ])
        torch._foreach_add_(params, updates, alpha=-lr)

    def _ensure_muon_state(self, p):
        # A parameter without a gradient still takes its momentum and weight decay step.
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        state = self.state[p]
        if len(state) == 0:
            state["momentum_buffer"] = torch.zeros_like(p)
        return state

    def _update_scale(self, rows, cols):
        # Matches the RMS of the orthogonalized update to that of an AdamW update.
        return (0.1825 if self.use_polar_express else 0.2) * max(rows, cols)**0.5

    def _orthogonalize(self, stacked):
        if self.use_aurora:
            polar = _aurora_polar_compiled if self.use_batched_muon_ns else _aurora_polar
            return polar(
                stacked, ns_steps=self.ns_steps, pp_iterations=self.aurora_pp_iterations,
                pp_beta=self.aurora_pp_beta, eps=self.aurora_eps, use_polar_express=self.use_polar_express,
            )
        if self.use_polar_express:
            zeropower = zeropower_via_polar_express_compiled if self.use_batched_muon_ns else zeropower_via_polar_express
        else:
            zeropower = zeropower_via_newtonschulz5_compiled if self.use_batched_muon_ns else zeropower_via_newtonschulz5
        return zeropower(stacked, steps=self.ns_steps)

    def _step_muon_group(self, group):
        params = group["params"]
        if len(params) == 0:
            return
        states = [self._ensure_muon_state(p) for p in params]

        # Nesterov momentum.
        grads = [p.grad for p in params]
        momenta = [state["momentum_buffer"] for state in states]
        torch._foreach_lerp_(momenta, grads, 1 - group["momentum"])
        torch._foreach_lerp_(grads, momenta, group["momentum"])

        # Orient every block wide, so that a tall matrix and its transpose share a stack.
        entries_by_shape = {}
        blocks_of = {}
        for p in params:
            matrix = p.grad.view(len(p.grad), -1) if p.grad.ndim == 4 else p.grad
            num_splits, split_dim = self.split_specs.get(p, (1, 0))
            blocks = matrix.chunk(num_splits, dim=split_dim) if num_splits > 1 else (matrix,)
            blocks_of[p] = [None] * len(blocks)
            for index, block in enumerate(blocks):
                transposed = block.shape[0] > block.shape[1]
                wide = block.mT if transposed else block
                key = (wide.device, wide.dtype, wide.shape[0], wide.shape[1])
                entries_by_shape.setdefault(key, []).append((p, index, wide, transposed))

        batch_size = self.muon_ns_batch_size if self.use_batched_muon_ns else 1
        for entries in entries_by_shape.values():
            for begin in range(0, len(entries), batch_size):
                chunk = entries[begin:begin + batch_size]
                stacked = torch.stack([wide for _, _, wide, _ in chunk], dim=0)
                orthogonalized = self._orthogonalize(stacked)
                scale = self._update_scale(orthogonalized.shape[-2], orthogonalized.shape[-1])
                scaled = orthogonalized.to(chunk[0][0].dtype) * scale
                for (p, index, _, transposed), update in zip(chunk, scaled.unbind(dim=0)):
                    blocks_of[p][index] = update.mT if transposed else update

        updates = []
        for p in params:
            blocks = blocks_of[p]
            update = torch.cat(blocks, dim=self.split_specs[p][1]) if len(blocks) > 1 else blocks[0]
            updates.append(update.reshape(p.shape).to(p.dtype))
        self._apply_updates_with_weight_decay(params, updates, group["lr"], group["weight_decay"])

    def _ensure_adam_state(self, p):
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        state = self.state[p]
        if len(state) == 0:
            state["exp_avg"] = torch.zeros_like(p)
            state["exp_avg_sq"] = torch.zeros_like(p)
            state["step"] = 0
        return state

    def _step_adam_group(self, group):
        if self.use_foreach_aux_adam:
            self._step_adam_group_foreach(group)
            return
        for p in group["params"]:
            state = self._ensure_adam_state(p)
            state["step"] += 1
            update = adam_update(p.grad, state["exp_avg"], state["exp_avg_sq"],
                                 state["step"], group["betas"], group["eps"])
            self._apply_updates_with_weight_decay([p], [update], group["lr"], group["weight_decay"])

    def _step_adam_group_foreach(self, group):
        entries_by_step = {}
        for p in group["params"]:
            state = self._ensure_adam_state(p)
            state["step"] += 1
            entries_by_step.setdefault(state["step"], []).append((
                p, p.grad, state["exp_avg"], state["exp_avg_sq"],
            ))

        beta1, beta2 = group["betas"]
        adam_lr = group["lr"]
        for step, entries in entries_by_step.items():
            params, grads, exp_avgs, exp_avg_sqs = map(list, zip(*entries))
            torch._foreach_lerp_(exp_avgs, grads, 1 - beta1)
            grads_sq = torch._foreach_mul(grads, grads)
            torch._foreach_lerp_(exp_avg_sqs, grads_sq, 1 - beta2)

            bias_correction1 = 1 - beta1**step
            bias_correction2_sqrt = (1 - beta2**step) ** 0.5
            denominators = torch._foreach_sqrt(exp_avg_sqs)
            torch._foreach_div_(denominators, bias_correction2_sqrt)
            torch._foreach_add_(denominators, group["eps"])
            updates = torch._foreach_div(exp_avgs, denominators)

            # The bias correction goes into the step size, so the weight decay is scaled up by
            # the same factor to keep the decay per step at adam_lr * weight_decay.
            self._apply_updates_with_weight_decay(
                params, updates, adam_lr / bias_correction1, group["weight_decay"] * bias_correction1
            )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                self._step_muon_group(group)
            else:
                self._step_adam_group(group)
        return loss
