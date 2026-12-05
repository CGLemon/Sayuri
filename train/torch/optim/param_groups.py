import math

import torch.nn as nn

from network.module import BroadcastDepthwiseConv2d, MultiHeadAttention

MUON_GROUPS = ("normal", "normal_attn")

# The prefixes follow the attribute names in Network.
_ADAM_PREFIXES = (
    ("input_conv.", "input"),
    ("policy_", "output"),
    ("pol_", "output"),
    ("value_", "value"),
    ("ownership_", "value"),
)

def _get_group_name(name, module, leaf, attention_specs):
    for prefix, group_name in _ADAM_PREFIXES:
        if name.startswith(prefix):
            return group_name if leaf in ("weight", "gamma") else group_name + "_noreg"
    if not name.startswith("residual_tower."):
        raise ValueError(f"No parameter group for {name}")

    param = getattr(module, leaf)
    if param in attention_specs:
        return "normal_attn"
    if leaf == "weight" and (isinstance(module, nn.Linear) or (isinstance(module, nn.Conv2d) and module.groups == 1)):
        return "normal"
    # A depthwise filter is one independent k x k vector per channel, which Muon would mix.
    if leaf == "weight" and isinstance(module, BroadcastDepthwiseConv2d):
        return "normal_dw"
    if leaf == "gamma":
        return "normal_gamma"
    # Biases, betas, RMSNorm weights and RoPE frequencies.
    return "noreg"

def build_param_groups(net, split_heads):
    attention_specs = {}
    for module in net.modules():
        if isinstance(module, MultiHeadAttention):
            for proj in (module.q_proj, module.k_proj, module.v_proj):
                attention_specs[proj.linear.weight] = (module.num_heads, 0)
            attention_specs[module.out_proj.linear.weight] = (module.num_heads, 1)

    params_of = {}
    for module_name, module in net.named_modules():
        for leaf, param in module.named_parameters(recurse=False):
            name = f"{module_name}.{leaf}" if module_name else leaf
            group_name = _get_group_name(name, module, leaf, attention_specs)
            params_of.setdefault(group_name, []).append(param)

    param_groups = [
        { "params": params, "group_name": group_name, "use_muon": group_name in MUON_GROUPS }
        for group_name, params in params_of.items()
    ]
    split_specs = attention_specs if split_heads else {}
    return param_groups, split_specs

def get_group_lr(group_name, lr, cfg):
    # KataGo's factors, plus separate ones for the value head.
    if group_name in MUON_GROUPS:
        return lr * 2.0
    factor = {
        "input": 1.0,
        "input_noreg": cfg.noreg_lr_factor,
        "normal_dw": 1.0,
        "normal_gamma": 1.0,
        "noreg": cfg.noreg_lr_factor,
        "output": cfg.head_lr_factor,
        "output_noreg": cfg.head_lr_factor * cfg.noreg_lr_factor,
        "value": cfg.value_lr_factor,
        "value_noreg": cfg.value_lr_factor * cfg.value_noreg_lr_factor,
    }[group_name]
    return lr * factor * cfg.muon_adam_lr_factor

def get_group_weight_decay(group_name, cfg):
    # KataGo's constants for fixup networks, used here for every network.
    scale = math.sqrt(cfg.batchsize / 256.0)
    if group_name == "input":
        return 0.005 * scale * cfg.input_wd_factor
    if group_name == "normal":
        return 0.005 * scale * cfg.normal_wd_factor
    if group_name == "normal_attn":
        return 0.0025 * scale * cfg.normal_attn_wd_factor
    if group_name in ("normal_dw", "normal_gamma", "output", "value"):
        return 0.005 * scale
    if group_name in ("input_noreg", "noreg", "output_noreg", "value_noreg"):
        return 1e-8 * scale
    raise ValueError(f"No weight decay for the parameter group {group_name}")

def get_weight_decay_floor_norms(net, wd_floor_fraction):
    # Must run on the freshly initialized network, before a checkpoint is loaded into it.
    floors = {}
    for param in net.parameters():
        if param.dim() not in (2, 4) or param.shape[0] < 2 or param[0].numel() < 2:
            continue
        init_rms = param.detach().float().pow(2).mean().sqrt().item()
        floor = wd_floor_fraction * init_rms * math.sqrt(param[0].numel())
        if floor > 0.0:
            floors[param] = floor
    return floors
