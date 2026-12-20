import torch
import torch.nn.functional as F
import time, math, os, sys, json
import argparse

from common.config import Config
from network import Network

from torch.nn import DataParallel
from common.status_dict import StatusDict
from optim.muon import MuonWithAuxAdam
from optim.param_groups import (
    build_param_groups,
    get_group_lr,
    get_group_weight_decay,
    get_weight_decay_floor_norms,
)
from dataset.lazy_loader import LazyLoader, LoaderFlag
from dataset.stream import (
    DATA_FILE_SUFFIX,
    gather_filenames,
    StreamLoader,
    StreamParser,
    BatchGenerator,
)

def stderr_write(val):
    sys.stderr.write(val)
    sys.stderr.flush()

def stdout_write(val):
    sys.stdout.write(val)
    sys.stdout.flush()

class TrainingPipe():
    def __init__(self, cfg):
        self.cfg = cfg

        # The mini-batch size, update the network per batch size
        self.batchsize =  cfg.batchsize

        # The marco batch size and factor, (marco batch size) * factor = batch size
        self.macrobatchsize = cfg.macrobatchsize
        self.macrofactor = cfg.macrofactor

        # Number of cpu for the 'DataLoader'.
        self.num_workers = cfg.num_workers
        self.train_dir = cfg.train_dir
        self.validation_dir = cfg.validation_dir

        # How many last chunks do we load?
        self.num_chunks = cfg.num_chunks
        self.chunks_increasing_c = cfg.chunks_increasing_c
        self.chunks_increasing_scale = cfg.chunks_increasing_scale
        self.chunks_increasing_alpha = cfg.chunks_increasing_alpha
        self.chunks_increasing_beta = cfg.chunks_increasing_beta
        self.add_to_total_chunks = cfg.add_to_total_chunks
        self.num_all_chunks = 0

        # The stpes of storing the last model and validating it per epoch.
        self.steps_per_epoch =  cfg.steps_per_epoch

        # Report the information per this steps.
        self.verbose_steps = max(100, cfg.verbose_steps)

        self.validation_steps = cfg.validation_steps

        # Lazy loader options.
        self.train_buffer_size = self.cfg.buffersize
        self.validation_buffer_size = self.train_buffer_size // 4
        self.down_sample_rate = cfg.down_sample_rate

        # Steps information
        self.current_steps = 0
        self.max_steps_per_running = cfg.max_steps_per_running
        self.max_steps = self.max_steps_per_running + self.current_steps
        self.current_samples = 0

        # Which optimizer do we use?
        self.opt_name = cfg.optimizer

        # Optimizer's parameters.
        self.weight_decay = cfg.weight_decay
        self.lr_schedule = cfg.lr_schedule
        self.curr_lr = None
        if self.opt_name in ("Muon", "Aurora"):
            self.gnorm_cap = 11000.0 * math.sqrt(self.batchsize / 256.0) * cfg.gnorm_clip_scale
        else:
            self.gnorm_cap = 10000.0

        # The training device.
        self.use_gpu = cfg.use_gpu
        self.device = torch.device("cuda") if self.use_gpu else torch.device("cpu")
        self.use_fp16 = cfg.use_fp16
        self.scaler = torch.amp.GradScaler("cuda") if self.use_fp16 else None
        self.net = Network(cfg)
        self.net.train()
        self.netname_postfix = cfg.netname_postfix

        # The Store root directory.
        self.store_path = cfg.store_path
        self._status_dict = StatusDict()

        # The SWA setting.
        self.swa_count = 0
        self.swa_max_count = self.cfg.swa_max_count
        self.swa_steps = self.cfg.swa_steps
        self.swa_net = Network(cfg)
        self.swa_net.eval()

        # Warm up steps.
        self.warmup_steps = self.cfg.warmup_steps

        # The sample rate factor for policy
        self.policy_surprise_factor = self.cfg.policy_surprise_factor

        self._setup()

    def _setup(self):
        self.module = self.net # linking

        if self.use_gpu:
            self.net = self.net.to(self.device)
            self.net = DataParallel(self.net) 
            self.module  = self.net.module
            self.swa_net = self.swa_net.to(self.device)

        # Copy the initial weights.
        self.swa_net.accumulate_swa(self.module, 0)

        init_lr = self._get_lr_schedule(0)

        self.opt = None
        if self.opt_name == "Adam":
            self.opt = torch.optim.Adam(
                self.net.parameters(),
                lr=init_lr,
                weight_decay=self.weight_decay,
            )
        elif self.opt_name == "AdamW":
            self.opt = torch.optim.AdamW(
                self.net.parameters(),
                lr=init_lr,
                weight_decay=self.weight_decay,
            )
        elif self.opt_name == "SGD":
            self.opt = torch.optim.SGD(
                self.net.parameters(),
                lr=init_lr,
                momentum=0.9,
                nesterov=True,
                weight_decay=self.weight_decay,
            )
        elif self.opt_name in ("Muon", "Aurora"):
            param_groups, split_specs = build_param_groups(self.module, self.cfg.muon_split_heads)
            self.opt = MuonWithAuxAdam(
                param_groups,
                use_aurora=self.opt_name == "Aurora",
                use_batched_muon_ns=self.cfg.use_batched_muon_ns,
                use_foreach_aux_adam=self.cfg.use_foreach_aux_adam,
                muon_ns_batch_size=self.cfg.muon_ns_batch_size,
                split_specs=split_specs,
            )
            if self.cfg.wd_floor_fraction is not None:
                self.opt.set_weight_decay_floor_norms(
                    get_weight_decay_floor_norms(self.module, self.cfg.wd_floor_fraction))
        else:
            raise Exception("Invalid optimizer name.")

        # create workspace
        if not os.path.isdir(self.store_path):
            os.makedirs(self.store_path)

        self.weights_path = os.path.join(self.store_path, "weights")
        if not os.path.isdir(self.weights_path):
            os.mkdir(self.weights_path)

        self.swa_weights_path = os.path.join(self.store_path, "swa")
        if not os.path.isdir(self.swa_weights_path):
            os.mkdir(self.swa_weights_path)

        self.checkpoint_path = os.path.join(self.store_path, "checkpoint")
        if not os.path.isdir(self.checkpoint_path):
            os.mkdir(self.checkpoint_path)

        info_file = os.path.join(self.store_path, "info.txt")
        with open(info_file, 'w') as f:
            f.write(self.module.get_simple_info())

        self._loss_weight_dict = {
            "soft" : self.cfg.soft_loss_weight
        }

    def _get_lr_schedule(self, num_steps):
        # Get the current learning rate from schedule.
        curr_lr = 0.2
        for s, lr in self.lr_schedule:
            if s <= num_steps:
                curr_lr = lr
            else:
                break

        if self.warmup_steps > 0 and num_steps < self.warmup_steps:
            curr_lr = curr_lr * ((num_steps+1)/self.warmup_steps)
        return curr_lr

    def _update_lr_and_wd(self):
        self.curr_lr = self._get_lr_schedule(self.current_steps)
        for param in self.opt.param_groups:
            if self.opt_name in ("Muon", "Aurora"):
                param["lr"] = get_group_lr(param["group_name"], self.curr_lr, self.cfg)
                param["weight_decay"] = get_group_weight_decay(param["group_name"], self.cfg)
            else:
                param["lr"] = self.curr_lr
                param["weight_decay"] = self.weight_decay

    def _load_current_status(self):
        sort_fn = os.path.getmtime
        files = gather_filenames(self.checkpoint_path, 1, sort_key_fn=sort_fn)
        if len(files) == 0:
            self._status_dict.clear()
        else:
            checkpoint = files.pop()
            self._status_dict.load(checkpoint, device=torch.device("cpu"))
        self._status_dict.load_module(StatusDict.MODEL_KEY, self.module)
        self._status_dict.load_module(StatusDict.SWA_KEY, self.swa_net)
        self._status_dict.load_module(StatusDict.OPTIM_KEY,self.opt)

        self.current_samples = self._status_dict.fancy_get(StatusDict.SAMPLES_KEY)
        self.current_steps = self._status_dict.fancy_get(StatusDict.STEPS_KEY)
        self.module.update_parameters(self.current_steps)

        self.swa_count = self._status_dict.fancy_get(StatusDict.SWA_COUNT_KEY)
        self._update_lr_and_wd()
        self.max_steps = self.max_steps_per_running + self.current_steps
        stdout_write("Current steps is {}. Will stop the training at {}.\n".format(self.current_steps, self.max_steps))

    def _save_current_status(self):
        self._validate_the_last_model()
        netname = "{}{}".format(self.module.get_name(), self.netname_postfix)
        status = "{}-s{}-c{}".format(netname, self.current_steps, self.num_all_chunks)
        if not self.num_chunks is None:
            status += "-w{}".format(self.num_chunks)

        checkpoint = os.path.join(
            self.checkpoint_path, "{}-status.pt".format(status))
        self._status_dict.set_module(StatusDict.MODEL_KEY, self.module)
        self._status_dict.set_module(StatusDict.SWA_KEY, self.swa_net)
        self._status_dict.set_module(StatusDict.OPTIM_KEY, self.opt)
        self._status_dict.fancy_set(StatusDict.STEPS_KEY, self.current_steps)
        self._status_dict.fancy_set(StatusDict.SAMPLES_KEY, self.current_samples)
        self._status_dict.fancy_set(StatusDict.SWA_COUNT_KEY, self.swa_count)
        self._status_dict.fancy_set(StatusDict.JSON_KEY, self.cfg.json_str)
        self._status_dict.save(checkpoint)

        weights_name = os.path.join(
            self.weights_path, "{}.bin.txt".format(status))
        cpu_module = self.module.to("cpu")
        cpu_module.transfer_to_bin(weights_name)

        swa_weights_name = os.path.join(
            self.swa_weights_path, "{}-swa.bin.txt".format(status))
        cpu_swa_net = self.swa_net.to("cpu")
        cpu_swa_net.transfer_to_bin(swa_weights_name)

        if self.use_gpu:
            self.module = self.module.to(self.device)
            self.swa_net = self.swa_net.to(self.device)

    def _init_loader(self):
        def compute_window_size(N, c=5000, scale=1.0, alpha=0.75, beta=0.4):
            return round(scale * c * (1 + beta * (math.pow(N/c, alpha) - 1) / alpha))

        self._stream_loader = StreamLoader()
        self._stream_parser = StreamParser(self.down_sample_rate, self.policy_surprise_factor)
        self._batch_gen = BatchGenerator(self.cfg.boardsize, self.cfg.input_channels)

        self.num_all_chunks = len(gather_filenames(self.train_dir, suffix=DATA_FILE_SUFFIX)) + self.add_to_total_chunks
        if not self.chunks_increasing_c is None:
            # Compute the best window size for self-play learning. The formula is based on
            # "Accelerating Self-Play Learning in Go". Please see the formula here,
            # https://arxiv.org/abs/1902.10565v5
            num_chunks_for_window = compute_window_size(
                N = self.num_all_chunks,
                c = self.chunks_increasing_c,
                scale = self.chunks_increasing_scale,
                alpha = self.chunks_increasing_alpha,
                beta = self.chunks_increasing_beta
            )
            num_chunks_upper = self.num_all_chunks \
                if self.num_chunks is None else min(self.num_all_chunks, self.num_chunks)
            self.num_chunks = min(num_chunks_upper, num_chunks_for_window)
        sort_fn = os.path.getmtime
        chunks = gather_filenames(self.train_dir, self.num_chunks, sort_fn, suffix=DATA_FILE_SUFFIX)

        stdout_write("Load the last {} chunks from all {} chunks...\n".format(len(chunks), self.num_all_chunks))

        self.train_flag = LoaderFlag()
        self.train_lazy_loader = LazyLoader(
            filenames = chunks,
            stream_loader = self._stream_loader,
            stream_parser = self._stream_parser,
            batch_generator = self._batch_gen,
            num_workers = self.num_workers,
            buffer_size = self.train_buffer_size,
            batch_size = self.macrobatchsize,
            flag = self.train_flag
        )
        # Try to get the first batch, be sure that the loader is ready.
        batch = next(self.train_lazy_loader)

        if self.validation_dir and os.path.isdir(self.validation_dir):
            self.validation_flag = LoaderFlag()
            self.validation_lazy_loader = LazyLoader(
                filenames = gather_filenames(self.validation_dir, len(chunks), sort_fn, suffix=DATA_FILE_SUFFIX),
                stream_loader = self._stream_loader,
                stream_parser = self._stream_parser,
                batch_generator = self._batch_gen,
                num_workers = max(1, round(0.25 * self.num_workers)),
                buffer_size = self.validation_buffer_size,
                batch_size = self.macrobatchsize,
                flag = self.validation_flag
            )
            # Try to get the first batch, be sure that the loader is ready.
            batch = next(self.validation_lazy_loader)
            self.validation_flag.set_suspend_flag()
        else:
            self.validation_dir = None
            self.validation_lazy_loader = None

    def _break_loader(self):
        self.train_flag.set_stop_flag()
        try:
            _, _ = self._gather_data_from_loader(True)
        except StopIteration:
            pass

        if self.validation_lazy_loader:
            self.validation_flag.set_stop_flag()
            try:
                _, _ = self._gather_data_from_loader(False)
            except StopIteration:
                pass

    def _get_new_running_loss_dict(self, all_loss_dict):
        running_loss_dict = dict()
        running_loss_dict["steps"] = 0
        for k, v in all_loss_dict.items():
            running_loss_dict[k] = 0
        return running_loss_dict

    def _accumulate_loss(self, running_loss_dict, all_loss_dict):
        for k, v in all_loss_dict.items():
            running_loss_dict[k] += v.item()
        running_loss_dict["steps"] += 1./self.macrofactor
        return running_loss_dict

    def _handle_loss(self, all_loss_dict):
        for k, v in all_loss_dict.items():
            v /= self.macrofactor
        loss = all_loss_dict["loss"]
        return loss, all_loss_dict

    def _get_current_info(self, speed, running_loss_dict):
        info = str()
        info += "[steps: {}, samples: {}, speed: {:.2f}, learning rate: {}, batch size: {}] ->".format(
                    self.current_steps,
                    self.current_samples,
                    speed,
                    self.curr_lr,
                    self.batchsize)
        steps = running_loss_dict["steps"]
        info += " all loss: {:.4f},".format(running_loss_dict["loss"]/steps)
        info += " prob loss: {:.4f},".format(running_loss_dict["prob_loss"]/steps)
        info += " aux prob loss: {:.4f},".format(running_loss_dict["aux_prob_loss"]/steps)
        info += " soft prob loss: {:.4f},".format(running_loss_dict["soft_prob_loss"]/steps)
        info += " soft aux prob loss: {:.4f},".format(running_loss_dict["soft_aux_prob_loss"]/steps)
        info += " optimistic loss: {:.4f},".format(running_loss_dict["optimistic_loss"]/steps)
        info += " ownership loss: {:.4f},".format(running_loss_dict["ownership_loss"]/steps)
        info += " wdl loss: {:.4f},".format(running_loss_dict["wdl_loss"]/steps)
        info += " Q values loss: {:.4f},".format(running_loss_dict["q_vals_loss"]/steps)
        info += " scores loss: {:.4f},".format(running_loss_dict["scores_loss"]/steps)
        info += " errors loss: {:.4f}".format(running_loss_dict["errors_loss"]/steps)
        return info

    def _get_current_metrics(self, speed, running_loss_dict):
        metrics = {
            "time" : time.time(),
            "games" : self.num_all_chunks,
            "steps" : self.current_steps,
            "samples" : self.current_samples,
            "speed" : speed,
            "lr" : self.curr_lr,
            "batch_size" : self.batchsize,
        }
        # The "steps" of running_loss_dict counts the accumulated steps, not a loss.
        steps = running_loss_dict["steps"]
        for k, v in running_loss_dict.items():
            if k != "steps":
                metrics[k] = v/steps
        return metrics

    def _save_current_info(self, speed, running_loss_dict, filename):
        stdout_write(self._get_current_info(speed, running_loss_dict) + "\n")

        log_file = os.path.join(self.store_path, filename)
        with open(log_file, 'a') as f:
            f.write(json.dumps(self._get_current_metrics(speed, running_loss_dict)) + "\n")

    def _gather_data_from_loader(self, use_training=True):
        # Fetch the next batch data from disk.
        if use_training:
            batch_dict = next(self.train_lazy_loader)
        else:
            if self.validation_lazy_loader is None:
                return None, None
            batch_dict = next(self.validation_lazy_loader)

        # Move the data to the current device.
        if self.use_gpu:
            for k, v in batch_dict.items():
                v = v.to(self.device)

        # Gather batch data
        planes = batch_dict["planes"]
        target = (
            batch_dict["prob"],
            batch_dict["aux_prob"],
            batch_dict["ownership"],
            batch_dict["wdl"],
            batch_dict["q_vals"],
            batch_dict["scores"],
            batch_dict["weight"]
        )
        return planes, target

    def _validate_the_last_model(self):
        if self.validation_lazy_loader is None:
            return
        stdout_write("Validate the network performance...\n")
        self.net.eval()
        self.validation_flag.reset_flag()
        self.train_flag.set_suspend_flag()

        running_loss_dict = dict()
        total_steps = self.validation_steps * self.macrofactor
        clock_time = time.time()

        with torch.no_grad():
            for _ in range(total_steps):
                planes, target = self._gather_data_from_loader(False)
                _, all_loss_dict = self.net(
                    planes,
                    target=target,
                    use_symm=True,
                    loss_weight_dict=self._loss_weight_dict
                )
                _, all_loss_dict = self._handle_loss(all_loss_dict)

                if len(running_loss_dict) == 0:
                    running_loss_dict = self._get_new_running_loss_dict(all_loss_dict)
                running_loss_dict = self._accumulate_loss(running_loss_dict, all_loss_dict)

        elapsed = time.time() - clock_time
        self._save_current_info(self.validation_steps/elapsed, running_loss_dict, "validation.jsonl")
        self.net.train()
        self.validation_flag.set_suspend_flag()
        self.train_flag.reset_flag()

    def fit_and_store(self):
        self._load_current_status()
        self._init_loader()

        stdout_write("Start training loop...\n")

        running_loss_dict = dict()
        keep_running = True # true will keep the loop
        macro_steps = 0 # actually network forwarding times
        clock_time = time.time() # current time stamp

        while keep_running:
            for _ in range(self.steps_per_epoch):
                planes, target = self._gather_data_from_loader(True)

                # forward and backward for loss
                with torch.amp.autocast("cuda", enabled=self.use_fp16):
                    _, all_loss_dict = self.net(
                        planes,
                        target=target,
                        use_symm=True,
                        loss_weight_dict=self._loss_weight_dict
                    )
                    loss, all_loss_dict = self._handle_loss(all_loss_dict)

                if self.use_fp16:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
                macro_steps += 1

                # accumulate loss
                if len(running_loss_dict) == 0:
                    running_loss_dict = self._get_new_running_loss_dict(all_loss_dict)
                running_loss_dict = self._accumulate_loss(running_loss_dict, all_loss_dict)
 
                if math.isnan(running_loss_dict["loss"]):
                    stdout_write("The gradient is explosion. Stop the training...\n")
                    keep_running = False
                    break

                if macro_steps % self.macrofactor == 0:
                    # clip grad
                    if self.use_fp16:
                        self.scaler.unscale_(self.opt)
                    gnorm = torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.gnorm_cap)

                    # update network parameters
                    if self.use_fp16:
                        self.scaler.step(self.opt)
                        self.scaler.update()
                    else:
                        self.opt.step()
                    self.opt.zero_grad() 

                    # update current count
                    self.current_steps += 1
                    self.current_samples += self.batchsize
                    self.module.update_parameters(self.current_steps)

                    if self.current_steps % self.verbose_steps == 0:
                        # update time stamp
                        elapsed = time.time() - clock_time
                        clock_time = time.time()

                        # dump the verbose and save the log file
                        self._save_current_info(self.verbose_steps/elapsed, running_loss_dict, "training.jsonl")
                        running_loss_dict = self._get_new_running_loss_dict(all_loss_dict)

                    # update SWA model
                    if self.current_steps % self.swa_steps == 0:
                        self.swa_count = min(self.swa_count+1, self.swa_max_count)
                        self.swa_net.accumulate_swa(self.module, self.swa_count)

                    # update learning rate
                    self._update_lr_and_wd()

                # stop the training if achieving max steps
                if self.current_steps >= self.max_steps:
                    keep_running = False
                    break

            # store the last network
            self._save_current_status()
        self._break_loader()
        stdout_write("Training is over.\n")

def train_process(args):
    cfg = Config(args.json)

    # overwrite some values
    if not args.workspace is None:
        cfg.store_path = args.workspace

    pipe = TrainingPipe(cfg)
    pipe.fit_and_store()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-j", "--json", metavar="<string>",
                        help="The setting json file name.", type=str)
    parser.add_argument("-w", "--workspace", metavar="<string>",
                        help="Overwrite the store path.", type=str)
    args = parser.parse_args()

    if args.json == None:
        stdout_write("Please give the setting json file.\n")
    else:
        train_process(args)
