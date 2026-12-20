import argparse, os, shlex, shutil, signal, subprocess, sys, threading, time

REPO_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_PATH = os.path.join(REPO_PATH, "build", "sayuri")
TRAIN_SCRIPT_PATH = os.path.join(REPO_PATH, "train", "torch", "train.py")

SELFPLAY_DIR = "selfplay"
WEIGHTS_DIR = "weights"
LOGS_DIR = "logs"

def get_time_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")

def stdout_write(val):
    sys.stdout.write("[{}] {}\n".format(get_time_str(), val))
    sys.stdout.flush()

class Worker:
    def __init__(self, name):
        self.name = name
        self._lock = threading.Lock()
        self._process = None
        self._terminated = False

    def run_once(self):
        raise NotImplementedError()

    def terminate(self):
        with self._lock:
            self._terminated = True
            if self._process is not None:
                # Like Ctrl+C, SIGINT lets train.py exit normally and stop its loader processes, which
                # SIGTERM would leave running.
                self._process.send_signal(signal.SIGINT)

    def _run_process(self, cmd, env=None):
        with open(os.path.join(LOGS_DIR, "{}.log".format(self.name)), "a") as log_file:
            with self._lock:
                if self._terminated:
                    return
                log_file.write("[{}] {}\n".format(get_time_str(), shlex.join(cmd)))
                log_file.flush()
                self._process = subprocess.Popen(
                    cmd, stdin=subprocess.DEVNULL, stdout=log_file, stderr=subprocess.STDOUT, env=env)
            stdout_write("{} starts.".format(self.name))
            returncode = self._process.wait()
        with self._lock:
            self._process = None
        stdout_write("{} exits with code {}.".format(self.name, returncode))

class SelfPlayWorker(Worker):
    def __init__(self, config_file, gpus):
        super().__init__("selfplay")
        self.config_file = config_file
        self.gpus = gpus

    def run_once(self):
        cmd = [ENGINE_PATH, "--mode", "selfplay", "--config", self.config_file]
        for gpu in self.gpus:
            cmd += ["-g", str(gpu)]
        cmd += ["--target-directory", SELFPLAY_DIR, "--weights-dir", WEIGHTS_DIR]
        self._run_process(cmd)

class TrainerWorker(Worker):
    def __init__(self, setting_file, workspace, gpus):
        super().__init__("train")
        self.setting_file = setting_file
        self.workspace = workspace
        self.gpus = gpus

    def run_once(self):
        # Only the trainer is limited by CUDA_VISIBLE_DEVICES, so the -g of the engine stays the device index.
        env = None
        if len(self.gpus) != 0:
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(gpu) for gpu in self.gpus))
        self._run_process([sys.executable, TRAIN_SCRIPT_PATH, "-j", self.setting_file, "-w", self.workspace], env)

class GateWorker(Worker):
    def __init__(self, workspace):
        super().__init__("gate")
        self.swa_dir = os.path.join(workspace, "swa")

    def run_once(self):
        names = os.listdir(self.swa_dir)
        newest = max(names, key=lambda name: os.path.getmtime(os.path.join(self.swa_dir, name)))
        if not os.path.exists(os.path.join(WEIGHTS_DIR, newest)):
            shutil.copy2(os.path.join(self.swa_dir, newest), WEIGHTS_DIR)
            stdout_write("gate copies {} to {}.".format(newest, WEIGHTS_DIR))

def read_commands(workers, stop_event, interrupt_event):
    for line in sys.stdin:
        command = line.strip()
        if command == "stop":
            stop_event.set()
            stdout_write("The loop will stop after this round.")
        elif command == "interrupt":
            interrupt_event.set()
            stdout_write("Interrupt the loop.")
            for worker in workers:
                worker.terminate()
        elif len(command) != 0:
            stdout_write("Unknown command: {}. Type stop or interrupt.".format(command))

def run_rounds(workers, stop_event, interrupt_event):
    rounds = 0
    while not stop_event.is_set():
        rounds += 1
        stdout_write("Round {} starts.".format(rounds))
        for worker in workers:
            worker.run_once()
            if interrupt_event.is_set():
                return

def main_loop(args):
    for path in [SELFPLAY_DIR, WEIGHTS_DIR, LOGS_DIR]:
        os.makedirs(path, exist_ok=True)

    gpus = args.gpu if args.gpu else list()
    workers = [
        SelfPlayWorker(args.config, gpus),
        TrainerWorker(args.setting, args.workspace, gpus),
        GateWorker(args.workspace),
    ]
    stop_event = threading.Event()
    interrupt_event = threading.Event()
    threading.Thread(
        target=read_commands, args=(workers, stop_event, interrupt_event), daemon=True).start()

    try:
        run_rounds(workers, stop_event, interrupt_event)
    except KeyboardInterrupt:
        for worker in workers:
            worker.terminate()
    stdout_write("The loop stops.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--setting", metavar="<str>", default="configs/selfplay-setting.json",
                        help="The training setting file.")
    parser.add_argument("-c", "--config", metavar="<str>", default="configs/selfplay-config.txt",
                        help="The self-play engine config file.")
    parser.add_argument("-w", "--workspace", metavar="<str>", default="workspace",
                        help="The training workspace. It overrides the StorePath of the setting.")
    parser.add_argument("-g", "--gpu", metavar="<int>", type=int, action="append",
                        help="Use this GPU; repeat it for more GPUs. By default, use all GPUs.")
    main_loop(parser.parse_args())
