import argparse, glob, os, shlex, shutil, signal, subprocess, sys, threading, time

REPO_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_PATH = os.path.join(REPO_PATH, "build", "sayuri")
TRAIN_SCRIPT_PATH = os.path.join(REPO_PATH, "train", "torch", "train.py")

SELFPLAY_DIR = "selfplay"
WEIGHTS_DIR = "weights"
LOGS_DIR = "logs"

def add_time(val):
    return "[{}] {}\n".format(time.strftime("%Y-%m-%d %H:%M:%S"), val)

def stdout_write(val):
    sys.stdout.write(add_time(val))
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
            process = self._process
        if process is not None:
            # Like Ctrl+C, SIGINT lets train.py exit normally and stop its loader processes, which
            # SIGTERM would leave running.
            process.send_signal(signal.SIGINT)
            process.wait()

    def _run_process(self, cmd, env=None):
        with open(os.path.join(LOGS_DIR, "{}.log".format(self.name)), "a") as log_file:
            with self._lock:
                if self._terminated:
                    return
                log_file.write(add_time(shlex.join(cmd)))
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
        paths = glob.glob(os.path.join(self.swa_dir, "*"))
        if len(paths) == 0:
            return
        newest = max(paths, key=os.path.getmtime)
        if not os.path.exists(os.path.join(WEIGHTS_DIR, os.path.basename(newest))):
            shutil.copy2(newest, WEIGHTS_DIR)
            stdout_write("gate copies {} to {}.".format(os.path.basename(newest), WEIGHTS_DIR))

class TrainingLoop:
    def __init__(self, workers):
        self.workers = workers
        self.stop_event = threading.Event()
        self.interrupt_event = threading.Event()

    def interrupt(self):
        self.interrupt_event.set()
        for worker in self.workers:
            worker.terminate()

    def read_commands(self):
        for line in sys.stdin:
            command = line.strip()
            if command == "stop":
                self.stop_event.set()
                stdout_write("The loop will stop after this round.")
            elif command == "interrupt":
                stdout_write("Interrupt the loop.")
                self.interrupt()
            elif len(command) != 0:
                stdout_write("Unknown command: {}. Type stop or interrupt.".format(command))

    def run(self):
        threading.Thread(target=self.read_commands, daemon=True).start()
        num_rounds = 0
        while not self.stop_event.is_set():
            num_rounds += 1
            stdout_write("Round {} starts.".format(num_rounds))
            for worker in self.workers:
                worker.run_once()
                if self.interrupt_event.is_set():
                    return

def main(args):
    for path in [SELFPLAY_DIR, WEIGHTS_DIR, LOGS_DIR]:
        os.makedirs(path, exist_ok=True)

    gpus = args.gpu if args.gpu else list()
    loop = TrainingLoop([
        SelfPlayWorker(args.config, gpus),
        TrainerWorker(args.setting, args.workspace, gpus),
        GateWorker(args.workspace),
    ])
    try:
        loop.run()
    except KeyboardInterrupt:
        loop.interrupt()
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
    main(parser.parse_args())
