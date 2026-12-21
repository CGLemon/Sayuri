#!/usr/bin/env python3
# Run the same positions on the C++ engines (sayuri-raw_nn 0, the .txt weights,
# fp32 without winograd by default) and on the python network (the .pt weights),
# which takes the planes the engine prints with sayuri-raw_planes 0, then compare
# the network outputs.
# Run it from train/torch as a module: python3 -m tools.compare_raw_nn
import argparse
import shlex
import subprocess
import sys

import numpy as np

from common.config import Config
from common.status_dict import StatusDict
from pysayuri import NetworkWrap, BOARD_SIZE

ENGINE_ARGS = "--no-winograd --no-fp16 -t 1"

# The smaller boards check the padding and mask path of the python network,
# which always runs on the 19x19 planes. The rule sets fill the rule planes.
POSITIONS = [
    ("19x19 empty", 19, [], None),
    ("19x19 opening", 19, [
        "B Q16", "W D4", "B Q3", "W D16", "B R10", "W C10", "B K10", "W K4", "B O4"], None),
    ("13x13 opening", 13, ["B D4", "W K10", "B K4", "W D10", "B G7"], None),
    ("9x9 empty", 9, [], None),
    ("9x9 opening", 9, ["B E5", "W C3", "B G7", "W C7", "B G3", "W E3"], None),
    ("9x9 territory", 9, ["B E5", "W C3", "B G7", "W C7", "B G3"], "scoring=territory,tax=seki"),
    ("13x13 rule set", 13, ["B D4", "W K10", "B K4", "W D10"],
        "scoring=area,tax=group+boundary,button=true,capture=2"),
]

def make_commands(board_size, moves, rule_set):
    cmds = ["boardsize {}".format(board_size), "komi 7.5", "clear_board"]
    if rule_set:
        cmds.append("sayuri-setoption name rule set value {}".format(rule_set))
    cmds += ["play {}".format(m) for m in moves]
    cmds += ["sayuri-raw_planes 0", "sayuri-raw_nn 0", "quit"]
    return "\n".join(cmds) + "\n"

def read_grid(lines, idx, board_size):
    grid = list()
    for _ in range(board_size):
        grid.append([float(v) for v in lines[idx].split()])
        idx += 1
    return np.array(grid), idx

def to_grid(values, board_size):
    # The engine prints the grids from the top row, and the index 0 is A1.
    return np.flipud(np.reshape(values[:board_size * board_size], (board_size, board_size)))

def run_cpp(engine, txt, engine_args, board_size, moves, rule_set):
    proc = subprocess.run(
        [engine, "-w", txt] + shlex.split(engine_args),
        input=make_commands(board_size, moves, rule_set),
        capture_output=True, text=True, timeout=600)

    lines = [l.rstrip() for l in proc.stdout.splitlines()]
    lines = [l[2:] if l.startswith("= ") else l for l in lines]
    out = dict()
    idx = 0
    while idx < len(lines):
        l = lines[idx]
        if l.startswith("input channels:"):
            channels = int(l.split(":")[1])
            rows = lines[idx + 2:idx + 2 + channels]
            out["planes"] = np.array([[float(v) for v in r.split()] for r in rows])
            idx += 2 + channels
            continue
        elif l.startswith("wdl winrate:"):
            out["winrate"] = float(l.split(":")[1])
        elif l.startswith("draw probability:"):
            out["drawrate"] = float(l.split(":")[1])
        elif l.startswith("final score:"):
            out["score"] = float(l.split(":")[1])
        elif l.startswith("probabilities:"):
            out["policy"], idx = read_grid(lines, idx + 1, board_size)
            continue
        elif l.startswith("pass probabilities:"):
            out["pass"] = float(l.split(":")[1])
        elif l.startswith("ownership:"):
            out["ownership"], idx = read_grid(lines, idx + 1, board_size)
            continue
        elif l.startswith("scoring:"):
            out["scoring"], idx = read_grid(lines, idx + 1, board_size)
            continue
        idx += 1
    if len(out) < 7:
        raise Exception("the C++ output is broken:\n" + proc.stdout + proc.stderr)
    return out

def load_network(pt):
    status_dict = StatusDict()
    status_dict.load(pt)
    cfg = Config(status_dict.fancy_get(StatusDict.JSON_KEY), is_file=False)
    cfg.boardsize = BOARD_SIZE
    net = NetworkWrap(cfg)
    status_dict.load_module(StatusDict.MODEL_KEY, net)
    net.eval()
    return net

def run_python(net, planes, board_size):
    channels = planes.shape[0]
    features = np.zeros((channels, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)
    features[:, 0:board_size, 0:board_size] = np.reshape(planes, (channels, board_size, board_size))

    pred = net.get_output_without_batch(features, board_size=board_size, as_numpy=True)
    wdl = pred["wdl"]
    out = {
        "winrate" : (wdl[0] - wdl[2] + 1) / 2,
        "drawrate" : wdl[1],
        "score" : pred["all_scores"][0],
        "policy" : to_grid(pred["prob"], board_size),
        "pass" : pred["prob"][-1],
        "ownership" : to_grid(pred["ownership"], board_size),
    }
    if "scoring" in pred:
        out["scoring"] = to_grid(pred["scoring"], board_size)
    return out

def is_saturated(out):
    # The saturated outputs are equal whether the network is correct or not.
    probs = np.append(out["policy"].ravel(), out["pass"])
    return out["winrate"] < 1e-3 or out["winrate"] > 1. - 1e-3 or \
               out["drawrate"] > 1. - 1e-3 or probs.max() > 0.99 or \
               np.abs(out["ownership"]).min() > 0.999 or \
               ("scoring" in out and np.abs(out["scoring"]).min() > 0.999)

def compute_diffs(py, cc):
    diffs = {
        "winrate" : abs(py["winrate"] - cc["winrate"]),
        "drawrate" : abs(py["drawrate"] - cc["drawrate"]),
        # The C++ engine prints the score with 6 significant digits.
        "score" : abs(py["score"] - cc["score"]) / max(1., abs(py["score"])),
        "pass" : abs(py["pass"] - cc["pass"]),
        "policy" : np.abs(py["policy"] - cc["policy"]).max(),
        "ownership" : np.abs(py["ownership"] - cc["ownership"]).max(),
    }
    if "scoring" in py:
        if "scoring" not in cc:
            raise Exception("the network has the scoring map, but the C++ output has none")
        diffs["scoring"] = np.abs(py["scoring"] - cc["scoring"]).max()
    return diffs

def main(args):
    engines = list()
    for e in args.engine:
        if not "=" in e:
            raise Exception("the engine should be <name>=<path>")
        engines.append(e.split("=", 1))

    net = load_network(args.pt)
    all_pass = True
    for title, board_size, moves, rule_set in POSITIONS:
        print("== {}".format(title))
        for name, engine in engines:
            cc = run_cpp(engine, args.txt, args.engine_args, board_size, moves, rule_set)
            py = run_python(net, cc["planes"], board_size)
            if is_saturated(py):
                all_pass = False
                print("   {:10s} SATURATED, lower --noise or --weight-scale of gen_random_weights.py".format(name))
                continue

            diffs = compute_diffs(py, cc)
            ok = all(v <= args.tol for v in diffs.values())
            all_pass &= ok
            print("   {:10s} {} | py winrate={:.6f} score={:.6f} | ".format(
                      name, "PASS" if ok else "FAIL", py["winrate"], py["score"]) +
                  " ".join("{}={:.2e}".format(k, v) for k, v in diffs.items()))
            if args.dump and not ok:
                np.set_printoptions(precision=6, suppress=True, linewidth=200)
                print("py policy\n{}\ncc policy\n{}".format(py["policy"], cc["policy"]))
    print("ALL PASS" if all_pass else "SOME FAILED")
    return 0 if all_pass else 1

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pt", metavar="<string>", required=True,
                        help="The .pt weights for the python network.", type=str)
    parser.add_argument("--txt", metavar="<string>", required=True,
                        help="The .txt weights for the C++ engine.", type=str)
    parser.add_argument("--engine", metavar="<name=path>", action="append", required=True,
                        help="The C++ engine binary, can be repeated.", type=str)
    parser.add_argument("--engine-args", metavar="<string>", default=ENGINE_ARGS,
                        help="The arguments of the C++ engines.", type=str)
    parser.add_argument("--tol", metavar="<float>", default=1e-4,
                        help="The max acceptable difference.", type=float)
    parser.add_argument("--dump", default=False,
                        help="Dump the policy when it fails.", action="store_true")
    sys.exit(main(parser.parse_args()))
