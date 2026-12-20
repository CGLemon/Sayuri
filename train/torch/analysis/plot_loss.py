import argparse, json, os
import matplotlib.pyplot as plt

X_AXIS_TYPE_LIST = ["steps", "samples", "games", "time"]

def read_jsonl(filename):
    rows = list()
    with open(filename, "r") as f:
        for line in f:
            line = line.strip()
            if len(line) != 0:
                rows.append(json.loads(line))
    return rows

def strip_shared_path_parts(filenames):
    parts_list = [os.path.normpath(name).split(os.sep) for name in filenames]
    num_parts = min(len(parts) for parts in parts_list)

    front = 0
    while front < num_parts - 1 and len({ parts[front] for parts in parts_list }) == 1:
        front += 1
    back = 0
    while back < num_parts - front - 1 and len({ parts[-1-back] for parts in parts_list }) == 1:
        back += 1
    return [os.sep.join(parts[front:len(parts)-back]) for parts in parts_list]

def get_start_times(filenames, rows_list):
    # A run writes its training and validation logs to one directory, so they share the start time.
    dirnames = [os.path.dirname(os.path.abspath(name)) for name in filenames]
    first_times = dict()
    for dirname, rows in zip(dirnames, rows_list):
        for row in rows[:1]:
            first_times[dirname] = min(first_times.get(dirname, row["time"]), row["time"])
    return [first_times.get(dirname) for dirname in dirnames]

def get_xy(rows, x_axis, y_axis, start_time):
    xx, yy = list(), list()
    for row in rows:
        if y_axis not in row:
            continue
        if x_axis == "time":
            xx.append((row["time"] - start_time) / 3600)
        else:
            xx.append(row[x_axis])
        yy.append(row[y_axis])
    return xx, yy

def plot_process(args):
    labels = args.label if args.label else strip_shared_path_parts(args.filename)
    rows_list = [read_jsonl(filename) for filename in args.filename]
    start_times = get_start_times(args.filename, rows_list)
    num_plots = len(args.y_axis)
    fig, axes = plt.subplots(num_plots, 1, sharex=True, squeeze=False, figsize=(8, 3 * num_plots))

    for rows, label, start_time in zip(rows_list, labels, start_times):
        for ax, y_axis in zip(axes[:, 0], args.y_axis):
            xx, yy = get_xy(rows, args.x_axis, y_axis, start_time)
            ax.plot(xx, yy, linestyle="-", linewidth=1, label=label)

    for ax, y_axis in zip(axes[:, 0], args.y_axis):
        ax.set_ylabel(y_axis)
        ax.grid(linestyle="--", linewidth=1, alpha=0.25)
        ax.legend()
    axes[-1, 0].set_xlabel("hours" if args.x_axis == "time" else args.x_axis)
    fig.tight_layout()

    if args.output:
        fig.savefig(args.output)
    else:
        plt.show()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--filename", nargs="+", metavar="<str>", required=True,
                        help="The training.jsonl or validation.jsonl file(s), one line each.", type=str)
    parser.add_argument("--x-axis", metavar="<str>", default="steps", choices=X_AXIS_TYPE_LIST,
                        help="X axis type in {}.".format("/".join(X_AXIS_TYPE_LIST)))
    parser.add_argument("--y-axis", nargs="+", metavar="<str>", default=["loss"],
                        help="The keys to plot, one subplot each, e.g. loss prob_loss.")
    parser.add_argument("--label", nargs="+", metavar="<str>",
                        help="The label of each file. By default, the parts of the paths that differ.")
    parser.add_argument("-o", "--output", metavar="<str>",
                        help="Save the figure to this file instead of showing it.")
    plot_process(parser.parse_args())
