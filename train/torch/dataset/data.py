import sys
import numpy as np
from common.symmetry import numpy_symmetry_planes, numpy_symmetry_plane, numpy_symmetry_prob

# The npz arrays are listed in train/README.md.

class DataStream():
    def __init__(self, arrays):
        self.arrays = arrays
        self.version = int(arrays["version"])
        self.size = arrays["targets"].shape[0]
        self.index = 0

class Data():
    STATE_UNINITIALIZED = 0   # Not initialized; no processing has started
    STATE_PROCESSING    = 1   # Data is currently being processed
    STATE_READY         = 2   # Processing finished; data is ready for use

    def __init__(self):
        self.status = self.STATE_UNINITIALIZED
        self.stream = None
        self.index = None
        self.weight = 1.0

        self.version = None

        self.board_size = None
        self.komi = None
        self.rule = None
        self.wave = None
        self.planes = list()
        self.to_move = None

        self.prob = list()
        self.aux_prob = list()
        self.ownership = list()

        self.result = None
        self.avg_q = None
        self.short_avg_q = None
        self.mid_avg_q = None
        self.long_avg_q = None

        self.final_score = None
        self.avg_score = None
        self.short_avg_score = None
        self.mid_avg_score = None
        self.long_avg_score = None

        self.q_stddev = None
        self.score_stddev = None

        self.kld = None

    def apply_symmetry(self, symm):
        if self.status != self.STATE_READY:
            raise Exception("Data is not ready. Processing must be completed before applying symmetry.")

        channels       = self.planes.shape[0]
        bsize          = self.board_size

        self.planes    = np.reshape(self.planes, (channels, bsize, bsize))
        self.planes    = numpy_symmetry_planes(symm, self.planes)
        self.planes    = np.reshape(self.planes, (channels, bsize * bsize))

        self.ownership = np.reshape(self.ownership, (bsize, bsize))
        self.ownership = numpy_symmetry_plane(symm, self.ownership)
        self.ownership = np.reshape(self.ownership, (bsize * bsize))

        self.prob      = numpy_symmetry_prob(symm, self.prob)
        self.aux_prob  = numpy_symmetry_prob(symm, self.aux_prob)

    def load_from_stream(self, stream):
        # The load_from_stream() takes the next data entry of the stream. At this stage,
        # only the minimal required information is read (e.g., version and KLD). The
        # version is used to verify whether the data format is supported, while KLD is
        # required for policy surprise sampler. Since the data may be discarded in later
        # stages, fully parsing all fields at this point would introduce unnecessary
        # performance overhead. Therefore, full parsing is deferred to a later stage.

        if self.status == self.STATE_READY:
            raise Exception("Data is already processed and ready, reloading is not allowed.")

        if stream.index >= stream.size:
            return False # stream is end

        self.version = stream.version
        if self.version != 2:
            raise Exception("Unsupported data version {}. Should be version 2.".format(self.version))

        self.stream = stream
        self.index = stream.index
        stream.index += 1

        self.kld = float(stream.arrays["targets"][self.index, 12])
        self.status = self.STATE_PROCESSING
        return True

    def parse(self):
        # After confirming that the current data will be used, all data is fully parsed.
        if self.status != self.STATE_PROCESSING:
            raise Exception("The data should load the stream first.")

        arrays = self.stream.arrays
        i = self.index

        # Copy every field, so that the data does not keep the arrays of the whole
        # game alive in the shuffle buffer.
        globals_row = arrays["globals"][i]
        self.board_size = int(globals_row[0])
        self.komi = float(globals_row[1])
        self.rule = float(globals_row[2])
        self.wave = float(globals_row[3])
        self.to_move = int(globals_row[4])

        num_intersections = self.board_size * self.board_size
        self.planes = np.unpackbits(arrays["planes"][i], axis=1, count=num_intersections).astype(np.int8)

        self.prob = np.array(arrays["policy"][i, 0], dtype=np.float32)
        self.aux_prob = np.array(arrays["policy"][i, 1], dtype=np.float32)
        self.ownership = np.array(arrays["ownership"][i], dtype=np.int8)

        targets = arrays["targets"][i]
        self.result = int(targets[0])
        self.avg_q = float(targets[1])
        self.short_avg_q = float(targets[2])
        self.mid_avg_q = float(targets[3])
        self.long_avg_q = float(targets[4])
        self.final_score = float(targets[5])
        self.avg_score = float(targets[6])
        self.short_avg_score = float(targets[7])
        self.mid_avg_score = float(targets[8])
        self.long_avg_score = float(targets[9])
        self.q_stddev = float(targets[10])
        self.score_stddev = float(targets[11])

        self.stream = None
        self.status = self.STATE_READY

    def load_from_stream_and_parse(self, stream):
        if not self.load_from_stream(stream):
            return False
        self.parse()
        return True

if __name__ == "__main__":
    # Usage: python3 data.py game_0.npz
    with np.load(sys.argv[1]) as npz:
        stream = DataStream({ k : npz[k] for k in npz.files })
    while True:
        data = Data()
        success = data.load_from_stream_and_parse(stream)
        print("=================================")
        print("Load Success: {}".format(success))
        if not success:
            break
        print("Version: {}".format(data.version))
        print("Board Size: {}".format(data.board_size))
        print("Plane Shape: {}".format(data.planes.shape))
        print("Policy Shape: {}".format(data.prob.shape))
