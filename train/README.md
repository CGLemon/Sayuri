# Train Code Usage

## Supervised Learning


To begin training, first prepare your training data and a configuration JSON file. You will need to update the ```TrainDirectory``` entry in your configuration file to point to your training data path. You may ask how to find out the data?  The training data must be generated through the Reinforcement Learning (RL) script. For detailed instructions on data generation, please refer to the relevant section in the [rl](../rl/README.md) directory. After running the RL loop, the generated data will be located in selfplay/tdata. 

Once your data is ready, execute the training script

    $ python3 torch/train.py -j sl-setting.json

The ```EncoderVersion``` (2 or 3, 3 by default) and ```OutputsVersion``` (2 or 3, 3 by default) in the ```NeuralNetwork``` block set the input planes and the output heads of the network, and the exported weights record both. Training stops with an error at a record whose version is not the ```EncoderVersion```. Outputs 3 adds a second ownership layer that learns the ```scoring``` array with ```scoring_loss```; the engine prints it in ```sayuri-raw_nn``` but the search does not use it.

The total number of chunks in the names of the checkpoint and weights files is the number of npz files in ```TrainDirectory``` plus ```AddToTotalChunks``` in the ```Train``` block (0 by default). After deleting old data, set ```AddToTotalChunks``` to the number of deleted npz files so that the total does not go down.

## Training Data

Self-play writes one npz file per game, ```tdata/<HASH>/game_N.npz``` for training and ```vdata/<HASH>/game_N.npz``` for validation, and sends each record to ```vdata``` with a 10% chance. Both files are written even when they hold no record. The GTP command ```dump_training_buffer <file>``` writes the same format and overwrites the file. With ```-DUSE_ZLIB=1``` the arrays are compressed.

Each file holds the arrays below. N is the number of records and A is the number of intersections of the board. The records have the input planes of the encoder version of the network that played, or of encoder 3 when the engine has no weights.

| Array | Type | Shape | Content |
| --- | --- | --- | --- |
| `version` | int32 | `[]` | The data version, which is the encoder version: 1, 2 or 3. The training reads 2 and 3. |
| `planes` | uint8 | `[N, B, ceil(A/8)]` | The first B input planes, 34, 37 or 43 for encoder 1, 2 or 3, each packed in the bit order of `numpy.packbits`. The training rebuilds the other 6 (encoder 2) or 12 (encoder 3) input planes from `globals` and `liberties`. |
| `liberties` | uint8 | `[N, A]` | Encoder 3 only: the liberties of the string on each point, at most 255, and 0 on an empty point. |
| `globals` | float32 | `[N, 10]` | Board size, komi with the penalty (not flipped for the side to move), scoring rule (0 area, 1 territory), wave, 1 if black is to move, then `tax_seki`, `tax_group` and `tax_boundary` (1 if the rule has the tax), 1 if the button is not taken yet (0 without the button), and `capture` (the points of each captured stone). |
| `policy` | float32 | `[N, 2, A+1]` | The policy of this move and of the next move, pass last. |
| `ownership` | int8 | `[N, A]` | The final ownership from the side to move: 1, 0 or -1. |
| `scoring` | int8 | `[N, A]` | The final scoring map from the side to move, times 120 and rounded at random. Unlike `ownership`, it has the taxes of the rule: the points a tax takes are 0, and the group tax spreads its 2 points over the territory of each independent region (living stones with the territory they enclose). |
| `targets` | float32 | `[N, 13]` | Result, average Q value, short, middle and long term Q values, final score, average score lead, short, middle and long term scores, Q stddev, score stddev and the policy KLD. |

## Training Logs

Training appends one JSON object per line to ```training.jsonl``` in ```StorePath``` every ```VerboseSteps``` steps (at least 100), and to ```validation.jsonl``` each time the weights are saved, if ```ValidationDirectory``` is set. Each object holds ```time``` (Unix time in seconds), ```games``` (the total number of chunks), ```steps```, ```samples```, ```speed```, ```lr```, ```batch_size```, and the average of every loss over the steps the line covers, such as ```loss```, ```prob_loss``` and ```ownership_loss```.

To plot one or more logs, type

    $ python3 torch/analysis/plot_loss.py -f workspace/training.jsonl workspace/validation.jsonl --y-axis loss prob_loss

- Some useful arguments
    - ```--x-axis```: One of steps/samples/games/time. The time is in hours since the first line of the files in the same directory, so the training and validation logs of one run line up.
    - ```--y-axis```: The keys to plot, one subplot each. The default is ```loss```.
    - ```--label```: The label of each file. By default, the parts of the paths that differ.
    - ```-o, --output```: Save the figure to this file instead of showing it.

The logs of older versions, ```training.log``` and ```validation.log```, can be plotted with ```torch/analysis/plot_loss_old.py```.


## Python Engine

PySayuri is an independent GTP (Go Text Protocol) engine, implemented entirely in Python without any C++ source code. It offers a convenient wrapper for developers to execute its neural network. All core functionalities are encapsulated within the ```Agent``` class, making it easy to integrate PySayuri's code directly into your projects. Checkpoint models are released starting from the 4th Run and can be found on this [page](../docs/MODEL.md). This means you do not need to perform the Reinforcement Learning (RL) loop yourself.

To get started quickly, simply type

    $ python3 torch/pysayuri.py -c model.pt -p 100 --use-swa

More arguments descript are here.

- Some useful arguments
    - ```-c, --checkpoint```: The path of checkpoint.
    - ```-p, --playouts```: The number of playouts. Larger is stronger.
    - ```-v, --verbose```: Dump the MCTS search verbose.
    - ```--use-swa```: When loading the checkpoint, will use SWA model inseat of basic mode.
    - ```--use-gpu```: Will use the GPU if GPU is valid.
    - ```--scoring-rule```: Should be one of area/territory. The area is Chinese-like Rules. The territory is Japanese-like Rules.

## Visualization Tool

This experimental tool, built upon PySayuri, allows you to visualize the feature maps of the policy and value heads. First, please download the desired checkpoint model. Then, execute the following script. The result pictures will be saved in the ```result```


    $ python3 torch/visualize.py -c model.pt -r result

To process a specific SGF file, include the ```----sgf```-- argument. Please type

    $ python3 torch/visualize.py -c model.pt -r result --sgf sgf-file
