# Reinforcement Learning

## Requirements

* Ensure that the engine has been built and is located in the build directory. It is recommended to use the -DUSE_ZLIB=1 option during compilation to reduce disk space usage.
* PyTorch 1.x or PyTorch 2.x (Python)
* NumPy (Python)

## Performance

With the default settings in the ```rl/configs``` directory, the network can generally reach at least strong amateur level on 19×19 boards within 1 to 2 weeks when training on a single RTX 2070 Super GPU.

## Simple Usage

The ```run.py``` script runs the training loop. Each round plays the self-play games with the engine in ```build```, trains the network with ```train/torch/train.py```, and copies the newest SWA weights into the ```weights``` directory for the next round. By default, it uses all available GPUs. Run it from a new directory with a copy of the configs:

    $ mkdir selfplay-course
    $ cp -r rl/configs selfplay-course
    $ cd selfplay-course
    $ python3 ../rl/run.py

The script runs in an infinite loop and reads commands from the standard input, so run it in the foreground, for example in tmux or screen. Type ```stop``` to stop the loop after the current round. Type ```interrupt```, or press Ctrl+C, to stop the running worker at once and exit.

The self-play games are saved in ```selfplay```, the training results in ```workspace```, and the output of each worker is appended to ```logs/selfplay.log``` and ```logs/train.log```. The terminal only shows the progress of the loop.

If you have a multi-GPU system and wish to limit the GPUs used, you can specify which GPUs to use with the -g option:

    $ python3 ../rl/run.py -g 1    # run it on the 2nd GPU

To use multiple specific GPUs:

    $ python3 ../rl/run.py -g 1 -g 2    # run it on the 2nd and 3rd GPU

- Some useful arguments
    - ```-s, --setting```: The training setting file. The default is ```configs/selfplay-setting.json```.
    - ```-c, --config```: The self-play engine config file. The default is ```configs/selfplay-config.txt```.
    - ```-w, --workspace```: The training workspace. It overrides the ```StorePath``` of the setting. The default is ```workspace```.
    - ```-g, --gpu```: Use this GPU. Repeat it for more GPUs.

## Update Wegihts

This document explains how to update training weights when switching to a larger neural network.

First, create a new setting.json file. Its format is similar to configs/selfplay-setting.json. The following parameters need to be adjusted:

* ```NeuralNetwork```: Define the neural network architecture
* ```StepsPerEpoch```: Number of training steps per checkpoint/weight save
* ```MaxStepsPerRunning```: Total number of training steps
* ```NumberChunks```: Number of training game records (chunks)
* ```ChunksIncreasingC```: Set to null
* ```LearningRateSchedule```: Learning rate schedule

For detailed parameter descriptions, see [CONFIG.md](./CONFIG.md).

After preparing ```setting.json```, start training with the following command. Training results will be stored in the ```temp``` directory:

    $ python3 ../train/torch/train.py -j setting.json -w temp

Once training is finished, copy the newest weights of ```temp/swa``` into the ```weights``` directory:

    $ cp -p temp/swa/<the newest weights> weights

Finally, complete the update by:

1. Replacing the original ```workspace``` with the ```temp``` directory
2. Updating the ```NeuralNetwork``` settings in ```configs/selfplay-setting.json```

After these steps, you can continue self-play with the new network.

## Notes on Policy Surprise Weighting

The value of ```PolicySurpriseFactor``` in the ```configs/selfplay-setting.json``` file may need to be adjusted depending on your training scenario. When training board sizes ranging from 7x7 to 19x19 simultaneously, a value of ```0.5``` is generally a good choice. However, if you are only training on 9x9 boards, setting PolicySurpriseFactor to ```0``` yields better results.

The specific reason for this behavior is currently unknown. For more technical documentation on this method, please refer to the official [Policy Surprise Weighting page](https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md#policy-surprise-weighting).

## Sample Configuration File

The sample directory includes several example self-play engine configuration files:

* ```sample/full-gumbel-p16.txt``` runs full Gumbel training with 16 playouts.
* ```sample/full-alphazero-p400.txt``` runs full AlphaZero-style training with 400 playouts.

These sample files can be reused and modified for customized training setups. For a detailed explanation of all configuration and training parameters, please refer to the [CONFIG.md](./CONFIG.md) section.


