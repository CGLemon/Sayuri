import json
import os
import torch

# The input channels of each encoder version that the training supports.
INPUT_CHANNELS = { 2 : 43, 3 : 55 }

class Config:
    def __init__(self, inputs, is_file=True):
        if is_file:
            self.read(inputs)
        else:
            self.parse(inputs)

    def read(self, filename):
        with open(filename, "r") as f:
           json_str = f.read()
        self.parse(json_str)

    def parse(self, json_str):
        self.json_str = json_str
        jdata = json.loads(self.json_str)
        self.parse_training_config(jdata)
        self.parse_nn_config(jdata)

    def parse_training_config(self, json_data):
        train = json_data.get("Train", None)

        self.optimizer = train.get("Optimizer", "SGD")
        self.use_gpu = torch.cuda.is_available() if train.get("UseGPU", None) is None else train.get("UseGPU")
        self.use_fp16 = train.get("UseFp16", False) if self.use_gpu else False
        self.weight_decay = train.get("WeightDecay", 1e-4)
        self.lr_schedule = train.get("LearningRateSchedule", [[0, 0.2]])

        self.train_dir = train.get("TrainDirectory", None)
        self.validation_dir = train.get("ValidationDirectory", None)
        self.store_path = train.get("StorePath", None)
        self.batchsize = train.get("BatchSize", 512)
        self.buffersize = train.get("BufferSize", 16 * 1000)
        self.macrofactor = train.get("MacroFactor", 1)
        self.macrobatchsize = self.batchsize // self.macrofactor

        self.num_workers = train.get("Workers", max(os.cpu_count()-2, 1))
        self.steps_per_epoch = train.get("StepsPerEpoch", 1000)
        self.validation_steps = train.get("ValidationSteps", 100)
        self.verbose_steps = train.get("VerboseSteps", 1000)
        self.max_steps_per_running = train.get("MaxStepsPerRunning", 16384000)
        self.down_sample_rate = train.get("DownSampleRate", 16)
        self.num_chunks = train.get("NumberChunks", None)
        self.chunks_increasing_c = train.get("ChunksIncreasingC", None)
        self.chunks_increasing_scale = train.get("ChunksIncreasingScale", 1.0)
        self.chunks_increasing_alpha = train.get("ChunksIncreasingAlpha", 0.75)
        self.chunks_increasing_beta = train.get("ChunksIncreasingBeta", 0.4)
        self.add_to_total_chunks = train.get("AddToTotalChunks", 0)
        self.soft_loss_weight = train.get("SoftLossWeight", 0.1)
        self.swa_max_count = train.get("SwaMaxCount", 16)
        self.swa_steps = train.get("SwaSteps", 100)
        self.warmup_steps = train.get("WarmUpSteps", 0)
        self.renorm_max_r = train.get("RenormMaxR", 1)
        self.renorm_max_d = train.get("RenormMaxD", 0)
        self.policy_surprise_factor = train.get("PolicySurpriseFactor", 0.0)

        # Only for the Muon and Aurora optimizers.
        self.muon_adam_lr_factor = train.get("MuonAdamLrFactor", 0.25)
        self.head_lr_factor = train.get("HeadLrFactor", 0.5)
        self.value_lr_factor = train.get("ValueLrFactor", 0.5)
        self.noreg_lr_factor = train.get("NoregLrFactor", 1.0)
        self.value_noreg_lr_factor = train.get("ValueNoregLrFactor", 1.0)
        self.input_wd_factor = train.get("InputWdFactor", 1.0)
        self.normal_wd_factor = train.get("NormalWdFactor", 1.0)
        self.normal_attn_wd_factor = train.get("NormalAttnWdFactor", 1.0)
        self.wd_floor_fraction = train.get("WdFloorFraction", 0.5)
        self.use_batched_muon_ns = train.get("UseBatchedMuonNs", True)
        self.use_foreach_aux_adam = train.get("UseForeachAuxAdam", True)
        self.muon_ns_batch_size = train.get("MuonNsBatchSize", 32)
        self.muon_split_heads = train.get("MuonSplitHeads", True)
        self.gnorm_clip_scale = train.get("GnormClipScale", 1.0)

        assert self.train_dir != None, ""
        assert self.store_path != None, ""

    def parse_nn_config(self, json_data):
        network = json_data.get("NeuralNetwork", None)

        self.boardsize = network.get("MaxBoardSize", 19)
        self.nntype = network.get("NNType", None)
        self.activation = network.get("Activation", "relu")
        self.encoder_version = network.get("EncoderVersion", 3)
        self.outputs_version = network.get("OutputsVersion", 2)
        self.input_channels = INPUT_CHANNELS.get(self.encoder_version, None)
        self.residual_channels = network.get("ResidualChannels", None)

        self.policy_head_type = network.get("PolicyHeadType", { "Type" : "Normal" })
        self.policy_head_channels = network.get("PolicyExtract", None) # v1 ~ v4 net
        if self.policy_head_channels is None:
            self.policy_head_channels = network.get("PolicyHeadChannels", None) # since v5 net
        self.value_head_channels = network.get("ValueExtract", None) # v1 ~ v4 net
        if self.value_head_channels is None:
            self.value_head_channels = network.get("ValueHeadChannels", None) # since v5 net
        self.se_ratio = network.get("SeRatio", 2)
        self.stack = network.get("Stack", [])
        self.netname_postfix = network.get("NamePostfix", "")

        assert self.input_channels != None, ""
        assert self.residual_channels != None, ""
        assert self.policy_head_channels != None, ""
        assert self.value_head_channels != None, ""
