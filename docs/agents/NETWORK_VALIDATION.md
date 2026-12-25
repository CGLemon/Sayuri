## New Network Structure Validation

Use this flow whenever a task adds or changes a network structure (a block, layer, head, or weight-file entry) that must run in both the Python trainer and the C++ engine. The goal is to prove both sides produce the same outputs from the same weights. Do not assume which structure is under test; apply every step to whatever the task introduces.

Also use it when a task changes how a backend computes an existing structure (a forward pipe, layer, kernel, or precision setting) without changing the structure itself. The structures that run through the changed code are then the ones under test, the Python side stays the reference, and step 4 must run on every backend the change touches. Step 5 mutates only the weights, so it cannot reach a constant inside a backend, and random weights can stay away from where two implementations differ: also craft weights that drive the computation to where the old and the new code differ, and show that the old build fails where the new one passes.

### Steps

1. **Map the change on both sides.**
   - Python: the module in `train/torch/network/module.py`, how `train/torch/network/network.py` parses the `Stack` component (read from the json by `train/torch/common/config.py`) and its `Args`, the collector order (which is the export order), `shape_to_text` / `tensors_to_text`, and the network `version`. `train/torch/network/export.py` writes the weight file: the info header (where a new weight-file entry goes), the stack names from `get_stack_name`, then the struct and the parameters in collector order.
   - C++: `src/neural/description.h`, `src/neural/loader.cc` (`ParseStruct` layer shapes, `ReadNetworkVersions` for the network, encoder, and outputs versions, `CheckMisc` supported components, `FillBlock` read order and shape checks), `src/neural/network_basic.cc` (`OutputResult::Fill`, which reads the outputs of each outputs version for all backends), and every backend, including buffer-size computations: `src/neural/blas/blas_forward_pipe.cc`, the CUDA forward pipe `src/neural/cuda/cuda_forward_pipe.cc` and its graph `src/neural/cuda/cuda_nn_graph.cc` (new layers or kernels go in `cuda_layers.cc` and `cuda_kernels.cu`), and `src/neural/trt/trt_forward_pipe.cc`.
   - A backend that does not implement the structure must reject the weights at load time, never compute silently wrong results.
2. **Static cross-check, item by item:** export vs. load order, weight layout (e.g. `nn.Linear` is `[out, in]`), tensor layout, normalization epsilons, activations, residual and mask handling, and anything that depends on board coordinates or padding. Python always runs at `MaxBoardSize` with the board in the top-left corner plus a mask; C++ runs at exactly `board_size x board_size`.
3. **Component unitests** in `src/tests/` against naive references, run with `--mode test` (see [TESTING.md](TESTING.md)). Tests of a GPU implementation go inside `#ifdef USE_CUDA` and only run in a GPU build. These only prove C++ agrees with itself, so step 4 is still required.
4. **End-to-end parity** with the tools in `train/torch/tools/`. Keep every artifact in a temporary directory (`<tmp>` below), never in tracked paths or `build/`. Prefix every Python tool command with `PYTHONDONTWRITEBYTECODE=1`, as below, so they do not leave `__pycache__/` in `train/torch/`; an `export` in an earlier shell call does not carry over. The tools import the `train/torch` packages, so run them from `train/torch` as modules (`python3 -m tools.<name>`), not by file path, and give `<tmp>` as an absolute path.
   - Build CPU engines out of tree:

     ```bash
     cmake -S . -B <tmp>/build-builtin -DCMAKE_BUILD_TYPE=Release && cmake --build <tmp>/build-builtin -j
     cmake -S . -B <tmp>/build-eigen -DBLAS_BACKEND=EIGEN -DCMAKE_BUILD_TYPE=Release && cmake --build <tmp>/build-eigen -j
     ```

   - Write a small test-network json in `<tmp>`. `MaxBoardSize` must be 19 (pysayuri always uses 19). The `Stack` must mix the new structure with existing blocks and cover at least two different `Args` configurations of it. Keep the channels small (e.g. 64). The `Train` section is optional.

     ```json
     {
         "NeuralNetwork" : {
             "NNType" : "Residual",
             "MaxBoardSize" : 19,
             "ResidualChannels" : 64,
             "PolicyHeadChannels" : 16,
             "ValueHeadChannels" : 16,
             "Activation" : "relu",
             "Stack" : [
                 "ResidualBlock",
                 "<NewStructure>",
                 { "Block" : "<NewStructure>", "Args" : { "<Key>" : "<another value>" } }
             ]
         }
     }
     ```

   - Generate random weights and compare. For each position, the comparison runs the C++ engine with the default `--engine-args` (`--no-winograd --no-fp16 -t 1`) on the `.txt`, and reads its input planes from `sayuri-raw_planes 0` and its outputs from `sayuri-raw_nn 0`. It then feeds the same planes to the python network of the `.pt` (pysayuri's `NetworkWrap`) in its own process. The positions are on 19x19, 13x13, and 9x9, and two of them set a rule set with `sayuri-setoption` to fill the rule planes. It checks winrate, drawrate, score, pass, and the full policy and ownership against `--tol` (default `1e-4`), and with `OutputsVersion` 3 also the scoring map, the second ownership layer. The planes follow the `EncoderVersion` of the json.

     ```bash
     cd train/torch
     PYTHONDONTWRITEBYTECODE=1 python3 -m tools.gen_random_weights -j <tmp>/net.json -o <tmp>/random
     PYTHONDONTWRITEBYTECODE=1 python3 -m tools.compare_raw_nn --pt <tmp>/random.pt --txt <tmp>/random.txt \
         --engine builtin=<tmp>/build-builtin/sayuri --engine eigen=<tmp>/build-eigen/sayuri
     ```

   - `SATURATED` means the outputs are pinned near 0/1 and would match even if the structure were wrong. Regenerate with a smaller `--noise` or `--weight-scale`.
   - A GPU backend (`CUDA`, `CUDNN`, or `TENSORRT`) is built out of tree the same way, e.g. `-DBLAS_BACKEND=CUDA`. Compare it with the default arguments and with the settings below, passed with `--engine-args`, which replaces the default arguments instead of appending to them.
   - The `--tol` of each backend and setting, on each board-size path below. An FP16 run drops `--no-fp16` from the default arguments (`--engine-args "--no-winograd -t 1"`):
     - `BUILT_IN` and `EIGEN`: the default `1e-4`.
     - `CUDA`, `CUDNN`, and `TENSORRT` with `--no-fp16`: the default `1e-4`.
     - `CUDA` in FP16: `5e-2`, or `1e-1` with Winograd (`--engine-args "-t 1"`).
     - `TENSORRT` in FP16: `5e-2`.
     - `CUDNN` in FP16: `2.5e-1`, because its convolutions accumulate in FP16.
   - An FP16 run only catches differences above its `--tol`, so the `--no-fp16` runs prove the structure. In FP16, `CUDNN` and `TENSORRT` pick their kernels by timing, so their results can change from run to run; one run is enough.
   - Board-size path: `compare_raw_nn.py` starts an engine per position and sets its board size with the GTP `boardsize` command. `CUDA` and `CUDNN` rebuild their graph at each board size, so the 13x13 and 9x9 positions run without the mask unless `--fixed-nn-boardsize 19` fixes the graph at 19x19. `TENSORRT` never shrinks its engine, which starts at the default board size 19, so they run with the mask unless `-s 9` starts it at 9x9 and lets it grow to each position's size. Check both paths; the 19x19 positions never use the mask.
   - A run above its listed `--tol` fails, even when a looser `--tol` would pass.
   - Every `TENSORRT` run, the default one included, needs `--no-cache-tensorrt-plan` in `--engine-args`. Otherwise it writes `trt-*` plan files into `train/torch` and keeps reusing them after a rebuild, so the comparison would run the old network.
5. **Negative control.** Prove the comparison is sensitive to the new structure: mutate only the `.txt` and expect `FAIL` rows against the original `.pt`. Check the rows, not only the final `SOME FAILED`, because a `SATURATED` position also prints `SOME FAILED`. Use at least one small scale on a parameter of the new structure, and one flip on a tensor of the new structure whose element order matters (e.g. along its last dimension). If a mutation still passes, that parameter does not reach the output; find out why before trusting step 4. Run the mutations on a CPU engine at the default `--tol`, as below; a looser one can pass them.

   ```bash
   cd train/torch
   PYTHONDONTWRITEBYTECODE=1 python3 -m tools.mutate_weights --pt <tmp>/random.pt --list
   PYTHONDONTWRITEBYTECODE=1 python3 -m tools.mutate_weights --pt <tmp>/random.pt --param <name> --scale 1.01 -o <tmp>/mut-scale.txt
   PYTHONDONTWRITEBYTECODE=1 python3 -m tools.mutate_weights --pt <tmp>/random.pt --param <name> --flip-dim <dim> -o <tmp>/mut-flip.txt
   PYTHONDONTWRITEBYTECODE=1 python3 -m tools.compare_raw_nn --pt <tmp>/random.pt --txt <tmp>/mut-scale.txt --engine builtin=<tmp>/build-builtin/sayuri
   ```

6. **Report** a positions x backends table with the max differences, the negative-control results, and what was not validated (backends not built such as OpenBLAS or CUDA, symmetries other than 0, and so on).

### Known Pitfalls

- Both sides run on the planes of the C++ encoder, so the comparison cannot catch a wrong plane. The encoder unitests in `src/tests/test_encoder.cc` cover the planes, and the planes the training rebuilds from the npz data must match `sayuri-raw_planes`.
- `Config` asserts `Train.TrainDirectory` and `Train.StorePath`; `gen_random_weights.py` fills them when missing.
- `gen_random_weights.py` adds `--noise` after scaling the weight matrices by `--weight-scale`, so a wider network needs a lower `--noise` to avoid saturation; too little noise flattens the outputs and hides differences.
- `mutate_weights.py` only reaches `named_parameters()`; buffers such as the BN running statistics are not listed and cannot be mutated with it.
