## New Network Structure Validation

Use this flow whenever a task adds or changes a network structure (a block, layer, head, or weight-file entry) that must run in both the Python trainer and the C++ engine. The goal is to prove both sides produce the same outputs from the same weights. Do not assume which structure is under test; apply every step to whatever the task introduces.

Also use it when a task changes how a backend computes an existing structure (a forward pipe, layer, kernel, or precision setting) without changing the structure itself. The structures that run through the changed code are then the ones under test, the Python side stays the reference, and step 4 must run on every backend the change touches.

### Steps

1. **Map the change on both sides.**
   - Python: the module in `train/torch/network/module.py`, how `train/torch/network/network.py` parses the `Stack` component (read from the json by `train/torch/common/config.py`) and its `Args`, the collector order (which is the export order), `shape_to_text` / `tensors_to_text`, and the network `version`. `train/torch/network/export.py` writes the weight file: the info header (where a new weight-file entry goes), the stack names from `get_stack_name`, then the struct and the parameters in collector order.
   - C++: `src/neural/description.h`, `src/neural/loader.cc` (`ParseStruct` layer shapes, `CheckMisc` version and supported components, `FillBlock` read order and shape checks), and every backend, including buffer-size computations: `src/neural/blas/blas_forward_pipe.cc`, the CUDA forward pipe `src/neural/cuda/cuda_forward_pipe.cc` and its graph `src/neural/cuda/cuda_nn_graph.cc` (new layers or kernels go in `cuda_layers.cc` and `cuda_kernels.cu`), and `src/neural/trt/trt_forward_pipe.cc`.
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

   - Generate random weights and compare. The generator perturbs every parameter, including constant-initialized ones (norm gammas = 1, biases = 0), because default values hide loading bugs. The comparison runs pysayuri `raw_nn` on the `.pt` and C++ `sayuri-raw_nn 0` with the default `--engine-args` (`--no-winograd --no-fp16 -t 1`) on the `.txt`, over 19x19, 13x13, and 9x9 positions, and checks winrate, drawrate, score, pass, and the full policy and ownership against `--tol` (default `1e-4`; the outputs carry at least 6 decimals, except the score, which C++ prints with 6 significant digits, so the score is compared as a relative difference). The smaller boards exercise the Python padding/mask path against the exact-size C++ path.

     ```bash
     cd train/torch
     PYTHONDONTWRITEBYTECODE=1 python3 -m tools.gen_random_weights -j <tmp>/net.json -o <tmp>/random
     PYTHONDONTWRITEBYTECODE=1 python3 -m tools.compare_raw_nn --pt <tmp>/random.pt --txt <tmp>/random.txt \
         --engine builtin=<tmp>/build-builtin/sayuri --engine eigen=<tmp>/build-eigen/sayuri
     ```

   - `SATURATED` means the outputs are pinned near 0/1 and would match even if the structure were wrong. Regenerate with a smaller `--noise` or `--weight-scale`.
   - For a GPU backend (built out of tree the same way, e.g. `-DBLAS_BACKEND=CUDA`), also compare with `--engine-args`, which replaces the default arguments instead of appending to them:
     - Masked path: `--fixed-nn-boardsize 19` fixes the GPU graph at 19x19, so a smaller board, e.g. board size 9, runs inside the graph with a mask. Without it, the graph follows the board size and never uses the mask. `compare_raw_nn.py` sets the board size with the GTP `boardsize` command, so with `--engine-args "--no-winograd --no-fp16 -t 1 --fixed-nn-boardsize 19"` its 13x13 and 9x9 positions check the masked path at the default `--tol`; its 19x19 positions do not use the mask.
     - FP16: `--engine-args "--no-winograd -t 1"` with a looser `--tol`, such as `1e-2`.
     - These tolerances are for the `CUDA` backend. On a GPU with TF32 support, `CUDNN` and `TENSORRT` compute FP32 with TF32 (the engine does not turn it off), so `--no-fp16` runs of a correct structure can still show `FAIL` rows: for one test network, differences up to about `2e-3` were measured, against about `3e-6` on `CUDA`. The `CUDNN` result also changes from run to run, because cuDNN picks each convolution algorithm by timing and only some of them use TF32. In FP16, `CUDNN` reached about `2e-2`. So prove the structure on `CUDA` first. On the other two, loosen `--tol` only as far as needed (`1e-2` was enough in those runs, except `CUDNN` in FP16, which passed at `5e-2`), report the value used, and repeat a step 5 flip mutation on that engine at the same `--tol` to show that the looser comparison still fails on a wrong structure.
     - `TENSORRT` also needs `--no-cache-tensorrt-plan` in `--engine-args`. Otherwise the engine writes its plan cache (`trt-*` files) into the current directory, `train/torch`, and reuses it while the weights file and the settings are unchanged, even after `src/neural/trt/trt_forward_pipe.cc` has been changed and rebuilt, so the comparison would run the old network.
5. **Negative control.** Prove the comparison is sensitive to the new structure: mutate only the `.txt` and expect `FAIL` rows against the original `.pt`. Check the rows, not only the final `SOME FAILED`, because a `SATURATED` position also prints `SOME FAILED`. Use at least one small scale on a parameter of the new structure, and one flip on a tensor of the new structure whose element order matters (e.g. along its last dimension). If a mutation still passes, that parameter does not reach the output; find out why before trusting step 4. Run the mutations on a CPU engine at the default `--tol`, as below: a small scale such as `1.01` can change the outputs by less than `1e-2`, so a looser `--tol` (e.g. the FP16 one) passes it and only detects larger mutations such as a flip.

   ```bash
   cd train/torch
   PYTHONDONTWRITEBYTECODE=1 python3 -m tools.mutate_weights --pt <tmp>/random.pt --list
   PYTHONDONTWRITEBYTECODE=1 python3 -m tools.mutate_weights --pt <tmp>/random.pt --param <name> --scale 1.01 -o <tmp>/mut-scale.txt
   PYTHONDONTWRITEBYTECODE=1 python3 -m tools.mutate_weights --pt <tmp>/random.pt --param <name> --flip-dim <dim> -o <tmp>/mut-flip.txt
   PYTHONDONTWRITEBYTECODE=1 python3 -m tools.compare_raw_nn --pt <tmp>/random.pt --txt <tmp>/mut-scale.txt --engine builtin=<tmp>/build-builtin/sayuri
   ```

6. **Report** a positions x backends table with the max differences, the negative-control results, and what was not validated (backends not built such as OpenBLAS or CUDA, symmetries other than 0, and so on).

### Known Pitfalls

- pysayuri forces the network board size to 19, whatever the json says.
- pysayuri `raw_nn` prints to stderr; C++ `sayuri-raw_nn` prints the GTP response to stdout.
- `Config` asserts `Train.TrainDirectory` and `Train.StorePath`; `gen_random_weights.py` fills them when missing.
- Large noise saturates the outputs; the defaults (`--noise 0.1 --weight-scale 0.5`) are a starting point, not a guarantee.
- `mutate_weights.py` only reaches `named_parameters()`; buffers such as the BN running statistics are not listed and cannot be mutated with it.
