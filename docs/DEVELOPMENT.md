## Development

Document for the repo layout and the build details that [COMPILE.md](COMPILE.md) does not cover.

### Project Structure

- `src/`
  - Main engine code and runtime entrypoint. `src/main.cc` switches between `gtp`, `selfplay`, `benchmark`, and `test` based on `mode`.
  - `src/config.cc` registers every CLI option (the `--help` output) and resolves the runtime defaults such as threads and batch size.
  - `src/game/` contains board logic, GTP, SGF, rules, and core data structures.
  - `src/mcts/` contains search, node structures, time control, and parameters.
  - `src/neural/` contains network loading, encoding, forward pipelines, and training-data structures.
  - `src/pattern/` contains the move patterns and their MM-trained gammas (`--patterns`, `--gammas-policy-factor`).
  - `src/selfplay/` contains the self-play data generation pipeline.
  - `src/benchmark/` contains the benchmark flow.
  - `src/tests/` contains the repo-local unitest code and helpers (`unitest.h`, `unitest.cc`, plus `test_*.cc` files).
  - `src/utils/` contains shared utilities such as logging, threadpool, filesystem helpers, and option parsing (the options themselves are registered in `src/config.cc`).
- `build.bat`
  - Windows build script, independent of CMake. It compiles the `src/` directories it lists with `gcc` (Eigen) or `nvcc` (CUDA) only, and takes none of the CMake options (e.g. the board size is always 19). It still requests C++14 (`-std=c++14` / `/std:c++14`), but the sources need C++17 (e.g. `std::is_enum_v` in `src/utils/option.h`).
- `bash/`
  - Self-play and training scripts. `bash/README.md` and `bash/CONFIG.md` are the primary workflow and configuration references.
- `train/`
  - Python training and utility scripts, including training, PySayuri, and visualization tools under `train/torch/`. `train/README.md` documents their usage.
  - `train/torch/tools/` contains the Python-vs-C++ network parity tools used by the [New Network Structure Validation](NETWORK_VALIDATION.md) flow.
- `bash/configs/`
  - Engine, self-play, and example settings. Shared examples must stay portable and must not hardcode machine-local paths.
- `docs/`, `README.md`
  - Project documentation and usage guides. `docs/` also holds the agent guides listed in the "Where to Look" table of `CLAUDE.md`.

### CMake Options

[COMPILE.md](COMPILE.md) documents `-DBLAS_BACKEND=EIGEN|OPENBLAS|CUDA|CUDNN|TENSORRT`, `-DUSE_ZLIB=1`, `-DSPECIFIC_BOARD_SIZE=<n>` (the max board size, up to 25; 0 disables it), and `-DDISABLE_FP16=1`. What it does not cover:

- `-DSPECIFIC_BOARD_SIZE=<n>` also makes `n` the default `--board-size`, so such a build starts on an `n x n` board unless `-s` or GTP `boardsize` says otherwise.
- An unknown `BLAS_BACKEND` value silently falls back to the built-in backend; check the `Backend is ...` line of the configure output.
- Less common options: `-DUSE_AVX=1`, `-DUSE_FAST_PARSER=1`, `-DSELF_CHECK=1`.
