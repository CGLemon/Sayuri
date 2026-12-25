<!--
Maintainer note: keep this file, together with the docs/agents/WORKFLOW.md it imports, to the facts every
session needs and under 200 lines. Task-specific guides go in docs/agents/ and are listed in Where to Look.
-->

# Sayuri Agent Guide

This file applies to all agent tasks that modify code, configuration, documentation, or scripts in the Sayuri repo. Understand the request and the relevant subsystem first, then make the smallest necessary change; do not treat this project like a generic web or CRUD app, and do not expand the work into unrelated refactors.

## Overview

- Sayuri is a Go engine built primarily with C++17 and CMake. Its core runtime modes are `gtp`, `selfplay`, and `benchmark` (with an additional `test` mode for unitests).
- The engine lives in `src/`, with subsystems such as `game`, `mcts`, `neural`, `pattern`, `selfplay`, `benchmark`, and `utils`.
- `src/main.cc` switches between the modes based on `mode`. `src/config.cc` registers every CLI option (the `--help` output) and resolves the runtime defaults such as threads and batch size.
- The repo also includes a Python self-play/RL loop (`rl/run.py`) and Python training tools, so tasks may span C++, Python, config files, and documentation. `rl/README.md` and `rl/CONFIG.md` are the primary workflow and configuration references, and `train/README.md` documents the Python tools.

## Workflow

Every task follows the steps, minimum validation, and final report in the guide imported below:

@docs/agents/WORKFLOW.md

## Where to Look

These guides are not loaded automatically. Read the matching guide before starting the work it covers:

| Before you | Read | It covers |
| --- | --- | --- |
| Edit a `.cc`, `.h`, or `.cu` file under `src/`, or a Python script under `train/` or `rl/` | [docs/agents/CODING_STANDARDS.md](docs/agents/CODING_STANDARDS.md) | Naming, include, and comment conventions, `.cu` formatting, and Python style |
| Add or edit a file under `src/tests/` | [docs/agents/TESTING.md](docs/agents/TESTING.md) | The `UNITEST` harness, the `EXPECT_*` assertions, and where test code belongs |
| Add or change a network structure (a block, layer, head, or weight-file entry), or change how a backend computes one (a forward pipe, layer, kernel, or precision setting), e.g. in `train/torch/network/`, `src/neural/description.h`, `src/neural/loader.cc`, or a backend under `src/neural/blas/`, `src/neural/cuda/`, or `src/neural/trt/` | [docs/agents/NETWORK_VALIDATION.md](docs/agents/NETWORK_VALIDATION.md) | The Python-vs-C++ parity procedure, its negative control, and known pitfalls |
| Start a feature that goes from a task to a PR through working docs in `ai_context/` | [.claude/flows/feature_flow.md](.claude/flows/feature_flow.md) | The prompt for each step, from `task.md` through the phase plans to the PR, and the skill each step uses |
| Start a study that answers a question with experiment runs through working docs in `ai_context/` | [.claude/flows/experiment_flow.md](.claude/flows/experiment_flow.md) | The prompt for each step, from `question.md` through the experiment rounds to `report.md`, and the skill each step uses |

## Quick Commands

- Update submodules before working with a fresh checkout:

```bash
git submodule update --init --recursive
```

- Standard build flow, smoke check, and unitests. The build keeps whatever configuration `build/` already has, so build any other configuration (another backend or CMake option) in a temporary directory outside the repo instead, e.g. with `-B <tmp>/build-cuda -DBLAS_BACKEND=CUDA`:

```bash
cmake -S . -B build
cmake --build build -j
./build/sayuri --help
./build/sayuri --mode test
```

- If the task requires actually running the engine, validate with a weights file. The engine reads GTP commands from stdin and exits only on `quit`, so pipe them in and end them with `quit`: when the input ends without it, the engine does not exit but keeps running at full CPU.

```bash
printf 'genmove b\nquit\n' | ./build/sayuri -w <weights file> -t 1 -p 400 --use-optimistic-policy
```

- Smoke checks for the other two modes. `selfplay` needs an existing `--target-directory` (use a temporary one outside the repo), and it exits with code 0 even when it stops with an `ABORT: ...` message, so check its log for `Finish the self-play loop`:

```bash
./build/sayuri --mode benchmark -w <weights file> -t 1 -p 50
./build/sayuri --mode selfplay -w <weights file> -t 1 -p 8 -s 9 --num-games 1 --target-directory <tmp>
```

- On a CPU backend (the default build), a large network makes the three runs above take minutes, and `benchmark` does so at any `-p`. Lower `-p` for the other two when the search result does not matter, or drop `-w` to run on a dummy network: that is fast and checks the CLI and the mode plumbing, but not the network.

- When editing C++ files under `src/`, run the repo's pre-commit hooks on them: they format the files with `clang-format` and check the rules a tool can enforce. The `clang-format` hook skips `.cu` files; [docs/agents/CODING_STANDARDS.md](docs/agents/CODING_STANDARDS.md) explains how to format those:

```bash
pre-commit run --files <changed-files>
```

## Gotchas

- `CMakeLists.txt` collects the sources at configure time (`file(GLOB)`, and `aux_source_directory` for the CUDA/TensorRT sources). After adding or removing a `.cc` or `.cu` file (including `src/tests/test_*.cc`), re-run `cmake -S . -B build` before building: otherwise a new file is silently left out of the binary, and a removed file breaks the build. A new source directory must be added to both `CMakeLists.txt` and `build.bat`.
- An unknown `BLAS_BACKEND` value silently falls back to the built-in backend; check the `Backend is ...` line of the configure output. `docs/COMPILE.md` documents the supported backends and the common CMake options; `CMakeLists.txt` also has the less common `USE_AVX`, `USE_FAST_PARSER`, and `SELF_CHECK`.
- `-DSPECIFIC_BOARD_SIZE=<n>` (the max board size, up to 25; 0 disables it) also makes `n` the default `--board-size`, so such a build starts on an `n x n` board unless `-s` or GTP `boardsize` says otherwise.
- `build.bat` is a Windows build script, independent of CMake. It compiles the `src/` directories it lists with `gcc` (Eigen) or `nvcc` (CUDA) only, and takes none of the CMake options (e.g. the board size is always 19). It still requests C++14 (`-std=c++14` / `/std:c++14`), but the sources need C++17 (e.g. `std::is_enum_v` in `src/utils/option.h`).

## Guardrails

### High-Risk Paths

Treat the following paths as high-risk or non-routine areas. Do not modify them unless the task explicitly requires it:

- `third_party/`
- `build/` (build into it with the standard build flow, but do not edit or delete its contents by hand, and do not reconfigure it with other CMake options)
- `img/` (images, most of them used by `README.md`, and a sample SGF)
- Untracked local artifacts such as weights, snapshots, self-play data, and training outputs

### Change Rules

- Keep the change scope as small as possible: only modify the files and code blocks required to complete the task, and do not perform unrelated refactors, bulk renames, or large file moves unless the task itself is a refactor.
- Do not leave machine-specific absolute paths in tracked examples, shared configs, or documentation. If local testing needs absolute paths, keep them in untracked files or on the command line.
- If you change CLI behavior, GTP commands, config options, runtime modes, training flow, or usage instructions, review and update the related docs and examples as needed, commonly including `README.md`, `docs/COMPILE.md`, `docs/ANALYZE.md` (the GTP analysis commands), `rl/README.md`, `rl/CONFIG.md`, `rl/configs/`, and `train/README.md`.
- If a change makes `docs/agents/WORKFLOW.md` or a guide in Where to Look outdated, update it in the same change.
- If the work may touch data formats or benchmark outputs, confirm that they are truly in scope before editing them.
