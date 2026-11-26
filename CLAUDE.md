# Sayuri Agent Guide

This file applies to all agent tasks that modify code, configuration, documentation, or scripts in the Sayuri repo. Understand the request and the relevant subsystem first, then make the smallest necessary change; do not treat this project like a generic web or CRUD app, and do not expand the work into unrelated refactors.

## Overview

- Sayuri is a Go engine built primarily with C++17 and CMake. Its core runtime modes are `gtp`, `selfplay`, and `benchmark` (with an additional `test` mode for unitests).
- The engine lives in `src/`, with subsystems such as `game`, `mcts`, `neural`, `pattern`, `selfplay`, `benchmark`, and `utils`.
- The repo also includes Bash-based self-play/RL workflows and Python training tools, so tasks may span C++, Bash, Python, config files, and documentation.
- The agent's first responsibility is to identify the modules and source documents that match the request, then make the minimum necessary change. Do not assume the architecture up front, and do not reorganize the repo opportunistically.

## Where to Look

The detailed guides live in `docs/` and are not loaded automatically. Read the matching guide before starting the work it covers:

| When | Read |
| --- | --- |
| Every task: steps, minimum validation, and the final report | [docs/WORKFLOW.md](docs/WORKFLOW.md) |
| Writing or editing code (C++, Python, Bash) | [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) |
| Adding or changing unitests | [docs/TESTING.md](docs/TESTING.md) |
| Adding or changing a network structure (a block, layer, head, or weight-file entry) | [docs/NETWORK_VALIDATION.md](docs/NETWORK_VALIDATION.md) |
| Locating a module, changing CMake options, or touching `build.bat` | [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) |

## Quick Commands

- Update submodules before working with a fresh checkout:

```bash
git submodule update --init --recursive
```

- Standard build flow:

```bash
cmake -S . -B build
cmake --build build -j
```

- `CMakeLists.txt` collects the sources at configure time (`file(GLOB)`, and `aux_source_directory` for the CUDA/TensorRT sources). After adding or removing a `.cc` or `.cu` file (including `src/tests/test_*.cc`), re-run `cmake -S . -B build` before building: otherwise a new file is silently left out of the binary, and a removed file breaks the build. A new source directory must be added to both `CMakeLists.txt` and `build.bat`.

- Common smoke check:

```bash
./build/sayuri --help
```

- Run the unitests:

```bash
./build/sayuri --mode test
```

- If the task requires actually running the engine, validate with a weights file. The engine reads GTP commands from stdin, so pipe them in, or it waits for input forever:

```bash
printf 'genmove b\nquit\n' | ./build/sayuri -w <weights file> -t 1 -p 400 --use-optimistic-policy
```

- When editing C++ files under `src/`, format them with the repo's `clang-format` pre-commit hook. The hook skips `.cu` files; [docs/CODING_STANDARDS.md](docs/CODING_STANDARDS.md) explains how to format those:

```bash
pre-commit run clang-format --files <changed-files>
```

## Guardrails

### High-Risk Paths

Treat the following paths as high-risk or non-routine areas. Do not modify them unless the task explicitly requires it:

- `third_party/`
- `build/`
- `img/` (images, most of them used by `README.md`, and a sample SGF)
- Untracked local artifacts such as weights, snapshots, self-play data, and training outputs

### Change Rules

- Keep the change scope as small as possible. Only modify the files and code blocks required to complete the task.
- Do not leave machine-specific absolute paths in tracked examples, shared configs, or documentation. If local testing needs absolute paths, keep them in untracked files or on the command line.
- If you change CLI behavior, config options, runtime modes, training flow, or usage instructions, review and update the related docs and examples as needed, commonly including:
  - `README.md`
  - `docs/COMPILE.md`
  - `bash/README.md`
  - `bash/CONFIG.md`
  - `bash/configs/`
  - `train/README.md`
- Do not perform unrelated refactors, bulk renames, or large file moves unless the task itself is a refactor.
- If the work may touch data formats, weights, benchmark outputs, or historical snapshots, confirm that those files are truly in scope before editing them.
