## Workflow

### Steps

1. Use search and file reading to build context first. Confirm the relevant modules, configs, documents, and entrypoints before editing.
2. Write a short implementation plan before making changes, stating what will be edited, why, and what will remain untouched.
3. Implement with the minimum-change principle. Do not turn a focused request into a cross-subsystem rewrite.
4. Validate as close to the changed surface as possible, with at least the Minimum Validation below.
5. When the task changed code under `src/`, `train/`, or `bash/`, review it with the `two-axis-review` skill, passing `HEAD` as the fixed point and the plan file the task follows as the spec; when it follows no plan, pass that there is no spec. Fix the findings that hold and repeat step 4 for what the fixes touched.
6. In the final report, list the files changed, the validation performed, anything not validated, the review findings left unfixed and why, and any remaining risks.

### Minimum Validation

- C++ source changes, including unitests: rebuild with `cmake --build build -j` (`sayuri` is the only target, and the unitests are compiled into it); re-run the configure step first if `.cc` or `.cu` files were added or removed. Then run `./build/sayuri --mode test`; the whole run takes under a second. If the build setup cannot produce a runnable binary, still rebuild it and report that unitests were not runnable from the current setup.
- Changes under `src/neural/cuda/`, or to unitests inside `#ifdef USE_CUDA`: those unitests are compiled only into a GPU build (`-DBLAS_BACKEND=CUDA`, `CUDNN`, or `TENSORRT`), so a default build passes without running them. Run `--mode test` on a GPU build as well, or report that they were not run.
- CLI, startup flow, or option changes: validate `./build/sayuri --help` at minimum, and add a mode-specific smoke check when needed (the Quick Commands in [CLAUDE.md](../../CLAUDE.md) give one per mode).
- New or changed network structures, and changes to how a backend computes one: follow [NETWORK_VALIDATION.md](NETWORK_VALIDATION.md), including the negative control.
- Bash, Python, docs, or config changes: cross-check that referenced commands, paths, filenames, and linked docs exist and stay consistent.
