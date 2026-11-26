## Workflow

Document for the steps, the minimum validation, and the final report of every agent task in the Sayuri repo.

### Steps

1. Use search and file reading to build context first. Confirm the relevant modules, configs, documents, and entrypoints before editing.
2. Write a short implementation plan before making changes, stating what will be edited, why, and what will remain untouched.
3. Implement with the minimum-change principle. Do not turn a focused request into a cross-subsystem rewrite.
4. Validate as close to the changed surface as possible. This repo's default strategy is "build + targeted smoke check + required documentation consistency check"; run the unitests with `./build/sayuri --mode test` when test code is involved.
5. In the final report, list the files changed, the validation performed, anything not validated, and any remaining risks.

### Minimum Validation

- C++ source changes: rebuild with `cmake --build build -j` (`sayuri` is the only target); re-run the configure step first if `.cc` files were added or removed.
- Unitest changes: rebuild `sayuri` (the unitests are compiled into it) and run `./build/sayuri --mode test`. If the build setup cannot produce a runnable binary, still rebuild it and report that unitests were not runnable from the current setup.
- CLI, startup flow, or option changes: validate `./build/sayuri --help` at minimum, and add a mode-specific smoke check when needed.
- New or changed network structures: follow [NETWORK_VALIDATION.md](NETWORK_VALIDATION.md), including the negative control.
- Bash, Python, docs, or config changes: cross-check that referenced commands, paths, filenames, and linked docs exist and stay consistent.

### Task Description Format

Recommended task description format:

```text
Goal:
Relevant paths/modules:
Constraints:
Validation:
Explicit non-goals:
```
