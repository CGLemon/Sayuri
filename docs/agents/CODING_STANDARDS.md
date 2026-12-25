## Coding Standards

Document for the code conventions of the Sayuri repo. The general rules apply to all code; the cases cover specific C++ constructs.

### Formatting

The repo's `.clang-format` sets whitespace, indentation, braces, line length, pointer and reference alignment, include order, and namespace indentation and closing comments; do not hand-tune them. Do not reorder unrelated includes, comments, or formatting, and limit formatting changes to files you actually touch.

The repo's `.pre-commit-config.yaml` provides a `clang-format` hook; [CLAUDE.md](../../CLAUDE.md) gives the command for C++ files under `src/`. The hook only matches `.cc`/`.cpp`/`.h`/`.hpp` and skips `.cu` files. The `.cu` files are not formatter-clean, so never run clang-format on a whole `.cu` file; format only the changed lines with clang-format 18, the hook's version, because other versions can format differently. `pip install clang-format==18.1.8` provides both `clang-format` and `git-clang-format`. `--force` is needed because `git clang-format` refuses files with unstaged changes:

```bash
git clang-format --force --binary <clang-format 18> -- <changed .cu files>
```

### General Rules

**Match the surrounding code.** Where these rules leave a choice open, write code that reads like the file you are in.

**Naming.** Names follow the [Naming section](https://google.github.io/styleguide/cppguide.html#Naming) of the Google C++ Style Guide. Only that section of the guide applies here. Three deviations: every function, accessors included, is PascalCase (`GetBoardSize()`, not `board_size()`); a file-scope static takes the `k` prefix even when it is not `const` (`kGtpCommandsList`); and macros take no project prefix (`MAX_BOARD_SIZE`). Keep each name's existing spelling, even a one-word form Google would split, such as the `boardsize` parameter beside the `board_size_` member. Do not give a type a generic name that the system or another module may also use, such as `Pattern`: pick a specific name, or nest the type in the class that owns it (`RuleSet::Pattern`).

**Comments.** Write a comment only when an AI agent reading the code alone could not understand it; otherwise write none:

1. If the code can be read directly, the comment is redundant. Do not restate what the code or a name (function, variable, macro, flag, or test) already says, and do not explain what a language, library, or domain term means.
2. Otherwise, write only the missing piece, such as where the data comes from, the reason for a choice, or a non-obvious constraint. One short `//` line is usually enough.

```cpp
// Bad: most of it can be read from the code and the test name.
// The NCHW layout, one column per intersection: (3, 4), (1, 1), (-2, 0)
// and (0, 0). A constant vector keeps its value because the mean is not
// subtracted, and the zero vector stays zero thanks to the epsilon. The
// expected values come from the RMSNorm of train/torch.

// Good: only what the code cannot show, the source of the expected values.
// The expected values are computed by the RMSNorm of train/torch.
```

**License headers.** Most files have no license header; do not add one. Keep the third-party license headers that some files carry (e.g. `src/utils/threadpool.h`, `src/utils/cppattributes.h`) intact.

**C++ standard and file layout.** Preserve C++17 compatibility — do not introduce syntax or standard-library dependencies that require a newer standard. Use `.cc` / `.h` for C++ and `.cu` for CUDA kernels; keep subsystems separated by directory and do not collapse unrelated modules into one file.

**Other languages.** Follow the file you are in.

- Python (`train/torch/`, `rl/`): `snake_case` functions/variables, `PascalCase` classes, 4-space indent. There is no formatter config (no `pyproject.toml`/`.flake8`), so match the existing file.
- For Python, config files, and Markdown, follow the style already present in the file and keep diffs minimal; do not do broad cross-language reformatting just to make things look cleaner.

### Cases

Older code does not follow every case yet. Follow them in the lines you write or change, and leave the rest as it is.

**Case 1 — Header guards use `#pragma once`, never `#ifndef` include guards.** Every header opens with it.

**Case 2 — Use a `class` for a behavior-bearing type and a `struct` for a plain data container, and define both in the header.** Only a `struct` that is nothing but the row of a constant table in one `.cc`, such as `NamedRuleSet` in `src/game/rule_set.cc`, stays in that `.cc`. A type that functions take or return goes in the header. Types used only by tests may stay in their `src/tests/*.cc`.

**Case 3 — Prefer `enum class` with an explicit `: int` underlying type.** A plain `enum` still appears for small, locally scoped sets; match what the surrounding file does.

**Case 4 — Use `auto` / `const auto` for deduced locals, and `std::make_unique` for ownership:**

```cpp
const auto boardsize = GetBoardSize();
auto loop = std::make_unique<GtpLoop>();
```

**Case 5 — Type aliases use `using` (not `typedef`) inside class scope.**

**Case 6 — Smart pointers express ownership: `std::unique_ptr` for exclusive ownership (default-initialized `{nullptr}`), `std::shared_ptr` only where genuinely shared.**

**Case 7 — Namespaces are module-scoped.** You will see `cuda`, `trt`, and `unitest`.

**Case 8 — `const`-correctness: mark read-only member functions and immutable value params `const`:**

```cpp
bool Valid() const;
void Reset(const int boardsize);
```

**Case 9 — Use `std::string` for strings and `std::array` for fixed-size arrays, not `const char*` and C arrays.** Keep `const char*` only where an outside interface asks for it: a C API, an override, a printf format, or `__FILE__`. Keep C arrays only in `.cu` device code. A `std::string` cannot be `constexpr` in C++17, so a table of strings is `const` and must not be read before `main()`:

```cpp
// Bad
constexpr const char* kTaxNames[] = {"seki", "group", "boundary"};

// Good
const std::array<std::string, 3> kTaxNames = {"seki", "group", "boundary"};
```

**Case 10 — Write a function as a non-static member of the class it serves, not as a free function or a `static` member.** When callers have no object, give the class one static function, `Get()`, that returns a function-local static object, and call the member on it. Test helpers in `src/tests/` and `.cu` device code are exempt.

```cpp
// Bad: a helper in the anonymous namespace of rule_set.cc, and a static factory.
std::vector<std::string> Split(const std::string& text, const char delimiter);
static RuleSet FromName(const std::string& name);

// Good: both are non-static members of RuleSet.
const auto japanese = RuleSet::Get().FromName("japanese");
```
