## Coding Standards

Document for the code conventions of the Sayuri repo.

### Formatting

The repo's `.pre-commit-config.yaml` provides a `clang-format` hook; [CLAUDE.md](../../CLAUDE.md) gives the command for C++ files under `src/`. The hook only matches `.cc`/`.cpp`/`.h`/`.hpp` and skips `.cu` files. The `.cu` files are not formatter-clean, so never run clang-format on a whole `.cu` file; format only the changed lines with clang-format 18, the hook's version, because other versions can format differently. `pip install clang-format==18.1.8` provides both `clang-format` and `git-clang-format`. `--force` is needed because `git clang-format` refuses files with unstaged changes:

```bash
git clang-format --force --binary <clang-format 18> -- <changed .cu files>
```

### Conventions

The C++ style is enforced by the repo's `.clang-format` (LLVM-based, C++17). Rather than memorize rules, run the formatter on the files you touched and match the surrounding code. The cases below document the conventions you will see, each with a real example so you can write code that reads like the existing code.

**Case 0 — `.clang-format` is authoritative; let it do the formatting.**
Do not hand-tune whitespace, alignment, or include order. The key settings are:

```yaml
BasedOnStyle: LLVM
Standard: c++17
IndentWidth: 4            # 4-space indent, UseTab: Never
ColumnLimit: 100
BreakBeforeBraces: Attach # opening brace on the same line
PointerAlignment: Left
ReferenceAlignment: Left
SortIncludes: true
IncludeBlocks: Regroup    # <...> block, then "..." block
AllowShortFunctionsOnASingleLine: Empty
AllowShortIfStatementsOnASingleLine: Never
IndentCaseLabels: true
NamespaceIndentation: None
AccessModifierOffset: -4
```

**Case 1 — Header guards use `#pragma once`, never `#ifndef` include guards.**
Every header opens with it:

```cpp
#pragma once
```

**Case 2 — Class and struct names are PascalCase.** Use a `class` for behavior-bearing types and a `struct` for plain data containers:

```cpp
class Board { ... };           // behavior-bearing

struct InputData {             // plain data container
    InputData() {
        planes.fill(0.f);
    };

    float komi{0.f};
    int board_size{-1};
    ...
};
```

**Case 3 — Methods and free functions are PascalCase:**

```cpp
void Reset(const int boardsize);
int GetBoardSize() const;

void StartGtpLoop();
void DumpLicense();
```

**Case 4 — Member variables use a trailing underscore and snake_case:**

```cpp
std::array<VertexType, kNumVertices> state_;
std::uint64_t hash_;
int board_size_;

std::unique_ptr<NetworkForwardPipe> pipe_{nullptr};
Cache nn_cache_;
std::atomic<size_t> num_queries_;
```

**Case 5 — Locals and parameters use snake_case (no trailing underscore):**

```cpp
void Board::ResetBoard() {
    const auto boardsize = GetBoardSize();
    for (int vtx = 0; vtx < kNumVertices; ++vtx) {
        ...
    }
}
```

**Case 6 — Constants, enum items, and file-scope static identifiers use a `k` prefix + PascalCase:**

```cpp
static constexpr int kDefaultBoardSize = MAX_BOARD_SIZE;
static constexpr int kNumIntersections = kBoardSize * kBoardSize;
static constexpr int kPass = kNumVertices + 1;

static constexpr int kInputChannels = 43;
```

**Case 7 — Prefer `enum class` with an explicit `: int` underlying type and `k`-prefixed members:**

```cpp
enum class Activation : int {
    kIdentity = 0,
    kReLU = 1,
    kELU = 2,
    ...
};
```

A plain `enum` still appears for small, locally-scoped sets — match whatever the surrounding file already does:

```cpp
enum Ensemble { kDirect, kRandom, kAverage };
```

**Case 8 — Includes: own header first, then a sorted `<...>` block, then a sorted `"..."` block, separated by blank lines.** clang-format's `Regroup` produces this; do not reorder it by hand:

```cpp
#include "config.h"

#include <algorithm>
#include <cstdlib>
#include <fstream>
...

#include "game/board.h"
#include "game/symmetry.h"
#include "mcts/lcb.h"
...
```

**Case 9 — Pointers and references bind left (to the type):**

```cpp
void Initialize(const std::string& weights);
std::unique_ptr<NetworkForwardPipe> pipe_{nullptr};
```

**Case 10 — Braces attach, 4-space indent, 100-column limit; no short `if`/`for` collapsed onto one line.** A representative body:

```cpp
void Board::Reset(const int boardsize) {
    SetBoardSize(boardsize);

    ResetBoard();
    ResetBasicData();
}
```

**Case 11 — Use `auto` / `const auto` for deduced locals, and `std::make_unique` for ownership:**

```cpp
const auto boardsize = GetBoardSize();
auto loop = std::make_unique<GtpLoop>();
```

**Case 12 — Type aliases use `using` inside class scope (not `typedef`):**

```cpp
using Inputs = InputData;
using Result = OutputResult;
using Cache = HashKeyCache<Result>;
using PolicyVertexPair = std::pair<float, int>;
```

**Case 13 — Smart pointers express ownership: `std::unique_ptr` for exclusive ownership (default-initialized `{nullptr}`), `std::shared_ptr` only where genuinely shared:**

```cpp
std::unique_ptr<NetworkForwardPipe> pipe_{nullptr};
```

**Case 14 — Namespaces are module-scoped, not indented, and closed with a trailing comment.** You will see `cuda`, `trt`, and `unitest`:

```cpp
namespace unitest {
// ...
} // namespace unitest
```

**Case 15 — `const`-correctness: mark read-only member functions and immutable value params `const`:**

```cpp
bool Valid() const;
void Reset(const int boardsize);
```

**Case 16 — Comments are sparse and intent-focused: a short `//` line above a declaration, not heavyweight doc-comment blocks:**

```cpp
// Reset the board size and clear the board.
void Reset(const int boardsize);

// The board contents.
std::array<VertexType, kNumVertices> state_;
```

Two rules decide whether a comment is worth writing:

1. If the code can be read directly, the comment is redundant. Do not restate what the code, or a function or test name, already says, such as the input values, what a loop does, or the property a test name states.
2. Keep only the small piece of information the code cannot show, such as where the data comes from, why something is done, or a non-obvious constraint. One line is usually enough.

```cpp
// Bad: most of it can be read from the code and the test name.
// The NCHW layout, one column per intersection: (3, 4), (1, 1), (-2, 0)
// and (0, 0). A constant vector keeps its value because the mean is not
// subtracted, and the zero vector stays zero thanks to the epsilon. The
// expected values come from the RMSNorm of train/torch.

// Good: only what the code cannot show, the source of the expected values.
// The expected values are computed by the RMSNorm of train/torch.
```

Most files have no license header; do not add one. Keep the third-party license headers that some files carry (e.g. `src/utils/threadpool.h`, `src/utils/cppattributes.h`) intact.

**Case 17 — Other languages: follow the file you are in.**
- Python (`train/torch/`): `snake_case` functions/variables, `PascalCase` classes, 4-space indent. There is no formatter config (no `pyproject.toml`/`.flake8`), so match the existing file.
- Bash (`bash/`): `#!/bin/bash` shebang, hyphenated script names (e.g. `selfplay-worker.sh`; the sourced `default_param.sh` is the exception), `source ./default_param.sh` for shared defaults.
- For Python, Bash, config files, and Markdown, follow the style already present in the file and keep diffs minimal; do not do broad cross-language reformatting just to make things look cleaner.

**Case 18 — General constraints.** Preserve C++17 compatibility — do not introduce syntax or standard-library dependencies that require a newer standard. Use `.cc` / `.h` for C++ and `.cu` for CUDA kernels; keep subsystems separated by directory and do not collapse unrelated modules into one file. Do not reorder unrelated includes, comments, or formatting. Limit formatting changes to files you actually touch.
