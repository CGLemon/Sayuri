---
name: add-coding-rule
description: Turn code that Claude wrote and the user did not want into a coding rule for this repo. Puts the rule where it is cheapest to enforce (a clang-format option, a clang-tidy check, a pre-commit hook, an area-specific guide, or docs/agents/CODING_STANDARDS.md), then checks that the rule catches the code. Run it as /add-coding-rule followed by what was wrong or a file:line.
disable-model-invocation: true
argument-hint: "[what was wrong, or file:line]"
---

# Add a Coding Rule

The user found code they did not want: $ARGUMENTS

Turn that into a rule that stops it from happening again, put the rule where it is cheapest and most reliable to enforce, and show that the rule catches the code. You are changing the rules, not the code: leave the offending code as it is unless the user asks you to fix it, and do not commit.

## Why placement matters

Every agent that edits `src/`, `train/`, or `bash/` reads all of `docs/agents/CODING_STANDARDS.md`, so each line added there costs context in every such task and competes for attention with the other rules. A tool check costs nothing to read and never forgets. So a rule belongs in prose only when no tool can check it, and adding a rule should usually mean sharpening or merging an existing one rather than appending a new one.

## Step 1: Pin down the unwanted code

Find the concrete code from the arguments: a file:line, a description, or, if the arguments are empty, the most recent change in this session or `git diff`. Write it down as a pair:

- **Bad**: the actual code, trimmed to the few lines that show the problem.
- **Good**: the same code written the way the user wants.

State the rule in one sentence. If you cannot tell what the user wants instead, or the rule could be read more than one way (a fix for one function versus a general policy), ask before editing anything. A wrong rule is worse than no rule, because every later agent follows it.

## Step 2: Check what already covers it

Read `docs/agents/CODING_STANDARDS.md`, `.clang-format`, `.pre-commit-config.yaml`, `.clang-tidy` if it exists, and the guide for the code's area if one applies (`docs/agents/TESTING.md` for `src/tests/`, `docs/agents/NETWORK_VALIDATION.md` for network structures and backends, `CLAUDE.md` for repo-wide workflow).

- **Covered but not followed**: the rule exists, so the problem is how it is written or enforced. Do not add a second rule. Sharpen the existing one: add the reason if it lacks one, replace its example with this Bad/Good pair if that makes the boundary clearer, or move it to a tool if Step 3 finds one that can check it. If a tool already enforces it, the agent skipped the tool; say so instead of adding prose.
- **Contradicts an existing rule or the surrounding code**: stop and ask the user which one wins.
- **Not covered**: go on to Step 3.

## Step 3: Choose where the rule goes

Take the first place that can express the rule:

1. **`.clang-format` option**: whitespace, line breaks, braces, include order.
2. **`.clang-tidy` check**, only if `.clang-tidy` exists: naming, `modernize-*`, `readability-*`, and similar checks.
3. **pre-commit hook** in `.pre-commit-config.yaml`: a text pattern that must or must not appear, as a `repo: local` hook with `language: pygrep` (`args: [--negate]` fails when the pattern is missing).
4. **An area-specific guide**: a rule for one area goes to that area's guide (the `.cu` formatting section of CODING_STANDARDS.md, TESTING.md, NETWORK_VALIDATION.md), so agents working elsewhere never read it.
5. **`docs/agents/CODING_STANDARDS.md`**: everything that needs judgment, such as design choices or when to write a comment.

If a tool route would flag a large part of the existing code, it is still the right route, but tell the user the count before going on, since they may prefer a narrower rule.

## Step 4: Write the rule

**Tool config**: make the smallest config change. Do not fix existing violations in the code; count them. If you add a hook, check whether the pre-commit command in `CLAUDE.md` still runs everything an agent should run, and update it if not.

**Prose**: follow the format of the file you edit. CODING_STANDARDS.md has two kinds of rules: a rule for all code goes under General Rules as a paragraph with a bold title, and a rule for one specific construct goes under Cases with a bold `Case N — rule.` heading. Give a sentence of reason when the reason is not obvious, and a short Bad/Good example taken from the real code when the boundary needs one. Prefer merging into a related rule over adding a new one. A new Case takes the next number after the last one; do not renumber existing Cases, because the user refers to them by number. Keep it to a few lines, in English like the rest of the file.

## Step 5: Show that the rule catches the code

Check the rule against the Bad/Good pair without touching repo files. Keep scratch files in a temporary directory outside the repo.

- **clang-format**: use clang-format 18, the hook's version (`pip install clang-format==18.1.8` in a temporary venv); the system `clang-format` may be another version that formats differently. Feed each snippet through stdin with `--assume-filename=src/<name>.cc` so it picks up the repo's `.clang-format`: Bad must change and Good must not. To count existing violations, run `clang-format --dry-run -Werror` over the files the hook matches (`git ls-files` under `src/` with `.cc`/`.cpp`/`.h`/`.hpp`). Never run the clang-format hook with `--all-files`: it rewrites files in place.
- **clang-tidy**: run it on a scratch copy of each snippet with `--config-file=<repo>/.clang-tidy`: Bad must warn and Good must not.
- **pygrep hook**: run each snippet through pre-commit's own pygrep, with the hook's `entry` and `args` read from `.pre-commit-config.yaml` rather than retyped, so the test also covers the YAML quoting. Do not test the pattern with `re.search` on a whole snippet: pygrep matches line by line, so `^` anchors at every line, and a pattern such as `^[^/]*\bNULL\b` misses a match that follows a `//` line when run on the whole file. Run this from the repo root with the Python that pre-commit runs under, which also has PyYAML; Bad must FAIL and Good must pass:

```bash
PY=$(head -1 "$(command -v pre-commit)" | sed 's/^#!//')
$PY - <hook-id> <snippet files> <<'EOF'
import subprocess, sys, yaml
hook_id, *files = sys.argv[1:]
cfg = yaml.safe_load(open('.pre-commit-config.yaml'))
hook = next(h for r in cfg['repos'] for h in r['hooks'] if h['id'] == hook_id)
for f in files:
    cmd = [sys.executable, '-m', 'pre_commit.languages.pygrep', *hook.get('args', []), hook['entry'], f]
    rc = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode
    print(f, '->', 'FAIL' if rc else 'pass')
EOF
```

Then run `pre-commit run <hook-id> --all-files` to count existing hits. A pygrep hook only reads files, so that run is safe.

- **Prose rule**: start a fresh subagent that has none of this conversation. Give it only the rule text and the Bad and Good snippets, unlabeled and in random order, and ask which ones break the rule and why. If it gets either one wrong, the next agent will misread the rule too: reword it and test again. After two failed rewrites, stop and show the user the rule and the subagent's reasoning.

## Step 6: Report

Tell the user:

- The rule in one sentence, where it went, and why there rather than an earlier place in Step 3.
- The files changed.
- The validation results: what the tool reported for Bad and Good, or the subagent's answers.
- For a tool rule, how many existing places violate it (left unfixed).
- The line count of CODING_STANDARDS.md before and after, and any existing rule this change makes redundant.

Then offer to fix the original code.
