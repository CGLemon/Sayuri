# When to Mock

Mock at **system boundaries** only:

- GPU backends and vendor runtimes (prefer the built-in CPU backend)
- Weights files (prefer the dummy network the engine runs when no weights file is given)
- Time/randomness
- File system (sometimes; prefer a temporary directory)
- A process on the other side of a pipe, such as a GTP controller

Don't mock:

- Your own classes/modules
- Internal collaborators
- Anything you control

The `UNITEST` harness has no mocking library: a mock is a small hand-written class that satisfies the same interface.

## Designing for Mockability

At system boundaries, design interfaces that are easy to mock:

**1. Use dependency injection**

Pass external dependencies in rather than creating them internally:

```cpp
// Easy to mock
float Evaluate(const GameState& state, Evaluator& evaluator) {
    return evaluator.GetValue(state);
}

// Hard to mock
float Evaluate(const GameState& state) {
    auto evaluator = GpuEvaluator(kWeightsFile);
    return evaluator.GetValue(state);
}
```

**2. Prefer one function per operation over a generic sender**

Create specific functions for each external operation instead of one generic function with conditional logic:

```cpp
// GOOD: Each function is independently mockable
class GtpClient {
public:
    int GenMove(const int color);
    bool Play(const int color, const int vertex);
    void ClearBoard();
};

// BAD: Mocking requires parsing the command inside the mock
class GtpClient {
public:
    std::string Send(const std::string& command);
};
```

The one-function-per-operation approach means:
- Each mock returns one specific shape
- No conditional logic in test setup
- Easier to see which operations a test exercises
- Type safety per operation
