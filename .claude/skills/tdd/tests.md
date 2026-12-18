# Good and Bad Tests

## Good Tests

**Integration-style**: Test through real interfaces, not mocks of internal parts.

```cpp
// GOOD: Tests observable behavior
UNITEST(GameState, OccupiedPointIsIllegal) {
    auto state = GameState();
    state.Reset(9, 7.5f, kArea);
    const auto vtx = state.GetVertex(2, 2);
    state.PlayMove(vtx, kBlack);

    EXPECT_FALSE(state.IsLegalMove(vtx, kWhite));
}
```

Characteristics:

- Tests behavior users/callers care about
- Uses public API only
- Survives internal refactors
- Describes WHAT, not HOW
- One logical assertion per test

## Bad Tests

**Implementation-detail tests**: Coupled to internal structure.

```cpp
// BAD: Tests implementation details
UNITEST(Search, CallsNetworkOncePerVisit) {
    auto network = CountingNetwork();
    auto search = Search(state, network);
    search.Run(10);
    EXPECT_EQ(network.calls, 10);
}
```

Red flags:

- Mocking internal collaborators
- Testing private methods
- Asserting on call counts/order
- Test breaks when refactoring without behavior change
- Test name describes HOW not WHAT
- Verifying through external means instead of interface

```cpp
// BAD: Bypasses interface to verify
UNITEST(Sgf, ToStringWritesMoves) {
    const auto sgf = Sgf::Get().ToString(state);
    EXPECT_NE(sgf.find(";B[cc]"), std::string::npos);
}

// GOOD: Verifies through interface
UNITEST(Sgf, SavedGameLoadsBack) {
    const auto sgf = Sgf::Get().ToString(state);
    auto loaded = Sgf::Get().FromString(sgf, 9999);
    EXPECT_EQ(loaded.GetMoveNumber(), state.GetMoveNumber());
}
```

**Tautological tests**: Expected value restates the implementation, so the test passes by construction.

```cpp
// BAD: Expected value is recomputed the way the code computes it
UNITEST(GameState, EmptyBoardScore) {
    auto state = GameState();
    state.Reset(9, 7.5f, kArea);
    EXPECT_EQ(state.GetFinalScore(kBlack), 0.f - state.GetKomi());
}

// GOOD: Expected value is an independent, known literal
UNITEST(GameState, EmptyBoardScore) {
    auto state = GameState();
    state.Reset(9, 7.5f, kArea);
    EXPECT_EQ(state.GetFinalScore(kBlack), -7.5f);
}
```
