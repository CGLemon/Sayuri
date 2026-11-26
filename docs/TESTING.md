## Testing

Document for the repo-local unitest harness.

### Rules

- Keep unitest sources, helper headers, and related test code under `src/tests/`.
- Use the repo's self-implemented unitest support, rooted at `src/tests/unitest.h`. Do not introduce external C++ test frameworks such as gtest, GoogleTest, Catch2, or doctest unless the task explicitly requires replacing the test approach.
- When adding or updating unitests, extend the existing lightweight unitest harness instead of rewriting it unless the request specifically asks for harness changes.

### Harness

The repo ships its own lightweight harness in `src/tests/unitest.h`. Tests are declared with the `UNITEST(section, name)` macro and use `EXPECT_*` assertions (`EXPECT_TRUE`, `EXPECT_FALSE`, `EXPECT_EQ`, `EXPECT_NE`, `EXPECT_NEAR`, `EXPECT_THROW`, `EXPECT_NO_THROW`). They auto-register and run via `mode=test` (`StartUniTest()` → `unitest::RunAllTests()` in `src/main.cc`). A real example from `src/tests/test_option.cc`:

```cpp
UNITEST(Option, FirstSetAfterDefaultResetsHistory) {
    OptionsMap options;
    options << RegisterOption({"--value"}, "value", 1);
    Option& option = options.at("value");

    EXPECT_EQ(TestOptionCount(option), 1);
    EXPECT_TRUE(TestOptionIsDefault(option));

    TestOptionSet<int>(option, 2);
    EXPECT_EQ(TestOptionCount(option), 1);
    EXPECT_FALSE(TestOptionIsDefault(option));
    EXPECT_EQ(TestOptionGet<int>(option, 0), 2);
}
```

Build the engine, then run the tests with:

```bash
./build/sayuri --mode test
```
