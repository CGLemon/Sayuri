#include "game/game_state.h"
#include "game/types.h"
#include "tests/unitest.h"

namespace {

std::uint64_t HashWithKomi(const float komi) {
    GameState state;
    state.Reset(9, 7.5f, kArea);
    state.SetKomi(komi);
    return state.GetHash();
}

} // namespace

// The Zobrist komi table has kNumVertices entries, one per integer part.
UNITEST(GameState, KomiBeyondZobristTableSharesLastKey) {
    const auto last = static_cast<float>(kNumVertices - 1);

    EXPECT_EQ(HashWithKomi(last + 1.5f), HashWithKomi(last + 0.5f));
    EXPECT_EQ(HashWithKomi(last + 100.f), HashWithKomi(last));
    EXPECT_EQ(HashWithKomi(-(last + 1.5f)), HashWithKomi(-(last + 0.5f)));
    EXPECT_NE(HashWithKomi(last + 1.f), HashWithKomi(last + 1.5f));
}

UNITEST(GameState, KomiBeyondZobristTableKeepsItsValue) {
    const auto komi = static_cast<float>(kNumVertices) + 100.5f;
    GameState state;
    state.Reset(9, 7.5f, kArea);
    state.SetKomi(komi);

    EXPECT_EQ(state.GetKomi(), komi);
}
