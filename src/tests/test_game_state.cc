#include <cstdint>

#include "game/game_state.h"
#include "game/types.h"
#include "game/zobrist.h"
#include "tests/unitest.h"

namespace {

GameState MakeStateWithKomi(const float komi) {
    GameState state;
    state.Reset(9, 7.5f, kArea);
    state.SetKomi(komi);
    return state;
}

std::uint64_t HashWithKomi(const float komi) {
    return MakeStateWithKomi(komi).GetHash();
}

} // namespace

UNITEST(GameState, KomiBeyondZobristTableSharesLastKey) {
    const auto last = static_cast<float>(Zobrist::kKomi.size() - 1);

    EXPECT_EQ(HashWithKomi(last + 1.5f), HashWithKomi(last + 0.5f));
    EXPECT_EQ(HashWithKomi(last + 100.f), HashWithKomi(last));
    EXPECT_EQ(HashWithKomi(-(last + 1.5f)), HashWithKomi(-(last + 0.5f)));
    EXPECT_NE(HashWithKomi(last + 1.f), HashWithKomi(last + 1.5f));
}

UNITEST(GameState, KomiBeyondZobristTableKeepsItsValue) {
    const auto komi = static_cast<float>(Zobrist::kKomi.size()) + 100.5f;

    EXPECT_EQ(MakeStateWithKomi(komi).GetKomi(), komi);
}
