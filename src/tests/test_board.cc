#include "game/game_state.h"
#include "game/rule_set.h"
#include "game/types.h"
#include "tests/unitest.h"

// J8 is the only liberty of the white J9 and one of the two liberties of the white J7,
// and both strings are caught in a ladder.
UNITEST(Board, LadderMapKeepsBothTypesOfSharedPoint) {
    GameState state;
    state.Reset(9, 7.5f, RuleSet{});
    for (const auto move : {"b H9", "w J9", "w J7", "b H7"}) {
        EXPECT_TRUE(state.PlayTextMove(move));
    }

    const auto ladders = state.board_.GetLadderMap();
    const auto shared = ladders[state.board_.VertexToIndex(state.TextToVertex("J8"))];
    const auto other = ladders[state.board_.VertexToIndex(state.TextToVertex("J6"))];

    EXPECT_EQ(shared, LadderBit(kLadderTake) | LadderBit(kLadderAtari));
    EXPECT_EQ(other, LadderBit(kLadderAtari));
}
