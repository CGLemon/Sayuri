#include <cstdint>
#include <string>
#include <vector>

#include "game/game_state.h"
#include "game/rule_set.h"
#include "game/scoring.h"
#include "game/types.h"
#include "game/zobrist.h"
#include "tests/board_rows.h"
#include "tests/unitest.h"

namespace {

GameState MakeStateWithKomi(const float komi) {
    GameState state;
    state.Reset(9, 7.5f, RuleSet{});
    state.SetKomi(komi);
    return state;
}

GameState MakeState(const std::vector<std::string>& rows, const std::string& rule_set) {
    GameState state;
    state.Reset(static_cast<int>(rows.size()), 0.f, RuleSet::FromText(rule_set));
    ForEachStone(rows, [&](const int x, const int y, const int color) {
        state.PlayMove(state.GetVertex(x, y), color);
    });
    return state;
}

// From the page seki-with-eyes-question-7 of Sensei's Library: black plays 2 stones and
// white 3, A3 and A1 are white eyes in seki.
const auto kSmallSeki = std::vector<std::string>{".O.", "OXX", ".O."};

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

UNITEST(GameState, FinalScoreHasTheTaxesOfTheRuleSet) {
    EXPECT_NEAR(MakeState(kSmallSeki, "chinese").GetFinalScore(kBlack), -3.f, 1e-4f);
    EXPECT_NEAR(MakeState(kSmallSeki, "chinese").GetFinalScore(kWhite), 3.f, 1e-4f);
    EXPECT_NEAR(MakeState(kSmallSeki, "scoring=area,tax=seki").GetFinalScore(kBlack), -1.f, 1e-4f);
    // White has played one stone more than black.
    EXPECT_NEAR(MakeState(kSmallSeki, "scoring=territory").GetFinalScore(kBlack), -2.f, 1e-4f);
    EXPECT_NEAR(MakeState(kSmallSeki, "japanese").GetFinalScore(kBlack), 0.f, 1e-4f);
}

UNITEST(GameState, ScoringMapHasTheTaxesButOwnershipDoesNot) {
    const auto state = MakeState(kSmallSeki, "japanese");
    const auto a3 = IndexOf(state.board_, "A3");
    const auto scoring_map = state.GetScoringMap();
    const auto ownership = state.GetOwnership();
    const auto chinese_map = MakeState(kSmallSeki, "chinese").GetScoringMap();

    EXPECT_NEAR(scoring_map[a3], 0.f, 1e-4f);
    EXPECT_EQ(ownership[a3], static_cast<int>(kWhite));
    EXPECT_NEAR(chinese_map[a3], -1.f, 1e-4f);
}

UNITEST(GameState, FinalScoreJudgesRegionsOnTheTerritoryHelper) {
    // C3 is dame, and black fills it in the cleanup.
    auto state = MakeState({".XO..", ".XO..", ".X.O.", ".XXO.", ".XXO."}, "japanese");
    const auto end = MakeBoard({".XO..", ".XO..", ".XXO.", ".XXO.", ".XXO."});

    // Black has played 2 stones more than white.
    EXPECT_NEAR(state.GetFinalScore(kBlack), 0.f, 1e-4f);
    state.SetTerritoryHelper(ComputeRegionMap(end));
    const auto scoring_map = state.GetScoringMap();

    EXPECT_NEAR(state.GetFinalScore(kBlack), -2.f, 1e-4f);
    EXPECT_NEAR(scoring_map[IndexOf(state.board_, "A1")], 1.f, 1e-4f);
}

UNITEST(GameState, HashDependsOnTheRuleSet) {
    auto chinese = MakeState(kSmallSeki, "chinese");
    auto japanese = MakeState(kSmallSeki, "japanese");

    EXPECT_NE(chinese.GetHash(), japanese.GetHash());
    japanese.SetRuleSet(RuleSet{});
    EXPECT_EQ(chinese.GetHash(), japanese.GetHash());
}

UNITEST(GameState, WaveIsZeroUnderBoundaryTax) {
    auto state = MakeStateWithKomi(7.5f);

    EXPECT_NE(state.GetWave(), 0.f);
    state.SetRuleSet(RuleSet::FromName("stone-scoring"));
    EXPECT_NE(state.GetWave(), 0.f);
    state.SetRuleSet(RuleSet::FromName("sunjang"));
    EXPECT_EQ(state.GetWave(), 0.f);
}
