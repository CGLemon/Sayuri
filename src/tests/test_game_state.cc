#include <cstdint>
#include <string>
#include <vector>

#include "game/game_state.h"
#include "game/rule_set.h"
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
    state.Reset(static_cast<int>(rows.size()), 0.f, RuleSet::Get().FromText(rule_set));
    ForEachStone(rows, [&](const int x, const int y, const int color) {
        state.PlayMove(state.GetVertex(x, y), color);
    });
    return state;
}

GameState MakeEmptyState(const std::string& rule_set) {
    GameState state;
    state.Reset(9, 0.f, RuleSet::Get().FromText(rule_set));
    return state;
}

GameState MakeStateAfterCapture(const std::string& rule_set) {
    auto state = MakeEmptyState(rule_set);
    for (const auto& [move, color] :
         std::vector<std::pair<std::string, int>>{{"A1", kWhite}, {"B1", kBlack}, {"A2", kBlack}}) {
        state.PlayMove(state.TextToVertex(move), color);
    }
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

UNITEST(GameState, FinalScoreHasTheTaxesOfTheRuleSet) {
    EXPECT_NEAR(MakeState(kSmallSekiRows, "chinese").GetFinalScore(kBlack), -3.f, 1e-4f);
    EXPECT_NEAR(MakeState(kSmallSekiRows, "chinese").GetFinalScore(kWhite), 3.f, 1e-4f);
    EXPECT_NEAR(
        MakeState(kSmallSekiRows, "scoring=area,tax=seki").GetFinalScore(kBlack), -1.f, 1e-4f);
    // White has played one stone more than black.
    EXPECT_NEAR(MakeState(kSmallSekiRows, "scoring=territory").GetFinalScore(kBlack), -2.f, 1e-4f);
    EXPECT_NEAR(MakeState(kSmallSekiRows, "japanese").GetFinalScore(kBlack), 0.f, 1e-4f);
}

UNITEST(GameState, ScoringMapHasTheTaxesButOwnershipDoesNot) {
    const auto state = MakeState(kSmallSekiRows, "japanese");
    const auto a3 = IndexOf(state.board_, "A3");
    const auto scoring_map = state.GetScoreArea();
    const auto ownership = state.GetOwnership();
    const auto chinese_map = MakeState(kSmallSekiRows, "chinese").GetScoreArea();

    EXPECT_NEAR(scoring_map[a3], 0.f, 1e-4f);
    EXPECT_EQ(ownership[a3], static_cast<int>(kWhite));
    EXPECT_NEAR(chinese_map[a3], -1.f, 1e-4f);
}

UNITEST(GameState, FinalScoreJudgesRegionsOnTheCleanupEnd) {
    auto state = MakeState(kDameBeforeCleanupRows, "japanese");

    // Black has played 2 stones more than white.
    EXPECT_NEAR(state.GetFinalScore(kBlack), 0.f, 1e-4f);
    state.SetCleanupEnd(MakeBoard(kCleanupEndRows));
    const auto scoring_map = state.GetScoreArea();

    EXPECT_NEAR(state.GetFinalScore(kBlack), -2.f, 1e-4f);
    EXPECT_NEAR(scoring_map[IndexOf(state.board_, "A1")], 1.f, 1e-4f);
}

UNITEST(GameState, PlayingOrUndoingAMoveDropsTheCleanupEnd) {
    for (const auto undo : {false, true}) {
        auto without_cleanup = MakeState(kDameBeforeCleanupRows, "japanese");
        without_cleanup.PlayMove(kPass);
        auto state = without_cleanup;
        state.SetCleanupEnd(MakeBoard(kCleanupEndRows));
        EXPECT_NE(state.GetFinalScore(kBlack), without_cleanup.GetFinalScore(kBlack));

        for (auto* changed : {&state, &without_cleanup}) {
            EXPECT_TRUE(undo ? changed->UndoMove() : changed->PlayMove(kPass));
        }

        EXPECT_EQ(state.GetFinalScore(kBlack), without_cleanup.GetFinalScore(kBlack));
        EXPECT_TRUE(state.GetScoreArea() == without_cleanup.GetScoreArea());
        EXPECT_TRUE(state.GetOwnership() == without_cleanup.GetOwnership());
    }
}

UNITEST(GameState, HashDependsOnTheRuleSet) {
    auto chinese = MakeState(kSmallSekiRows, "chinese");
    auto japanese = MakeState(kSmallSekiRows, "japanese");

    EXPECT_NE(chinese.GetHash(), japanese.GetHash());
    japanese.SetRuleSet(RuleSet{});
    EXPECT_EQ(chinese.GetHash(), japanese.GetHash());
}

UNITEST(GameState, WaveIsZeroUnderBoundaryTax) {
    auto state = MakeStateWithKomi(7.5f);

    EXPECT_NE(state.GetWave(), 0.f);
    state.SetRuleSet(RuleSet::Get().FromName("stone-scoring"));
    EXPECT_NE(state.GetWave(), 0.f);
    state.SetRuleSet(RuleSet::Get().FromName("sunjang"));
    EXPECT_EQ(state.GetWave(), 0.f);
}

UNITEST(GameState, ButtonPassIsNotAnEndingPass) {
    auto state = MakeEmptyState("scoring=area,button=true");

    EXPECT_TRUE(state.IsButtonAvailable());
    state.PlayMove(kPass, kBlack);
    EXPECT_FALSE(state.IsButtonAvailable());
    EXPECT_EQ(state.GetLastMove(), kPass);
    EXPECT_EQ(state.GetPasses(), 0);
    state.PlayMove(kPass, kWhite);
    EXPECT_EQ(state.GetPasses(), 1);
    EXPECT_FALSE(state.IsGameOver());
    state.PlayMove(kPass, kBlack);
    EXPECT_TRUE(state.IsGameOver());
}

UNITEST(GameState, PressingTheButtonGivesHalfAPoint) {
    auto black_presses = MakeEmptyState("scoring=area,button=true");
    auto white_presses = MakeEmptyState("scoring=area,button=true");
    auto no_button = MakeEmptyState("scoring=area");

    black_presses.PlayMove(kPass, kBlack);
    white_presses.PlayMove(kPass, kWhite);
    no_button.PlayMove(kPass, kBlack);

    EXPECT_NEAR(black_presses.GetKomiWithPenalty(), -0.5f, 1e-4f);
    EXPECT_NEAR(white_presses.GetKomiWithPenalty(), 0.5f, 1e-4f);
    EXPECT_NEAR(no_button.GetKomiWithPenalty(), 0.f, 1e-4f);
    EXPECT_NEAR(black_presses.GetFinalScore(kBlack), 0.5f, 1e-4f);
}

UNITEST(GameState, UndoRestoresTheButton) {
    auto state = MakeEmptyState("scoring=area,button=true");
    const auto hash = state.GetHash();

    state.PlayMove(kPass, kBlack);
    EXPECT_NE(state.GetHash(), hash);
    state.UndoMove();
    EXPECT_TRUE(state.IsButtonAvailable());
    EXPECT_EQ(state.GetHash(), hash);
    EXPECT_NEAR(state.GetKomiWithPenalty(), 0.f, 1e-4f);
}

UNITEST(GameState, HashDependsOnTheButtonState) {
    auto available = MakeEmptyState("scoring=area,button=true");
    auto black_pressed = MakeEmptyState("scoring=area,button=true");
    auto white_pressed = MakeEmptyState("scoring=area,button=true");

    available.SetToMove(kWhite);
    black_pressed.PlayMove(kPass, kBlack);
    white_pressed.PlayMove(kPass, kWhite);
    white_pressed.SetToMove(kWhite);

    EXPECT_NE(available.GetHash(), black_pressed.GetHash());
    EXPECT_NE(available.GetHash(), white_pressed.GetHash());
    EXPECT_NE(black_pressed.GetHash(), white_pressed.GetHash());
    // The symmetry hash of the identity is computed from scratch.
    EXPECT_EQ(black_pressed.GetHash(), black_pressed.ComputeSymmetryHash(0));
    EXPECT_EQ(white_pressed.GetHash(), white_pressed.ComputeSymmetryHash(0));
}

UNITEST(GameState, UndoKeepsTheButtonOfANewRuleSet) {
    auto state = MakeEmptyState("chinese");

    state.PlayMove(state.TextToVertex("E5"), kBlack);
    state.SetRuleSet(RuleSet::Get().FromRuleSet("scoring=area,button=true"));
    EXPECT_TRUE(state.GetPastBoard(0)->GetButton() == ButtonState::kAvailable);
    state.UndoMove();
    EXPECT_TRUE(state.IsButtonAvailable());
}

UNITEST(GameState, RuleSetWithoutButtonRemovesIt) {
    auto state = MakeEmptyState("scoring=area,button=true");

    state.SetRuleSet(RuleSet{});
    EXPECT_FALSE(state.IsButtonAvailable());
    state.PlayMove(kPass, kBlack);
    EXPECT_EQ(state.GetPasses(), 1);
}

UNITEST(GameState, CapturedStonesGoIntoThePenalty) {
    EXPECT_NEAR(MakeStateAfterCapture("scoring=area,capture=2").GetKomiWithPenalty(), -2.f, 1e-4f);
    EXPECT_NEAR(
        MakeStateAfterCapture("scoring=area,capture=0.5").GetKomiWithPenalty(), -0.5f, 1e-4f);
    EXPECT_NEAR(MakeStateAfterCapture("chinese").GetKomiWithPenalty(), 0.f, 1e-4f);
    EXPECT_NEAR(MakeStateAfterCapture("scoring=area,capture=2").GetFinalScore(kBlack), 83.f, 1e-4f);
}

UNITEST(GameState, DeadStonesAtTheEndCountAsCaptured) {
    // Black captures the dead A5 in the cleanup.
    const auto rows = std::vector<std::string>{"OXO..", ".XO..", ".XO..", ".XO..", ".XO.."};
    const auto cleanup_end = MakeBoard({".XO..", "XXO..", ".XO..", ".XO..", ".XO.."});
    auto territory = MakeState(rows, "scoring=territory");
    auto capture = MakeState(rows, "scoring=territory,capture=2");

    territory.SetCleanupEnd(cleanup_end);
    capture.SetCleanupEnd(cleanup_end);

    EXPECT_NEAR(capture.GetFinalScore(kBlack) - territory.GetFinalScore(kBlack), 2.f, 1e-4f);
}

UNITEST(GameState, CaptureAllDeadMoveTakesTheDeadStoneInALivingArea) {
    // With a second liberty of A5 no move captures, and the pick is random.
    auto state = MakeState({"O.X.X", "X.XXX", "XXX..", ".....", "....."}, "chinese");
    auto without_dead = MakeState({"..X.X", "X.XXX", "XXX..", ".....", "....."}, "chinese");
    const auto all_mine = std::vector<float>(25, 1.f);
    const auto unsettled = std::vector<float>(25, 0.f);

    state.SetToMove(kBlack);
    without_dead.SetToMove(kBlack);

    EXPECT_EQ(state.GetCaptureAllDeadMove(all_mine, 0.75f), state.TextToVertex("B5"));
    EXPECT_EQ(state.GetCaptureAllDeadMove(unsettled, 0.75f), kNullVertex);
    EXPECT_EQ(without_dead.GetCaptureAllDeadMove(all_mine, 0.75f), kNullVertex);
}

UNITEST(GameState, PenaltyOffsetCancelsButtonAndCapture) {
    const auto capture = MakeStateAfterCapture("scoring=territory,capture=2");
    const auto territory = MakeStateAfterCapture("scoring=territory");
    auto button = MakeStateAfterCapture("scoring=area,button=true,capture=2");
    auto area = MakeStateAfterCapture("chinese");

    button.PlayMove(kPass, kWhite);
    area.PlayMove(kPass, kWhite);

    EXPECT_NEAR(capture.GetPenaltyOffset(kArea, kTerritory),
                territory.GetPenaltyOffset(kArea, kTerritory),
                1e-4f);
    EXPECT_NEAR(button.GetPenaltyOffset(kTerritory, kArea),
                area.GetPenaltyOffset(kTerritory, kArea),
                1e-4f);
}

UNITEST(GameState, WaveIsZeroUnlessCaptureIsAnEvenInteger) {
    auto state = MakeStateWithKomi(7.5f);

    state.SetRuleSet(RuleSet::Get().FromRuleSet("scoring=area,capture=2"));
    EXPECT_NE(state.GetWave(), 0.f);
    for (const auto* capture : {"0.5", "1", "1.5"}) {
        state.SetRuleSet(
            RuleSet::Get().FromRuleSet(std::string{"scoring=area,capture="} + capture));
        EXPECT_EQ(state.GetWave(), 0.f);
    }
}
