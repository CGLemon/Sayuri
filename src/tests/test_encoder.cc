#include <string>
#include <utility>
#include <vector>

#include "game/game_state.h"
#include "game/rule_set.h"
#include "game/symmetry.h"
#include "game/types.h"
#include "neural/encoder.h"
#include "tests/board_rows.h"
#include "tests/unitest.h"

namespace {

using Moves = std::vector<std::pair<std::string, int>>;

GameState MakeState(const int board_size, const std::string& rule_set, const Moves& moves) {
    GameState state;
    state.Reset(board_size, 7.5f, RuleSet::Get().FromText(rule_set));
    for (const auto& [move, color] : moves) {
        state.PlayMove(state.TextToVertex(move), color);
    }
    return state;
}

GameState MakeState(const std::vector<std::string>& rows, const std::string& rule_set) {
    GameState state;
    state.Reset(static_cast<int>(rows.size()), 7.5f, RuleSet::Get().FromText(rule_set));
    ForEachStone(rows, [&](const int x, const int y, const int color) {
        state.PlayMove(state.GetVertex(x, y), color);
    });
    return state;
}

// The plane counts from 0, one less than the plane numbers in encoder.h.
float PlaneAt(const GameState& state,
              const int encoder_version,
              const int plane,
              const std::string& point) {
    const auto planes =
        Encoder::Get().GetPlanes(state, Symmetry::kIdentitySymmetry, encoder_version);
    return planes[plane * state.GetNumIntersections() + IndexOf(state.board_, point)];
}

// The black wall on row 2 and C1 has two eyes, A1-B1 and D1-E1.
Moves MakeTwoEyesMoves() {
    auto moves = Moves{};
    for (const auto point : {"A2", "B2", "C2", "D2", "E2"}) {
        moves.emplace_back(point, kBlack);
        moves.emplace_back("pass", kWhite);
    }
    moves.emplace_back("C1", kBlack);
    return moves;
}

} // namespace

UNITEST(Encoder, HistoryPlanesHoldTheStonesOfTheSideToMoveFirst) {
    const auto state = MakeState(9, "chinese", {{"E5", kBlack}, {"C3", kWhite}});

    EXPECT_EQ(PlaneAt(state, 3, 0, "E5"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 1, "C3"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 2, "C3"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 3, "E5"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 4, "C3"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 5, "E5"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 6, "E5"), 0.f);
}

UNITEST(Encoder, SafeAreaPlanesPutTheSideToMoveFirst) {
    auto state = MakeState(5, "chinese", MakeTwoEyesMoves());

    EXPECT_EQ(PlaneAt(state, 3, 26, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 25, "A1"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 26, "C3"), 0.f);

    state.PlayMove(kPass, kWhite);

    EXPECT_EQ(PlaneAt(state, 3, 25, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 26, "A1"), 0.f);
}

UNITEST(Encoder, SendTwoReturnOneMarksTheSuperkoPoint) {
    // Black C5 sends two stones, white E5 takes them, and black D5 would take one
    // back into the position before C5.
    const auto state = MakeState(5,
                                 "chinese",
                                 {{"D5", kBlack},
                                  {"E4", kBlack},
                                  {"B5", kWhite},
                                  {"C4", kWhite},
                                  {"D4", kWhite},
                                  {"C5", kBlack},
                                  {"E5", kWhite}});

    EXPECT_EQ(PlaneAt(state, 3, 24, "D5"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 24, "C5"), 0.f);
    EXPECT_EQ(PlaneAt(state, 2, 24, "D5"), 0.f);
}

UNITEST(Encoder, SimpleKoStaysOnTheKoPlane) {
    // Black C2 takes B2, so white may not take back at B2 at once.
    const auto state = MakeState(5,
                                 "chinese",
                                 {{"B3", kBlack},
                                  {"A2", kBlack},
                                  {"B1", kBlack},
                                  {"C3", kWhite},
                                  {"B2", kWhite},
                                  {"D2", kWhite},
                                  {"C1", kWhite},
                                  {"C2", kBlack}});

    EXPECT_EQ(PlaneAt(state, 3, 24, "B2"), 1.f);
    EXPECT_EQ(PlaneAt(state, 2, 24, "B2"), 1.f);
}

UNITEST(Encoder, EncoderThreeHasEightLibertyPlanes) {
    const auto state = MakeState(19,
                                 "chinese",
                                 {{"T1", kBlack},
                                  {"S1", kWhite},
                                  {"A1", kBlack},
                                  {"F16", kWhite},
                                  {"K16", kBlack},
                                  {"D16", kBlack},
                                  {"E16", kBlack},
                                  {"Q16", kBlack},
                                  {"R16", kBlack},
                                  {"K10", kBlack},
                                  {"L10", kBlack},
                                  {"L11", kBlack},
                                  {"D4", kBlack},
                                  {"E4", kBlack},
                                  {"F4", kBlack},
                                  {"K4", kBlack},
                                  {"L4", kBlack},
                                  {"M4", kBlack},
                                  {"N4", kBlack}});

    EXPECT_EQ(PlaneAt(state, 3, 29, "T1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 30, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 30, "S1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 31, "F16"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 32, "K16"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 33, "D16"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 34, "Q16"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 35, "K10"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 36, "E4"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 36, "K4"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 34, "K4"), 0.f);

    // Encoder 2 marks the strings with 1 to 4 liberties only.
    EXPECT_EQ(PlaneAt(state, 2, 32, "K16"), 1.f);
    for (int plane = 29; plane <= 32; ++plane) {
        EXPECT_EQ(PlaneAt(state, 2, plane, "Q16"), 0.f);
    }
}

UNITEST(Encoder, EncoderThreeMovesTheLadderPlanesAfterTheLibertyPlanes) {
    // A1 dies in a ladder along the edge, and A2 takes it.
    const auto dead = MakeState(9, "chinese", {{"A1", kBlack}, {"B1", kWhite}});

    EXPECT_EQ(PlaneAt(dead, 3, 37, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(dead, 3, 40, "A2"), 1.f);
    EXPECT_EQ(PlaneAt(dead, 2, 33, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(dead, 2, 36, "A2"), 1.f);

    // A2 has two liberties, and A3 puts it in atari.
    const auto chased = MakeState(9, "chinese", {{"A2", kBlack}, {"B2", kWhite}, {"pass", kBlack}});

    EXPECT_EQ(PlaneAt(chased, 3, 38, "A2"), 1.f);
    EXPECT_EQ(PlaneAt(chased, 3, 39, "A3"), 1.f);
    EXPECT_EQ(PlaneAt(chased, 3, 37, "A2"), 0.f);
}

UNITEST(Encoder, LibertyRatioIsCappedAtTwentyFour) {
    auto moves = Moves{{"D4", kBlack}};
    for (const auto column : std::string{"ABCDEFGHJKLMNOPQRST"}) {
        moves.emplace_back(std::string{column} + "10", kBlack);
    }
    const auto state = MakeState(19, "chinese", moves);

    EXPECT_NEAR(PlaneAt(state, 3, 43, "D4"), 1.f / 6.f, 1e-6f);
    EXPECT_EQ(PlaneAt(state, 3, 43, "K10"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 43, "E5"), 0.f);
}

UNITEST(Encoder, LadderHistoryMarksTheLadderStonesOfOneAndTwoMovesAgo) {
    // A1 can be chased along the edge after black A1, and is in atari after white B1.
    auto state = MakeState(9, "chinese", {{"A1", kBlack}, {"B1", kWhite}});

    EXPECT_EQ(PlaneAt(state, 3, 41, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 41, "A2"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 42, "A1"), 0.f);

    state.PlayMove(kPass, kBlack);
    state.PlayMove(state.TextToVertex("A2"), kWhite);

    EXPECT_EQ(PlaneAt(state, 3, 37, "A1"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 41, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 42, "A1"), 1.f);
}

UNITEST(Encoder, LadderHistoryUsesTheNearestBoardWhenTheHistoryIsShort) {
    auto state = MakeState(9, "chinese", {});
    state.AppendMove(state.TextToVertex("B1"), kWhite);
    state.AppendMove(state.TextToVertex("A1"), kBlack);

    EXPECT_EQ(PlaneAt(state, 3, 41, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 42, "A1"), 1.f);

    state.PlayMove(state.TextToVertex("A2"), kWhite);

    EXPECT_EQ(PlaneAt(state, 3, 41, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 42, "A1"), 1.f);
}

UNITEST(Encoder, RulePlanesFollowTheRuleSet) {
    auto state = MakeState(9, "scoring=area,tax=seki+group+boundary,button=true,capture=1.5", {});

    EXPECT_EQ(PlaneAt(state, 3, 44, "A1"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 45, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 46, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 47, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 48, "A1"), 1.f);
    EXPECT_NEAR(PlaneAt(state, 3, 49, "A1"), 0.075f, 1e-6f);

    state.PlayMove(kPass, kBlack);
    EXPECT_EQ(PlaneAt(state, 3, 48, "A1"), 0.f);

    const auto japanese = MakeState(9, "japanese", {});
    EXPECT_EQ(PlaneAt(japanese, 3, 44, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(japanese, 3, 45, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(japanese, 3, 46, "A1"), 0.f);
    EXPECT_EQ(PlaneAt(japanese, 3, 47, "A1"), 0.f);
    EXPECT_EQ(PlaneAt(japanese, 3, 48, "A1"), 0.f);
    EXPECT_EQ(PlaneAt(japanese, 3, 49, "A1"), 0.f);
}

UNITEST(Encoder, WavePlaneIsZeroUnlessTheCaptureIsEven) {
    // On 9x9 the nearest drawable komi below 7.5 is 7.
    const auto even = MakeState(9, "scoring=area,capture=2", {});
    const auto odd = MakeState(9, "scoring=area,capture=1", {});

    EXPECT_NEAR(PlaneAt(even, 3, 49, "A1"), 0.1f, 1e-6f);
    EXPECT_NEAR(PlaneAt(even, 3, 50, "A1"), 0.5f, 1e-6f);
    EXPECT_EQ(PlaneAt(odd, 3, 50, "A1"), 0.f);
}

UNITEST(Encoder, KomiPlanesTakeThePenaltyFromTheSideToMove) {
    auto state = MakeState(9, "scoring=area,button=true", {});

    EXPECT_NEAR(PlaneAt(state, 3, 51, "E5"), 0.375f, 1e-6f);
    EXPECT_NEAR(PlaneAt(state, 3, 52, "E5"), -0.375f, 1e-6f);
    EXPECT_NEAR(PlaneAt(state, 3, 53, "E5"), 81.f / 361.f, 1e-6f);
    EXPECT_EQ(PlaneAt(state, 3, 54, "E5"), 1.f);

    // Black takes the button for 0.5 points, and white is to move.
    state.PlayMove(kPass, kBlack);
    EXPECT_NEAR(PlaneAt(state, 3, 51, "E5"), -0.35f, 1e-6f);
    EXPECT_NEAR(PlaneAt(state, 3, 52, "E5"), 0.35f, 1e-6f);
}

UNITEST(Encoder, TerritoryFillsTheSafeAreaButNotTheScoringPlanes) {
    const auto state = MakeState(5, "japanese", MakeTwoEyesMoves());

    EXPECT_EQ(PlaneAt(state, 3, 26, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 26, "C2"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 25, "A1"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 26, "C3"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 28, "A1"), 0.f);
}

UNITEST(Encoder, ScoringPlanesLeaveOutTheSekiEyesUnderTheSekiTax) {
    // Black is to move, and A3 is a white eye in seki.
    const auto chinese = MakeState(kSmallSekiRows, "chinese");
    const auto seki_tax = MakeState(kSmallSekiRows, "scoring=area,tax=seki");

    EXPECT_EQ(PlaneAt(chinese, 3, 28, "A3"), 1.f);
    EXPECT_EQ(PlaneAt(seki_tax, 3, 28, "A3"), 0.f);
    EXPECT_EQ(PlaneAt(seki_tax, 3, 28, "B3"), 1.f);
    EXPECT_EQ(PlaneAt(seki_tax, 3, 27, "B2"), 1.f);

    EXPECT_EQ(PlaneAt(seki_tax, 2, 28, "A3"), 1.f);
}

UNITEST(Encoder, ScoringPlanesLeaveOutTheTerritoryTheGroupTaxTakesWhole) {
    // Black is to move and lives with the eyes A5 and C5.
    const auto state =
        MakeState({".X.XO", "XXXXO", "OOOOO", ".....", "....."}, "scoring=area,tax=group");

    EXPECT_EQ(PlaneAt(state, 3, 27, "A5"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 27, "C5"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 27, "B5"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 28, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 25, "A5"), 1.f);
}

UNITEST(Encoder, ScoringPlanesLeaveOutTheBoundaryStonesUnderTheBoundaryTax) {
    // Black is to move. A3 is removed, and B3 stays to connect C3.
    const auto state =
        MakeState({".XO..", ".XO..", "XXXO.", ".XO..", ".XO.."}, "scoring=area,tax=boundary");

    for (const auto point : {"B5", "B3", "C3"}) {
        EXPECT_EQ(PlaneAt(state, 3, 27, point), 0.f);
    }
    EXPECT_EQ(PlaneAt(state, 3, 27, "A3"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 27, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(state, 3, 28, "D3"), 0.f);
    EXPECT_EQ(PlaneAt(state, 3, 28, "E3"), 1.f);
}

UNITEST(Encoder, EncoderTwoLeavesTheAreaPlanesEmptyUnderTerritory) {
    const auto area = MakeState(5, "chinese", MakeTwoEyesMoves());
    const auto territory = MakeState(5, "japanese", MakeTwoEyesMoves());

    EXPECT_EQ(PlaneAt(area, 2, 26, "A1"), 1.f);
    EXPECT_EQ(PlaneAt(area, 2, 28, "A1"), 1.f);
    for (int plane = 25; plane <= 28; ++plane) {
        EXPECT_EQ(PlaneAt(territory, 2, plane, "A1"), 0.f);
    }
}

UNITEST(Encoder, EncoderVersionGivesTheNumberOfPlanes) {
    const auto state = MakeState(9, "chinese", {});

    EXPECT_EQ(Encoder::Get().GetPlanes(state, Symmetry::kIdentitySymmetry, 3).size(), 55u * 81u);
    EXPECT_EQ(Encoder::Get().GetPlanes(state, Symmetry::kIdentitySymmetry, 2).size(), 43u * 81u);
    EXPECT_EQ(Encoder::Get().GetPlanes(state, Symmetry::kIdentitySymmetry, 1).size(), 38u * 81u);
}
