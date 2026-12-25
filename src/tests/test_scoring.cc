#include <string>
#include <vector>

#include "game/board.h"
#include "game/rule_set.h"
#include "game/types.h"
#include "tests/board_rows.h"
#include "tests/unitest.h"

namespace {

struct JudgedArea {
    std::vector<int> owner;
    std::vector<int> region;
};

struct ScoredArea {
    std::vector<float> map;
    float black_score;
};

JudgedArea Judge(const Board& board) {
    auto judged = JudgedArea{};
    board.ComputeOwnerArea(judged.owner, {});
    board.ComputeRegionArea(judged.region, judged.owner);
    return judged;
}

ScoredArea Score(const Board& board, const RuleSet& rule_set, const JudgedArea& cleanup_end) {
    auto scored = ScoredArea{};
    scored.black_score =
        board.ComputeScoreArea(scored.map, rule_set, cleanup_end.owner, cleanup_end.region);
    return scored;
}

ScoredArea Score(const Board& board, const std::string& rule_set) {
    return Score(board, RuleSet::Get().FromText(rule_set), JudgedArea{});
}

float MapAt(const Board& board, const std::string& rule_set, const std::string& point) {
    return Score(board, rule_set).map[IndexOf(board, point)];
}

// The dead B5 leaves A5 the only liberty A4.
Board MakeDeadStoneAtariBoard() {
    return MakeBoard({"XOX.X", "..XXX", "XXX.X", "..XXX", "....."});
}

// Black has connected the ko at B3.
Board MakeConnectedKoBoard() {
    return MakeBoard({".XO..", ".XO..", "XXXO.", ".XO..", ".XO.."});
}

} // namespace

UNITEST(Scoring, SekiRegionsAreNotIndependent) {
    const auto board = MakeBoard(kSmallSekiRows);
    const auto region_map = Judge(board);

    EXPECT_EQ(region_map.owner[IndexOf(board, "A3")], static_cast<int>(kWhite));
    EXPECT_EQ(region_map.owner[IndexOf(board, "C3")], static_cast<int>(kEmpty));
    EXPECT_EQ(region_map.owner[IndexOf(board, "B2")], static_cast<int>(kBlack));
    for (const auto region : region_map.region) {
        EXPECT_EQ(region, -1);
    }
}

UNITEST(Scoring, SekiTaxRemovesTheSekiEyes) {
    const auto board = MakeBoard(kSmallSekiRows);

    EXPECT_NEAR(Score(board, "chinese").black_score, -3.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=seki").black_score, -1.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=territory").black_score, -3.f, 1e-4f);
    EXPECT_NEAR(Score(board, "japanese").black_score, -1.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "chinese", "A3"), -1.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "japanese", "A3"), 0.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "japanese", "B3"), -1.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "japanese", "C3"), 0.f, 1e-4f);
}

UNITEST(Scoring, BoundaryTaxRemovesTheSekiStones) {
    const auto board = MakeBoard(kSmallSekiRows);

    EXPECT_NEAR(Score(board, "scoring=area,tax=boundary").black_score, -2.f, 1e-4f);
    EXPECT_NEAR(Score(board, "sunjang").black_score, 0.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=group").black_score, -3.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "scoring=area,tax=boundary", "B2"), 0.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "scoring=area,tax=boundary", "A3"), -1.f, 1e-4f);
}

// From the page enclosing-seki of Sensei's Library: four nested strings in seki around
// the eyes J1 and E5.
UNITEST(Scoring, EnclosingSeki) {
    const auto board = MakeBoard({"XXXXXXXXX",
                                  "XOOOOOOOX",
                                  "XOXXXXXOX",
                                  "XOXOOOXOX",
                                  "XOXO.OXOX",
                                  "XOXOO.XOX",
                                  "XOXXXX.OX",
                                  "XOOOOOO.X",
                                  "XXXXXXXX."});

    for (const auto region : Judge(board).region) {
        EXPECT_EQ(region, -1);
    }
    EXPECT_NEAR(Score(board, "chinese").black_score, 16.f, 1e-4f);
    EXPECT_NEAR(Score(board, "stone-scoring").black_score, 16.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=boundary").black_score, 0.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "japanese", "J1"), 0.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "japanese", "E5"), 0.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "scoring=area,tax=boundary", "E5"), -1.f, 1e-4f);
}

UNITEST(Scoring, OwnStringInAtariMakesItsRegionDependent) {
    // The black string has the only liberty B5.
    const auto board = MakeBoard({"X.XO.", "XXXO.", "OOOO.", ".....", "....."});
    const auto region_map = Judge(board);

    EXPECT_EQ(region_map.owner[IndexOf(board, "B5")], static_cast<int>(kBlack));
    EXPECT_EQ(region_map.region[IndexOf(board, "B5")], -1);
    EXPECT_NE(region_map.region[IndexOf(board, "E1")], -1);
    EXPECT_NEAR(Score(board, "chinese").black_score, -13.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=seki").black_score, -14.f, 1e-4f);
}

UNITEST(Scoring, AtariByADeadStoneKeepsTheRegionIndependent) {
    const auto board = MakeDeadStoneAtariBoard();

    EXPECT_NE(Judge(board).region[IndexOf(board, "A5")], -1);
    EXPECT_NEAR(Score(board, "chinese").black_score, 25.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=group").black_score, 23.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=seki").black_score, 25.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=boundary").black_score, 25.f, 1e-4f);
}

UNITEST(Scoring, AtariByADeadStoneAtTheCleanupEndKeepsTheRegionIndependent) {
    // Black plays E2 in the cleanup.
    const auto board = MakeBoard({"XOX.X", "..XXX", "XXX.X", "..XX.", "....."});
    const auto cleanup_end = Judge(MakeDeadStoneAtariBoard());
    const auto territory = RuleSet::Get().FromRuleSet("scoring=territory,tax=group");

    EXPECT_NEAR(Score(board, territory, cleanup_end).black_score, 23.f, 1e-4f);
    EXPECT_NEAR(
        Score(board, RuleSet::Get().FromName("japanese"), cleanup_end).black_score, 25.f, 1e-4f);
}

UNITEST(Scoring, GroupTaxCostsEachIndependentRegionTwoPoints) {
    const auto board = MakeBoard(std::vector<std::string>(7, ".XO.OX."));
    const auto region_map = Judge(board);

    EXPECT_NE(region_map.region[IndexOf(board, "A1")], -1);
    EXPECT_EQ(region_map.region[IndexOf(board, "B7")], region_map.region[IndexOf(board, "A1")]);
    EXPECT_NE(region_map.region[IndexOf(board, "G1")], region_map.region[IndexOf(board, "A1")]);
    EXPECT_NE(region_map.region[IndexOf(board, "D1")], region_map.region[IndexOf(board, "A1")]);
    EXPECT_NE(region_map.region[IndexOf(board, "D1")], region_map.region[IndexOf(board, "G1")]);

    EXPECT_NEAR(Score(board, "chinese").black_score, 7.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=group").black_score, 5.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=territory,tax=group").black_score, 5.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=group+boundary").black_score, 5.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "scoring=area,tax=group", "A1"), 5.f / 7.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "scoring=area,tax=group", "D1"), -5.f / 7.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, "scoring=area,tax=group", "B1"), 1.f, 1e-4f);
}

UNITEST(Scoring, GroupTaxTakesBothPointsOfARegionWithTwo) {
    // Black lives with the eyes A5 and C5.
    const auto board = MakeBoard({".X.XO", "XXXXO", "OOOOO", ".....", "....."});
    const auto rule_set = std::string{"scoring=area,tax=group"};

    EXPECT_NEAR(Score(board, "chinese").black_score, -9.f, 1e-4f);
    EXPECT_NEAR(Score(board, rule_set).black_score, -9.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, rule_set, "A5"), 0.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, rule_set, "C5"), 0.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, rule_set, "B5"), 1.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, rule_set, "A1"), -0.8f, 1e-4f);
}

UNITEST(Scoring, GroupTaxScoreHasNoRoundingError) {
    // The tax leaves 0.6 on each empty point of black and 0.8 on white's, both inexact in float.
    const auto board = MakeBoard(std::vector<std::string>(5, ".XO.."));

    EXPECT_EQ(Score(board, "scoring=area,tax=group").black_score, -5.f);
    EXPECT_EQ(Score(board, "stone-scoring").black_score, -5.f);
}

UNITEST(Scoring, BoundaryTaxKeepsTheStoneThatConnectsTheKo) {
    const auto board = MakeConnectedKoBoard();
    const auto rule_set = std::string{"scoring=area,tax=boundary"};

    EXPECT_NEAR(Score(board, "chinese").black_score, -3.f, 1e-4f);
    EXPECT_NEAR(Score(board, rule_set).black_score, -4.f, 1e-4f);
    EXPECT_NEAR(Score(board, "sunjang").black_score, -4.f, 1e-4f);
    EXPECT_NEAR(Score(board, "stone-scoring").black_score, -3.f, 1e-4f);
    EXPECT_NEAR(Score(board, "scoring=area,tax=group+boundary").black_score, -4.f, 1e-4f);
    for (const auto* point : {"B5", "B4", "B3", "B2", "B1", "C3", "C5", "D3"}) {
        EXPECT_NEAR(MapAt(board, rule_set, point), 0.f, 1e-4f);
    }
    for (const auto* point : {"A5", "A3", "A1"}) {
        EXPECT_NEAR(MapAt(board, rule_set, point), 1.f, 1e-4f);
    }
    EXPECT_NEAR(MapAt(board, rule_set, "D5"), -1.f, 1e-4f);
}

UNITEST(Scoring, BoundaryTaxPutsBackOnlyTheForcedStones) {
    // C7 forces D7 back. E7 is not forced then, because D6 gives the string more liberties.
    const auto board =
        MakeBoard({".OXXXXX", "OOOX.X.", ".OXXXXX", "OOOOOXX", ".OOOXX.", "OOXOXXX", ".OXXXX."});
    const auto rule_set = std::string{"scoring=area,tax=boundary"};

    EXPECT_NEAR(MapAt(board, rule_set, "E7"), 1.f, 1e-4f);
    EXPECT_NEAR(Score(board, rule_set).black_score, 6.f, 1e-4f);
}

UNITEST(Scoring, TerritoryJudgesRegionsOnTheCleanupEnd) {
    const auto board = MakeBoard(kDameBeforeCleanupRows);
    const auto cleanup_end = Judge(MakeBoard(kCleanupEndRows));
    const auto japanese = RuleSet::Get().FromName("japanese");

    const auto result = Score(board, japanese, cleanup_end);

    EXPECT_NEAR(Score(board, "chinese").black_score, 0.f, 1e-4f);
    EXPECT_NEAR(Score(board, "japanese").black_score, 2.f, 1e-4f);
    EXPECT_NEAR(result.black_score, 0.f, 1e-4f);
    EXPECT_NEAR(result.map[IndexOf(board, "A1")], 1.f, 1e-4f);
    EXPECT_NEAR(result.map[IndexOf(board, "C3")], 0.f, 1e-4f);
    EXPECT_NEAR(Score(board, japanese.WithScoring(kArea), cleanup_end).black_score, 2.f, 1e-4f);
}

UNITEST(Scoring, TerritoryRemovesTheStonesTheCleanupEndGivesAway) {
    // Black captures the dead A5 in the cleanup.
    const auto board = MakeBoard({"OXO..", ".XO..", ".XO..", ".XO..", ".XO.."});
    const auto end = MakeBoard({".XO..", "XXO..", ".XO..", ".XO..", ".XO.."});
    const auto cleanup_end = Judge(end);
    const auto territory = RuleSet::Get().FromRuleSet("scoring=territory");

    const auto result = Score(board, territory, cleanup_end);

    EXPECT_NEAR(Score(board, "scoring=territory").black_score, -11.f, 1e-4f);
    EXPECT_NEAR(result.black_score, -5.f, 1e-4f);
    EXPECT_NEAR(result.map[IndexOf(board, "A5")], 1.f, 1e-4f);
}

UNITEST(Scoring, DeadStonesCountAsCapturedButNotOnTheMap) {
    // White A5 is dead in the eye of the pass-alive black string.
    const auto board = MakeBoard({"O.X.X", "..XXX", "XXX..", ".....", "....."});
    const auto rule_set = std::string{"scoring=area,capture=2"};

    EXPECT_NEAR(Score(board, "chinese").black_score, 25.f, 1e-4f);
    EXPECT_NEAR(Score(board, rule_set).black_score, 27.f, 1e-4f);
    EXPECT_NEAR(MapAt(board, rule_set, "A5"), 1.f, 1e-4f);
}
