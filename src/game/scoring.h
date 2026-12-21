#pragma once

#include <vector>

#include "game/board.h"
#include "game/rule_set.h"

// KataGo's independent-life analysis of one board.
struct RegionMap {
    std::vector<int> owner;  // per index: the owner in Board::ComputeScoreArea() under kArea
    std::vector<int> region; // per index: the id of its independent region, or -1
};

RegionMap ComputeRegionMap(const Board& board);

struct ScoreResult {
    std::vector<float> map; // per index, black's view
    // Black minus white on the board, plus the capture reward of the dead stones; no komi
    // and no penalty.
    float black_score;
};

// 'cleanup_end' is the region map of the end board after the cleanup of territory
// scoring, or nullptr when the game had no cleanup. Area scoring ignores it.
ScoreResult ComputeScore(const Board& board, const RuleSet& rule_set, const RegionMap* cleanup_end);
