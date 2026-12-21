#include "game/scoring.h"

#include <algorithm>
#include <utility>

namespace {

constexpr int kNoRegion = -1;

template <typename Fn> void ForEachNeighbor(const Board& board, const int idx, Fn fn) {
    const auto board_size = board.GetBoardSize();
    const auto vtx = board.IndexToVertex(idx);
    const auto x = board.GetX(vtx);
    const auto y = board.GetY(vtx);
    if (x > 0) {
        fn(board.GetIndex(x - 1, y));
    }
    if (x < board_size - 1) {
        fn(board.GetIndex(x + 1, y));
    }
    if (y > 0) {
        fn(board.GetIndex(x, y - 1));
    }
    if (y < board_size - 1) {
        fn(board.GetIndex(x, y + 1));
    }
}

int GetStateAt(const Board& board, const int idx) {
    return board.GetState(board.IndexToVertex(idx));
}

bool IsPlayer(const int color) {
    return color == kBlack || color == kWhite;
}

std::vector<int> ComputeRegions(const Board& board, const std::vector<int>& owner) {
    const auto num_intersections = board.GetNumIntersections();
    auto region = std::vector<int>(num_intersections, kNoRegion);
    auto visited = std::vector<bool>(num_intersections, false);
    auto next_region = 0;

    for (int start = 0; start < num_intersections; ++start) {
        const auto color = owner[start];
        if (visited[start] || !IsPlayer(color)) {
            continue;
        }
        auto members = std::vector<int>{start};
        auto independent = true;
        visited[start] = true;

        for (std::size_t i = 0; i < members.size(); ++i) {
            const auto idx = members[i];
            const auto vtx = board.IndexToVertex(idx);
            if (board.GetState(vtx) == color && board.GetLiberties(vtx) == 1) {
                independent = false;
            }
            ForEachNeighbor(board, idx, [&](const int neighbor) {
                if (owner[neighbor] == kEmpty) {
                    independent = false;
                } else if (owner[neighbor] == color && !visited[neighbor]) {
                    visited[neighbor] = true;
                    members.emplace_back(neighbor);
                }
            });
        }
        if (independent) {
            for (const auto idx : members) {
                region[idx] = next_region;
            }
            ++next_region;
        }
    }
    return region;
}

// The own stones that stay on the board under the boundary tax, for the independent
// regions only: the boundary stones, plus the stones put back because removing them
// would leave a string of the others with one liberty.
std::vector<bool> FindBoundaryStones(const Board& board, const RegionMap& region_map) {
    const auto num_intersections = board.GetNumIntersections();
    const auto& owner = region_map.owner;
    auto kept = std::vector<bool>(num_intersections, false);

    for (int idx = 0; idx < num_intersections; ++idx) {
        if (region_map.region[idx] == kNoRegion || GetStateAt(board, idx) != owner[idx]) {
            continue;
        }
        ForEachNeighbor(board, idx, [&](const int neighbor) {
            if (owner[neighbor] != owner[idx]) {
                kept[idx] = true;
            }
        });
    }

    auto put_back = true;
    while (put_back) {
        put_back = false;
        auto visited = std::vector<bool>(num_intersections, false);

        for (int start = 0; start < num_intersections; ++start) {
            if (!kept[start] || visited[start]) {
                continue;
            }
            const auto color = owner[start];
            auto string = std::vector<int>{start};
            auto liberties = std::vector<int>{};
            visited[start] = true;

            for (std::size_t i = 0; i < string.size(); ++i) {
                ForEachNeighbor(board, string[i], [&](const int neighbor) {
                    if (kept[neighbor]) {
                        if (owner[neighbor] == color && !visited[neighbor]) {
                            visited[neighbor] = true;
                            string.emplace_back(neighbor);
                        }
                        return;
                    }
                    // Inside the region every point but the kept stones is empty now.
                    const auto empty =
                        owner[neighbor] == color || GetStateAt(board, neighbor) == kEmpty;
                    if (empty && std::find(std::begin(liberties), std::end(liberties), neighbor) ==
                                     std::end(liberties)) {
                        liberties.emplace_back(neighbor);
                    }
                });
            }
            if (liberties.size() == 1 && GetStateAt(board, liberties[0]) == color) {
                kept[liberties[0]] = true;
                put_back = true;
            }
        }
    }
    return kept;
}

} // namespace

RegionMap ComputeRegionMap(const Board& board) {
    auto owner = std::vector<int>(board.GetNumIntersections(), kInvalid);
    board.ComputeScoreArea(owner, kArea, std::vector<int>{});
    auto region = ComputeRegions(board, owner);
    return {std::move(owner), std::move(region)};
}

ScoreResult
ComputeScore(const Board& board, const RuleSet& rule_set, const RegionMap* cleanup_end) {
    const auto num_intersections = board.GetNumIntersections();
    const auto use_cleanup = rule_set.GetScoring() == kTerritory && cleanup_end != nullptr;

    auto scoring_board = board;
    if (use_cleanup) {
        auto dead_list = std::vector<int>{};
        for (int idx = 0; idx < num_intersections; ++idx) {
            const auto state = GetStateAt(board, idx);
            const auto end_owner = cleanup_end->owner[idx];
            if (IsPlayer(state) && IsPlayer(end_owner) && state != end_owner) {
                dead_list.emplace_back(board.IndexToVertex(idx));
            }
        }
        scoring_board.RemoveMarkedStrings(dead_list);
    }

    const auto region_map = ComputeRegionMap(scoring_board);
    const auto& owner = region_map.owner;
    const auto& judged = use_cleanup ? *cleanup_end : region_map;
    const auto kept = rule_set.HasBoundaryTax() ? FindBoundaryStones(scoring_board, region_map)
                                                : std::vector<bool>(num_intersections, false);

    auto result = ScoreResult{std::vector<float>(num_intersections, 0.f), 0.f};
    auto territory_region = std::vector<int>(num_intersections, kNoRegion);

    for (int idx = 0; idx < num_intersections; ++idx) {
        const auto color = owner[idx];
        if (!IsPlayer(color)) {
            continue;
        }
        const auto own_stone = GetStateAt(scoring_board, idx) == color;
        // The cleanup end may give the point to the other side, e.g. by a living invasion.
        const auto independent = judged.region[idx] != kNoRegion && judged.owner[idx] == color;
        auto value = 1.f;

        if (!independent) {
            if (own_stone ? rule_set.HasBoundaryTax() : rule_set.HasSekiTax()) {
                value = 0.f;
            }
        } else if (own_stone && (!rule_set.HasBoundaryTax() || kept[idx])) {
            if (rule_set.HasBoundaryTax()) {
                value = 0.f;
            }
        } else {
            territory_region[idx] = judged.region[idx];
        }
        result.map[idx] = color == kBlack ? value : -value;
    }

    if (rule_set.HasGroupTax()) {
        const auto num_regions =
            1 + *std::max_element(std::begin(judged.region), std::end(judged.region));
        auto territory_size = std::vector<int>(num_regions, 0);
        for (const auto region : territory_region) {
            if (region != kNoRegion) {
                ++territory_size[region];
            }
        }
        // KataGo's fillScoring spreads the tax of 2 over the territory.
        for (int idx = 0; idx < num_intersections; ++idx) {
            const auto region = territory_region[idx];
            if (region == kNoRegion) {
                continue;
            }
            const auto n = territory_size[region];
            const auto value = n > 2 ? static_cast<float>(n - 2) / n : 0.f;
            result.map[idx] = owner[idx] == kBlack ? value : -value;
        }
    }

    for (const auto value : result.map) {
        result.black_score += value;
    }

    // The stones that the cleanup end or the map gives away count as captured.
    auto captured_balance = 0;
    for (int idx = 0; idx < num_intersections; ++idx) {
        const auto state = GetStateAt(board, idx);
        if (IsPlayer(state) && (GetStateAt(scoring_board, idx) != state || owner[idx] != state)) {
            captured_balance += state == kWhite ? 1 : -1;
        }
    }
    result.black_score += rule_set.GetCapture() * captured_balance;
    return result;
}
