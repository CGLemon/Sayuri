#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "game/board.h"

static constexpr int kNoRegion = -1;

Board Board::CopyWithoutDeadStones(const std::vector<int>& owner) const {
    auto dead_list = std::vector<int>{};
    for (int idx = 0; idx < num_intersections_; ++idx) {
        const auto vtx = IndexToVertex(idx);
        if ((owner[idx] == kBlack && GetState(vtx) == kWhite) ||
            (owner[idx] == kWhite && GetState(vtx) == kBlack)) {
            dead_list.emplace_back(vtx);
        }
    }
    auto board = *this;
    board.RemoveMarkedStrings(dead_list);
    return board;
}

void Board::ComputeRegionArea(std::vector<int>& result, const std::vector<int>& owner) const {
    result.assign(num_intersections_, kNoRegion);

    // A dead stone left on the board must not put an own string in atari.
    const auto living_board = CopyWithoutDeadStones(owner);

    auto owner_features = std::vector<int>(num_vertices_, kInvalid);
    for (int idx = 0; idx < num_intersections_; ++idx) {
        owner_features[IndexToVertex(idx)] = owner[idx];
    }

    auto next_region = 0;
    for (const int color : {kBlack, kWhite}) {
        auto regions_index = std::vector<int>(num_vertices_, -1);
        auto regions_next = std::vector<int>(num_vertices_, kNullVertex);

        for (const auto head : ClassifyGroups(color, owner_features, regions_index, regions_next)) {
            auto members = std::vector<int>{};
            auto independent = true;
            auto vtx = head;
            do {
                members.emplace_back(vtx);
                if (living_board.GetState(vtx) == color && living_board.GetLiberties(vtx) == 1) {
                    independent = false;
                }
                for (int k = 0; k < 4; ++k) {
                    if (owner_features[vtx + directions_[k]] == kEmpty) {
                        independent = false;
                    }
                }
                vtx = regions_next[vtx];
            } while (vtx != head);

            if (independent) {
                for (const auto member : members) {
                    result[VertexToIndex(member)] = next_region;
                }
                ++next_region;
            }
        }
    }
}

std::vector<bool> Board::FindBoundaryStones(const std::vector<int>& owner,
                                            const std::vector<int>& region) const {
    auto kept = std::vector<bool>(num_intersections_, false);

    for (int idx = 0; idx < num_intersections_; ++idx) {
        const auto vtx = IndexToVertex(idx);
        if (region[idx] == kNoRegion || GetState(vtx) != owner[idx]) {
            continue;
        }
        for (int k = 0; k < 4; ++k) {
            const auto neighbor = vtx + directions_[k];
            if (GetState(neighbor) != kInvalid && owner[VertexToIndex(neighbor)] != owner[idx]) {
                kept[idx] = true;
            }
        }
    }

    auto put_back = true;
    while (put_back) {
        put_back = false;
        auto visited = std::vector<bool>(num_intersections_, false);

        for (int start = 0; start < num_intersections_; ++start) {
            if (!kept[start] || visited[start]) {
                continue;
            }
            const auto color = owner[start];
            auto string = std::vector<int>{IndexToVertex(start)};
            auto liberties = std::vector<int>{};
            visited[start] = true;

            for (std::size_t i = 0; i < string.size(); ++i) {
                for (int k = 0; k < 4; ++k) {
                    const auto neighbor = string[i] + directions_[k];
                    if (GetState(neighbor) == kInvalid) {
                        continue;
                    }
                    const auto idx = VertexToIndex(neighbor);
                    if (kept[idx]) {
                        if (owner[idx] == color && !visited[idx]) {
                            visited[idx] = true;
                            string.emplace_back(neighbor);
                        }
                        continue;
                    }
                    // Inside the region every point but the kept stones is empty now.
                    const auto empty = owner[idx] == color || GetState(neighbor) == kEmpty;
                    if (empty && std::find(std::begin(liberties), std::end(liberties), neighbor) ==
                                     std::end(liberties)) {
                        liberties.emplace_back(neighbor);
                    }
                }
            }
            if (liberties.size() == 1 && GetState(liberties[0]) == color) {
                kept[VertexToIndex(liberties[0])] = true;
                put_back = true;
            }
        }
    }
    return kept;
}

float Board::ComputeScoreArea(std::vector<float>& result,
                              const RuleSet& rule_set,
                              const std::vector<int>& cleanup_owner,
                              const std::vector<int>& cleanup_region) const {
    const auto use_cleanup = rule_set.GetScoring() == kTerritory && !cleanup_owner.empty();
    const auto scoring_board = use_cleanup ? CopyWithoutDeadStones(cleanup_owner) : *this;

    auto owner = std::vector<int>{};
    scoring_board.ComputeOwnerArea(owner, {});

    result.assign(num_intersections_, 0.f);
    for (int idx = 0; idx < num_intersections_; ++idx) {
        if (owner[idx] != kEmpty) {
            result[idx] = owner[idx] == kBlack ? 1.f : -1.f;
        }
    }

    // The region of each point that the group tax may take, or kNoRegion.
    auto territory_region = std::vector<int>(num_intersections_, kNoRegion);

    if (rule_set.HasSekiTax() || rule_set.HasGroupTax() || rule_set.HasBoundaryTax()) {
        auto region = cleanup_region;
        if (!use_cleanup) {
            scoring_board.ComputeRegionArea(region, owner);
        }
        const auto& judged_owner = use_cleanup ? cleanup_owner : owner;
        const auto boundary = rule_set.HasBoundaryTax()
                                ? scoring_board.FindBoundaryStones(owner, region)
                                : std::vector<bool>(num_intersections_, false);

        for (int idx = 0; idx < num_intersections_; ++idx) {
            if (owner[idx] == kEmpty) {
                continue;
            }
            const auto own_stone = scoring_board.GetState(IndexToVertex(idx)) == owner[idx];
            // The cleanup end may give the point to the other side, e.g. by a living invasion.
            const auto independent = region[idx] != kNoRegion && judged_owner[idx] == owner[idx];

            if (!independent) {
                if (own_stone ? rule_set.HasBoundaryTax() : rule_set.HasSekiTax()) {
                    result[idx] = 0.f;
                }
            } else if (boundary[idx]) {
                result[idx] = 0.f;
            } else if (!own_stone || rule_set.HasBoundaryTax()) {
                territory_region[idx] = region[idx];
            }
        }
    }

    // Before the group tax, because the fractions it leaves on the points are inexact.
    auto black_score = std::accumulate(std::begin(result), std::end(result), 0.f);

    if (rule_set.HasGroupTax()) {
        // Positive for black's territory and negative for white's.
        auto territory_size = std::vector<int>(num_intersections_, 0);
        for (int idx = 0; idx < num_intersections_; ++idx) {
            if (territory_region[idx] != kNoRegion) {
                territory_size[territory_region[idx]] += owner[idx] == kBlack ? 1 : -1;
            }
        }
        for (const auto size : territory_size) {
            black_score -= std::clamp(size, -2, 2);
        }
        // KataGo's fillScoring spreads the tax of 2 over the territory.
        for (int idx = 0; idx < num_intersections_; ++idx) {
            const auto region = territory_region[idx];
            if (region == kNoRegion) {
                continue;
            }
            const auto n = std::abs(territory_size[region]);
            const auto value = n > 2 ? static_cast<float>(n - 2) / n : 0.f;
            result[idx] = owner[idx] == kBlack ? value : -value;
        }
    }

    // The stones that the cleanup end or the owner area gives away count as captured.
    auto captured_balance = 0;
    for (int idx = 0; idx < num_intersections_; ++idx) {
        const auto vtx = IndexToVertex(idx);
        const auto state = GetState(vtx);
        if (state != kEmpty && (scoring_board.GetState(vtx) != state || owner[idx] != state)) {
            captured_balance += state == kWhite ? 1 : -1;
        }
    }
    return black_score + rule_set.GetCapture() * captured_balance;
}
