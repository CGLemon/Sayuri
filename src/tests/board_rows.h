#pragma once

#include <string>
#include <vector>

#include "game/board.h"
#include "game/game_state.h"
#include "game/rule_set.h"
#include "game/types.h"

// From the page seki-with-eyes-question-7 of Sensei's Library. A3 and A1 are white eyes
// in seki, C3 and C1 are dame.
inline const auto kSmallSekiRows = std::vector<std::string>{".O.", "OXX", ".O."};

// C3 is dame on the board at the passes, and black fills it in the cleanup.
inline const auto kDameBeforeCleanupRows =
    std::vector<std::string>{".XO..", ".XO..", ".X.O.", ".XXO.", ".XXO."};
inline const auto kCleanupEndRows =
    std::vector<std::string>{".XO..", ".XO..", ".XXO.", ".XXO.", ".XXO."};

// Calls fn(x, y, color) for each stone of 'rows', the rows from the top of the board:
// 'X' black, 'O' white, '.' empty.
template <typename Fn> void ForEachStone(const std::vector<std::string>& rows, Fn fn) {
    const auto size = static_cast<int>(rows.size());
    for (int row = 0; row < size; ++row) {
        for (int x = 0; x < size; ++x) {
            if (rows[row][x] == 'X') {
                fn(x, size - 1 - row, kBlack);
            } else if (rows[row][x] == 'O') {
                fn(x, size - 1 - row, kWhite);
            }
        }
    }
}

inline Board MakeBoard(const std::vector<std::string>& rows) {
    auto board = Board{};
    board.Reset(static_cast<int>(rows.size()));
    ForEachStone(rows, [&](const int x, const int y, const int color) {
        board.PlayMoveAssumeLegal(board.GetVertex(x, y), color);
    });
    return board;
}

inline GameState MakeState(const std::vector<std::string>& rows, const std::string& rule_set) {
    GameState state;
    state.Reset(static_cast<int>(rows.size()), 0.f, RuleSet::Get().FromText(rule_set));
    ForEachStone(rows, [&](const int x, const int y, const int color) {
        state.PlayMove(state.GetVertex(x, y), color);
    });
    return state;
}

// A GTP point such as "C3".
inline int IndexOf(const Board& board, const std::string& point) {
    const auto x = point[0] - 'A' - (point[0] > 'I' ? 1 : 0);
    const auto y = std::stoi(point.substr(1)) - 1;
    return board.GetIndex(x, y);
}
