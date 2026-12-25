#include "neural/encoder.h"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>

#include "utils/format.h"

Encoder& Encoder::Get() {
    static Encoder encoder;
    return encoder;
}

InputData
Encoder::GetInputs(const GameState& state, const int symmetry, const int encoder_version) const {
    auto data = InputData{};

    data.board_size = state.GetBoardSize();
    data.side_to_move = state.GetToMove();
    data.komi = state.GetKomi();

    auto planes = GetPlanes(state, symmetry, encoder_version);
    auto plane_size = planes.size();
    auto it = std::begin(planes);

    std::copy(it, it + plane_size, std::begin(data.planes));

    return data;
}

std::vector<float>
Encoder::GetPlanes(const GameState& state, const int symmetry, const int encoder_version) const {

    auto num_intersections = state.GetNumIntersections();
    auto plane_size = num_intersections * GetInputChannels(encoder_version);
    auto planes = std::vector<float>(plane_size, 0.f);
    auto it = std::begin(planes);

    EncoderHistoryMove(state, it, encoder_version);
    it += GetHistoryMoves(encoder_version) * 3 * num_intersections;

    EncoderFeatures(state, it, encoder_version);
    it += GetNumFeatures(encoder_version) * num_intersections;

    assert(it == std::end(planes));

    SymmetryPlanes(state, planes, symmetry, encoder_version);

    return planes;
}

std::string Encoder::GetPlanesString(const GameState& state,
                                     const int symmetry,
                                     const int encoder_version) const {
    auto out = std::ostringstream{};
    const auto boardsize = state.GetBoardSize();
    const auto num_intersections = state.GetNumIntersections();
    const auto input_channels = GetInputChannels(encoder_version);

    auto planes = GetPlanes(state, symmetry, encoder_version);
    out << "encoder version: " << encoder_version << std::endl;
    for (int p = 0; p < input_channels; ++p) {
        out << "plane: " << (p + 1) << std::endl;
        for (int y = 0; y < boardsize; ++y) {
            for (int x = 0; x < boardsize; ++x) {
                auto idx = state.GetIndex(x, y);
                auto offset = p * num_intersections;

                if (std::abs(planes[offset + idx]) < std::abs(1e-4))
                    out << Format("%6c", 'x');
                else
                    out << Format("%6.2f", planes[offset + idx]);
            }
            out << std::endl;
        }
    }
    return out.str();
}

std::string Encoder::GetRawPlanesString(const GameState& state,
                                        const int symmetry,
                                        const int encoder_version) const {
    auto out = std::ostringstream{};
    const auto num_intersections = state.GetNumIntersections();
    const auto input_channels = GetInputChannels(encoder_version);
    const auto planes = GetPlanes(state, symmetry, encoder_version);

    out << "encoder version: " << encoder_version << std::endl
        << "input channels: " << input_channels << std::endl
        << "board size: " << state.GetBoardSize() << std::endl;
    for (int p = 0; p < input_channels; ++p) {
        for (int idx = 0; idx < num_intersections; ++idx) {
            out << (idx == 0 ? "" : " ") << Format("%.9g", planes[p * num_intersections + idx]);
        }
        out << std::endl;
    }
    return out.str();
}

void Encoder::SymmetryPlanes(const GameState& state,
                             std::vector<float>& planes,
                             const int symmetry,
                             const int encoder_version) const {
    const auto boardsize = state.GetBoardSize();
    const auto num_intersections = state.GetNumIntersections();
    const auto input_channels = GetInputChannels(encoder_version);

    auto buffer = std::vector<float>(num_intersections);
    auto planes_it = std::begin(planes);

    for (int p = 0; p < input_channels; ++p) {
        for (int index = 0; index < num_intersections; ++index) {
            auto symm_index = Symmetry::Get().TransformIndex(boardsize, symmetry, index);
            buffer[index] = planes_it[symm_index];
        }

        std::copy(std::begin(buffer), std::end(buffer), planes_it);
        planes_it += num_intersections;
    }
}

void Encoder::FillColorStones(const Board* board,
                              std::vector<float>::iterator black_it,
                              std::vector<float>::iterator white_it) const {
    auto num_intersections = board->GetNumIntersections();

    for (int index = 0; index < num_intersections; ++index) {
        auto vtx = board->IndexToVertex(index);
        auto state = board->GetState(vtx);

        if (state == kBlack) {
            black_it[index] = static_cast<float>(true);
        } else if (state == kWhite) {
            white_it[index] = static_cast<float>(true);
        }
    }
}

void Encoder::FillMove(const Board* board, std::vector<float>::iterator move_it) const {
    const auto num_intersections = board->GetNumIntersections();
    const auto last_move = board->GetLastMove();

    if (last_move == kNullVertex || last_move == kPass || last_move == kResign) {
        return;
    } else {
        for (int index = 0; index < num_intersections; ++index) {
            auto vtx = board->IndexToVertex(index);

            if (vtx == last_move) {
                move_it[index] = static_cast<float>(true);
            }
        }
    }
}

void Encoder::EncoderHistoryMove(const GameState& state,
                                 std::vector<float>::iterator it,
                                 const int encoder_version) const {
    auto move_num = state.GetMoveNumber();
    auto past = std::min(move_num + 1, GetHistoryMoves(encoder_version));

    auto num_intersections = state.GetNumIntersections();

    auto black_to_move = state.GetToMove() == kBlack;

    auto black_it = it + (black_to_move ? 0 : num_intersections);
    auto white_it = it + (black_to_move ? num_intersections : 0);
    auto move_it = it + 2 * num_intersections;

    for (auto p = 0; p < past; ++p) {
        auto board = state.GetPastBoard(p);
        FillColorStones(board.get(), black_it, white_it);
        FillMove(board.get(), move_it);

        if (p != past - 1) {
            black_it += 3 * num_intersections;
            white_it += 3 * num_intersections;
            move_it += 3 * num_intersections;
        }
    }
}

void Encoder::FillKoMove(const Board* board, std::vector<float>::iterator ko_it) const {
    auto ko_move = board->GetKoMove();

    if (ko_move == kNullVertex) {
        return;
    }

    auto x = board->GetX(ko_move);
    auto y = board->GetY(ko_move);
    auto index = board->GetIndex(x, y);
    ko_it[index] = static_cast<float>(true);
}

void Encoder::FillSuperkoMoves(const GameState& state, std::vector<float>::iterator ko_it) const {
    for (const auto vtx : state.GetSuperkoMoves()) {
        ko_it[state.VertexToIndex(vtx)] = static_cast<float>(true);
    }
}

void Encoder::FillArea(const Board* board,
                       const int to_move,
                       const RuleSet& rule_set,
                       std::vector<float>::iterator area_it,
                       const int encoder_version) const {
    const auto num_intersections = board->GetNumIntersections();

    if (encoder_version == 1) {
        auto safe_area = std::vector<bool>(num_intersections, false);
        board->ComputeSafeArea(safe_area, false);

        for (int index = 0; index < num_intersections; ++index) {
            if (safe_area[index]) {
                area_it[index] = static_cast<float>(true);
            }
        }
    } else if (encoder_version == 2) {
        if (rule_set.GetScoring() == kTerritory) {
            return;
        }

        auto ownership = std::vector<int>(num_intersections, kInvalid);
        auto safe_area = std::vector<bool>(num_intersections, false);

        board->ComputeOwnerArea(ownership, {});
        board->ComputeSafeArea(safe_area, false);

        for (int index = 0; index < num_intersections; ++index) {
            bool safe = safe_area[index];
            int owner = ownership[index];

            if (safe) {
                if (owner == to_move) {
                    area_it[index + 0 * num_intersections] = static_cast<float>(true);
                } else if (owner == (!to_move)) {
                    area_it[index + 1 * num_intersections] = static_cast<float>(true);
                }
            }
            if (owner == to_move) {
                area_it[index + 2 * num_intersections] = static_cast<float>(true);
            } else if (owner == (!to_move)) {
                area_it[index + 3 * num_intersections] = static_cast<float>(true);
            }
        }
    } else if (encoder_version == 3) {
        for (const int color : {kBlack, kWhite}) {
            auto safe_area = std::vector<bool>(num_intersections, false);
            board->ComputePassAliveArea(safe_area, color, true, true);

            const auto safe_it = area_it + (color == to_move ? 0 : 1) * num_intersections;
            for (int index = 0; index < num_intersections; ++index) {
                if (safe_area[index]) {
                    safe_it[index] = static_cast<float>(true);
                }
            }
        }

        if (rule_set.GetScoring() == kArea) {
            auto score_area = std::vector<float>{};
            board->ComputeScoreArea(score_area, rule_set, {}, {});

            for (int index = 0; index < num_intersections; ++index) {
                if (score_area[index] != 0.f) {
                    const int color = score_area[index] > 0.f ? kBlack : kWhite;
                    area_it[index + (color == to_move ? 2 : 3) * num_intersections] =
                        static_cast<float>(true);
                }
            }
        }
    }
}

void Encoder::FillLiberties(const Board* board,
                            std::vector<float>::iterator liberties_it,
                            const int encoder_version) const {
    const auto num_intersections = board->GetNumIntersections();
    auto num_planes = 0;
    if (encoder_version == 3) {
        num_planes = 8;
    } else if (encoder_version == 1 || encoder_version == 2) {
        num_planes = 4;
    }

    for (int index = 0; index < num_intersections; ++index) {
        auto vtx = board->IndexToVertex(index);
        auto state = board->GetState(vtx);

        if (state == kBlack || state == kWhite) {
            auto liberties = board->GetLiberties(vtx);
            if (encoder_version == 3) {
                liberties = std::min(liberties, num_planes);
            }
            if (liberties <= num_planes) {
                liberties_it[index + (liberties - 1) * num_intersections] =
                    static_cast<float>(true);
            }
        }
    }
}

void Encoder::FillLadder(const Board* board, std::vector<float>::iterator ladder_it) const {
    const auto num_intersections = board->GetNumIntersections();
    const auto ladders = board->GetLadderMap();

    for (const auto type : {kLadderDeath, kLadderEscapable, kLadderAtari, kLadderTake}) {
        for (int index = 0; index < num_intersections; ++index) {
            if (ladders[index] & LadderBit(type)) {
                ladder_it[index] = static_cast<float>(true);
            }
        }
        ladder_it += num_intersections;
    }
}

void Encoder::FillLadderHistory(const GameState& state,
                                std::vector<float>::iterator ladder_it) const {
    const auto num_intersections = state.GetNumIntersections();
    const auto capturable = LadderBit(kLadderDeath) | LadderBit(kLadderEscapable);

    for (int p = 1; p <= 2; ++p) {
        const auto board = state.GetPastBoard(std::min(p, state.GetMoveNumber()));
        const auto ladders = board->GetLadderMap();
        for (int index = 0; index < num_intersections; ++index) {
            if (ladders[index] & capturable) {
                ladder_it[index] = static_cast<float>(true);
            }
        }
        ladder_it += num_intersections;
    }
}

void Encoder::FillLibertyRatio(const Board* board, std::vector<float>::iterator ratio_it) const {
    const auto num_intersections = board->GetNumIntersections();

    for (int index = 0; index < num_intersections; ++index) {
        const auto vtx = board->IndexToVertex(index);
        const auto state = board->GetState(vtx);

        if (state == kBlack || state == kWhite) {
            ratio_it[index] =
                static_cast<float>(std::min(board->GetLiberties(vtx), 24)) * (1.f / 24.f);
        }
    }
}

void Encoder::FillMisc(const GameState& state,
                       std::vector<float>::iterator misc_it,
                       const int encoder_version) const {
    const auto num_intersections = state.GetNumIntersections();
    const auto& rule_set = state.GetRuleSet();
    const auto Fill = [&](const int p, const float value) {
        std::fill(misc_it + p * num_intersections, misc_it + (p + 1) * num_intersections, value);
    };
    const auto BoolToFloat = [](const bool value) { return value ? 1.f : 0.f; };

    // The divisions are products with the reciprocals, which the python dataset
    // repeats to get the same bits.
    auto komi = state.GetKomiWithPenalty();
    if (state.GetToMove() == kWhite) {
        komi = 0.0f - komi;
    }
    const auto komi_val = komi * (1.f / 20.f);
    const auto scoring_val = BoolToFloat(state.GetScoringRule() == kTerritory);
    const auto intersections_val = static_cast<float>(num_intersections) * (1.f / 361.f);

    if (encoder_version == 1) {
        Fill(0, komi_val);
        Fill(1, -komi_val);
        Fill(2, intersections_val);
        Fill(3, 1.f);
    } else if (encoder_version == 2) {
        Fill(0, scoring_val);
        Fill(1, state.GetWave());
        Fill(2, komi_val);
        Fill(3, -komi_val);
        Fill(4, intersections_val);
        Fill(5, 1.f);
    } else if (encoder_version == 3) {
        Fill(0, scoring_val);
        Fill(1, BoolToFloat(rule_set.HasSekiTax()));
        Fill(2, BoolToFloat(rule_set.HasGroupTax()));
        Fill(3, BoolToFloat(rule_set.HasBoundaryTax()));
        Fill(4, BoolToFloat(state.IsButtonAvailable()));
        Fill(5, rule_set.GetCapture() * (1.f / 20.f));
        Fill(6, state.GetWave());
        Fill(7, komi_val);
        Fill(8, -komi_val);
        Fill(9, intersections_val);
        Fill(10, 1.f);
    }
}

void Encoder::EncoderFeatures(const GameState& state,
                              std::vector<float>::iterator it,
                              const int encoder_version) const {
    auto board = state.GetPastBoard(0);
    const auto color = state.GetToMove();
    const auto& rule_set = state.GetRuleSet();
    const auto shift = board->GetNumIntersections();

    if (encoder_version == 1) {
        auto ko_it = it + 0 * shift;        // 1p, ko move
        auto area_it = it + 1 * shift;      // 1p, pass-alive and pass-dead area
        auto liberties_it = it + 2 * shift; // 4p, strings with 1, 2, 3 and 4 liberties
        auto ladder_it = it + 6 * shift;    // 4p, ladder features
        auto misc_it = it + 10 * shift;     // 4p, others

        FillKoMove(board.get(), ko_it);
        FillArea(board.get(), color, rule_set, area_it, encoder_version);
        FillLiberties(board.get(), liberties_it, encoder_version);
        FillLadder(board.get(), ladder_it);
        FillMisc(state, misc_it, encoder_version);
    } else if (encoder_version == 2) {
        auto ko_it = it + 0 * shift;        // 1p, ko move
        auto area_it = it + 1 * shift;      // 4p, pass-alive and pass-dead area
        auto liberties_it = it + 5 * shift; // 4p, strings with 1, 2, 3 and 4 liberties
        auto ladder_it = it + 9 * shift;    // 4p, ladder features
        auto misc_it = it + 13 * shift;     // 6p, others

        FillKoMove(board.get(), ko_it);
        FillArea(board.get(), color, rule_set, area_it, encoder_version);
        FillLiberties(board.get(), liberties_it, encoder_version);
        FillLadder(board.get(), ladder_it);
        FillMisc(state, misc_it, encoder_version);
    } else if (encoder_version == 3) {
        auto ko_it = it + 0 * shift;              // 1p, ko move and superko moves
        auto area_it = it + 1 * shift;            // 4p, safe area and scoring area
        auto liberties_it = it + 5 * shift;       // 8p, strings with 1 to 8 or more liberties
        auto ladder_it = it + 13 * shift;         // 4p, ladder features
        auto ladder_history_it = it + 17 * shift; // 2p, ladder stones 1 and 2 moves ago
        auto ratio_it = it + 19 * shift;          // 1p, liberties ratio
        auto misc_it = it + 20 * shift;           // 11p, others

        FillKoMove(board.get(), ko_it);
        FillSuperkoMoves(state, ko_it);
        FillArea(board.get(), color, rule_set, area_it, encoder_version);
        FillLiberties(board.get(), liberties_it, encoder_version);
        FillLadder(board.get(), ladder_it);
        FillLadderHistory(state, ladder_history_it);
        FillLibertyRatio(board.get(), ratio_it);
        FillMisc(state, misc_it, encoder_version);
    }
}
