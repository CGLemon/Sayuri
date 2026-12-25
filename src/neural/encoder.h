#pragma once

#include <array>
#include <vector>

#include "game/game_state.h"
#include "game/symmetry.h"
#include "game/types.h"
#include "neural/network_basic.h"

class Encoder {
public:
    static Encoder& Get();

    // Get the Network input datas.
    InputData
    GetInputs(const GameState& state, const int symmetry, const int encoder_version) const;

    /*
     *
     * Get the Network input planes.
     *
     * v3 encoder:
     * planes 1 -24 : last 8 history moves, for each three planes
     *                    1. current player's stones on board
     *                    2. opponent player's stones on board
     *                    3. last move
     * plane     25 : ko move and superko moves
     * planes 26-27 : safe area, which is pass-alive or pass-dead
     * planes 28-29 : scoring, 1 on the points that still count after the taxes if the
     *                game ended now, always 0 under territory scoring
     * planes 30-37 : strings with 1, 2, 3, 4, 5, 6, 7 and 8 or more liberties
     * planes 38-41 : ladder features
     * planes 42-43 : stones capturable in a ladder 1 and 2 moves ago
     * plane     44 : min(liberties, 24)/24 on stones
     * plane     45 : scoring rule (area or territory)
     * planes 46-48 : seki, group and boundary taxes
     * plane     49 : button not taken yet
     * plane     50 : capture/20
     * plane     51 : wave
     * plane     52 : komi/20
     * plane     53 : -komi/20
     * plane     54 : intersections/361
     * plane     55 : fill ones
     *
     *
     * v2 encoder:
     * planes 1 -24 : last 8 history moves, for each three planes
     *                    1. current player's stones on board
     *                    2. opponent player's stones on board
     *                    3. last move
     * plane     25 : ko move
     * planes 26-29 : pass-alive and pass-dead area
     * planes 30-33 : strings with 1, 2, 3 and 4 liberties
     * planes 34-37 : ladder features
     * plane     38 : scoring rule (area or territory)
     * plane     39 : wave
     * plane     40 : komi/20
     * plane     41 : -komi/20
     * plane     42 : intersections/361
     * plane     43 : fill ones
     *
     *
     * v1 encoder:
     * planes 1 -24 : last 8 history moves, for each three planes
     *                    1. current player's stones on board
     *                    2. opponent player's stones on board
     *                    3. last move
     * plane     25 : ko move
     * plane     26 : pass-alive and pass-dead area
     * planes 27-30 : strings with 1, 2, 3 and 4 liberties
     * planes 31-34 : ladder features
     * plane     35 : komi/20
     * plane     36 : -komi/20
     * plane     37 : intersections/361
     * plane     38 : fill ones
     *
     */
    std::vector<float>
    GetPlanes(const GameState& state, const int symmetry, const int encoder_version) const;

    std::string
    GetPlanesString(const GameState& state, const int symmetry, const int encoder_version) const;

    // Three header lines, then one line per plane with its values in index order.
    std::string
    GetRawPlanesString(const GameState& state, const int symmetry, const int encoder_version) const;

    constexpr static int GetHistoryMoves(const int encoder_version) {
        if (encoder_version >= 1 && encoder_version <= 3) {
            return 8;
        }
        return 0;
    }
    constexpr static int GetNumBinaryFeatures(const int encoder_version) {
        if (encoder_version == 1) {
            return 10;
        }
        if (encoder_version == 2) {
            return 13;
        }
        if (encoder_version == 3) {
            return 19;
        }
        return 0;
    }
    // The features after the binary ones, which the training data leaves out.
    constexpr static int GetNumMiscFeatures(const int encoder_version) {
        if (encoder_version == 1) {
            return 4;
        }
        if (encoder_version == 2) {
            return 6;
        }
        if (encoder_version == 3) {
            return 12;
        }
        return 0;
    }
    constexpr static int GetNumFeatures(const int encoder_version) {
        return GetNumBinaryFeatures(encoder_version) + GetNumMiscFeatures(encoder_version);
    }
    constexpr static int GetInputChannels(const int encoder_version) {
        return 3 * GetHistoryMoves(encoder_version) + GetNumFeatures(encoder_version);
    }

private:
    void SymmetryPlanes(const GameState& state,
                        std::vector<float>& planes,
                        const int symmetry,
                        const int encoder_version) const;

    void FillColorStones(const Board* board,
                         std::vector<float>::iterator black_it,
                         std::vector<float>::iterator white_it) const;

    void FillMove(const Board* board, std::vector<float>::iterator move_it) const;

    void EncoderHistoryMove(const GameState& state,
                            std::vector<float>::iterator it,
                            const int encoder_version) const;

    void FillKoMove(const Board* board, std::vector<float>::iterator ko_it) const;

    void FillSuperkoMoves(const GameState& state, std::vector<float>::iterator ko_it) const;

    void FillArea(const Board* board,
                  const int to_move,
                  const RuleSet& rule_set,
                  std::vector<float>::iterator area_it,
                  const int encoder_version) const;

    void FillLiberties(const Board* board,
                       std::vector<float>::iterator liberties_it,
                       const int encoder_version) const;

    void FillLadder(const Board* board, std::vector<float>::iterator ladder_it) const;

    void FillLadderHistory(const GameState& state, std::vector<float>::iterator ladder_it) const;

    void FillLibertyRatio(const Board* board, std::vector<float>::iterator ratio_it) const;

    void FillMisc(const GameState& state,
                  std::vector<float>::iterator misc_it,
                  const int encoder_version) const;

    void EncoderFeatures(const GameState& state,
                         std::vector<float>::iterator it,
                         const int encoder_version) const;
};
