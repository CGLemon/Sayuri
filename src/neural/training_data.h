#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "game/rule_set.h"

struct TrainingData {
    int board_size;
    float komi;
    int side_to_move;

    std::vector<float> planes;
    std::vector<float> probabilities;
    std::vector<float> auxiliary_probabilities;
    std::vector<int> ownership;
    std::vector<std::int8_t> scoring;    // the scoring map times 120
    std::vector<std::uint8_t> liberties; // of the string on each point, at most 255

    int result;

    float q_value;
    float avg_q_value;
    float short_avg_q, middle_avg_q, long_avg_q;

    float final_score;
    float score_lead;
    float avg_score_lead;
    float short_avg_score, middle_avg_score, long_avg_score;

    float q_stddev, score_stddev;

    float kld;
    RuleSet rule_set;
    bool button_available;
    float wave;

    int accum_resign_cnt;
    bool discard{false};
};

// Saves the data that are not discarded into one npz file. They must share
// one board size and have the planes of the encoder version. The arrays are
// listed in train/README.md.
bool SaveTrainingData(const std::string& filename,
                      const std::vector<TrainingData>& chunk,
                      const int encoder_version);
