#include "neural/network_basic.h"

#include <algorithm>
#include <iterator>

void OutputResult::Fill(const DNNWeights& weights,
                        const InputData& input,
                        const int nn_board_size,
                        const int batch_index,
                        const std::vector<float>& batch_prob,
                        const std::vector<float>& batch_prob_pass,
                        const std::vector<float>& batch_value_misc,
                        const std::vector<float>& batch_ownership) {
    const auto num_intersections = nn_board_size * nn_board_size;
    const auto misc_it = std::begin(batch_value_misc) + batch_index * weights.value_misc_outputs;
    const auto ownership_it =
        std::begin(batch_ownership) + batch_index * weights.ownership_channels * num_intersections;

    board_size = input.board_size;
    komi = input.komi;
    wdl[0] = misc_it[0];
    wdl[1] = misc_it[1];
    wdl[2] = misc_it[2];
    stm_winrate = misc_it[3];
    std::copy(ownership_it, ownership_it + num_intersections, std::begin(ownership));

    if (weights.outputs_version == 3) {
        offset = input.offset;
        final_score = misc_it[8];
        q_error = misc_it[13];
        score_error = misc_it[14];
        std::copy(ownership_it + num_intersections,
                  ownership_it + 2 * num_intersections,
                  std::begin(scoring));
    } else if (weights.outputs_version == 2) {
        offset = input.offset;
        final_score = misc_it[8];
        q_error = misc_it[13];
        score_error = misc_it[14];
    } else if (weights.outputs_version == 1) {
        offset = PolicyBufferOffset::kNormal;
        final_score = misc_it[4];
        q_error = 0.f;
        score_error = 0.f;
    }

    const auto policy_index = static_cast<int>(offset);
    const auto prob_it =
        std::begin(batch_prob) +
        (batch_index * weights.probabilities_channels + policy_index) * num_intersections;
    std::copy(prob_it, prob_it + num_intersections, std::begin(probabilities));
    pass_probability =
        batch_prob_pass[batch_index * weights.pass_probability_outputs + policy_index];
}
