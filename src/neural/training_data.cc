#include "neural/training_data.h"

#include <cassert>
#include <cstddef>

#include "game/types.h"
#include "neural/encoder.h"
#include "utils/npz_writer.h"

bool SaveTrainingData(const std::string& filename,
                      const std::vector<TrainingData>& chunk,
                      const int encoder_version) {
    constexpr std::size_t kNumGlobals = 10;
    constexpr std::size_t kNumTargets = 13;

    auto saved_data = std::vector<const TrainingData*>{};
    for (const auto& data : chunk) {
        if (!data.discard) {
            saved_data.emplace_back(&data);
        }
    }
    const auto num_data = saved_data.size();
    const auto board_size = saved_data.empty() ? 0 : saved_data[0]->board_size;
    const auto num_intersections = static_cast<std::size_t>(board_size * board_size);
    const auto num_packed = (num_intersections + 7) / 8;
    const auto num_binary_planes = static_cast<std::size_t>(
        Encoder::GetInputChannels(encoder_version) - Encoder::GetNumMiscFeatures(encoder_version));
    const auto has_liberties = encoder_version == 3;

    auto planes = std::vector<std::uint8_t>(num_data * num_binary_planes * num_packed, 0);
    auto globals = std::vector<float>{};
    auto policy = std::vector<float>{};
    auto ownership = std::vector<std::int8_t>{};
    auto scoring = std::vector<std::int8_t>{};
    auto liberties = std::vector<std::uint8_t>{};
    auto targets = std::vector<float>{};

    for (std::size_t n = 0; n < num_data; ++n) {
        const auto& data = *saved_data[n];
        assert(data.board_size == board_size);

        for (std::size_t p = 0; p < num_binary_planes; ++p) {
            auto* packed = planes.data() + (n * num_binary_planes + p) * num_packed;
            for (std::size_t idx = 0; idx < num_intersections; ++idx) {
                if (data.planes[p * num_intersections + idx] != 0.f) {
                    // The bit order of numpy.packbits.
                    packed[idx / 8] |= 0x80 >> (idx % 8);
                }
            }
        }

        const auto& rule_set = data.rule_set;
        globals.insert(std::end(globals),
                       {static_cast<float>(data.board_size),
                        data.komi,
                        rule_set.GetScoring() == kArea ? 0.f : 1.f,
                        data.wave,
                        data.side_to_move == kBlack ? 1.f : 0.f,
                        rule_set.HasSekiTax() ? 1.f : 0.f,
                        rule_set.HasGroupTax() ? 1.f : 0.f,
                        rule_set.HasBoundaryTax() ? 1.f : 0.f,
                        data.button_available ? 1.f : 0.f,
                        rule_set.GetCapture()});

        policy.insert(
            std::end(policy), std::begin(data.probabilities), std::end(data.probabilities));
        policy.insert(std::end(policy),
                      std::begin(data.auxiliary_probabilities),
                      std::end(data.auxiliary_probabilities));
        ownership.insert(std::end(ownership), std::begin(data.ownership), std::end(data.ownership));
        scoring.insert(std::end(scoring), std::begin(data.scoring), std::end(data.scoring));
        if (has_liberties) {
            liberties.insert(
                std::end(liberties), std::begin(data.liberties), std::end(data.liberties));
        }

        targets.insert(std::end(targets),
                       {static_cast<float>(data.result),
                        data.avg_q_value,
                        data.short_avg_q,
                        data.middle_avg_q,
                        data.long_avg_q,
                        data.final_score,
                        data.avg_score_lead,
                        data.short_avg_score,
                        data.middle_avg_score,
                        data.long_avg_score,
                        data.q_stddev,
                        data.score_stddev,
                        data.kld});
    }

    auto writer = NpzWriter{};
    writer.Add<std::int32_t>("version", {}, {encoder_version});
    writer.Add<std::uint8_t>("planes", {num_data, num_binary_planes, num_packed}, planes);
    if (has_liberties) {
        writer.Add<std::uint8_t>("liberties", {num_data, num_intersections}, liberties);
    }
    writer.Add<float>("globals", {num_data, kNumGlobals}, globals);
    writer.Add<float>("policy", {num_data, 2, num_intersections + 1}, policy);
    writer.Add<std::int8_t>("ownership", {num_data, num_intersections}, ownership);
    writer.Add<std::int8_t>("scoring", {num_data, num_intersections}, scoring);
    writer.Add<float>("targets", {num_data, kNumTargets}, targets);
    return writer.Save(filename);
}
