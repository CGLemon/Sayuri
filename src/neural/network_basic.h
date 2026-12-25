#pragma once

#include <array>
#include <memory>
#include <string>
#include <vector>

#include "game/types.h"
#include "neural/description.h"

static constexpr int kInputChannels = 55; // 8 past moves * 3
                                          // 19 binary features
                                          // 12 misc features

// The encoder of the network without weights.
static constexpr int kDefaultEncoderVersion = 3;

enum class PolicyBufferOffset : int {
    kNormal = 0,
    kOpponent = 1,
    kSoft = 2,
    kSoftOpponent = 3,
    kOptimistic = 4,
    kDefault
};

struct InputData {
    InputData() {
        planes.fill(0.f);
    };

    float komi{0.f};
    int board_size{-1};
    int side_to_move{kInvalid};
    PolicyBufferOffset offset{PolicyBufferOffset::kDefault};

    std::array<float, kInputChannels * kNumIntersections> planes;
};

struct OutputResult {
    OutputResult() {
        wdl.fill(0.0f);
        probabilities.fill(0.f);
        ownership.fill(0.f);
        scoring.fill(0.f);
    }
    void ImportQueryInfo(const OutputResult& other) {
        fp16 = other.fp16;
        board_size = other.board_size;
        komi = other.komi;
    }

    // Fill the result with the b-th entry of the batch. 'nn_board_size' may be larger
    // than the board of 'input'.
    void Fill(const DNNWeights& weights,
              const InputData& input,
              const int nn_board_size,
              const int b,
              const std::vector<float>& batch_prob,
              const std::vector<float>& batch_prob_pass,
              const std::vector<float>& batch_value_misc,
              const std::vector<float>& batch_ownership);

    bool fp16{false};
    int board_size{-1};
    float komi{0.f};

    float pass_probability{0.f};
    float wdl_winrate{0.f};
    float stm_winrate{0.f};
    float final_score{0.f};
    float q_error{0.f};
    float score_error{0.f};
    PolicyBufferOffset offset{PolicyBufferOffset::kDefault};

    std::array<float, 3> wdl;
    std::array<float, kNumIntersections> probabilities;
    std::array<float, kNumIntersections> ownership;
    // Ownership layer 2 of outputs 3, with every tax.
    std::array<float, kNumIntersections> scoring;
};

struct ForwardQuery {
    ForwardQuery() = default;

    static ForwardQuery Get() {
        ForwardQuery q;
        return q;
    }
    ForwardQuery SetTemperature(float temp) {
        temperature = temp;
        return *this;
    }
    ForwardQuery SetSymmetry(int symm) {
        symmetry = symm;
        return *this;
    }
    ForwardQuery SetCache(bool use_cache) {
        read_cache = use_cache;
        write_cache = use_cache;
        return *this;
    }
    ForwardQuery SetOffset(PolicyBufferOffset o) {
        if (o == PolicyBufferOffset::kDefault) {
            read_cache = true;
            write_cache = true;
        } else {
            read_cache = false;
            write_cache = false;
        }
        offset = o;
        return *this;
    }

    float temperature{1.0f};
    int symmetry{-1};
    bool read_cache{true};
    bool write_cache{true};
    PolicyBufferOffset offset{PolicyBufferOffset::kDefault};
};

struct ForwardPipeOption {
    ForwardPipeOption() = default;

    static ForwardPipeOption Get() {
        ForwardPipeOption o;
        return o;
    }

    ForwardPipeOption SetBoardSize(int size) {
        board_size = size;
        return *this;
    }
    ForwardPipeOption SetBatchSize(int size) {
        batch_size = size;
        return *this;
    }

    bool IsValidBoardSize() const {
        return board_size > 0;
    }
    bool IsValidBatchSize() const {
        return batch_size > 0;
    }

    int board_size{-1};
    int batch_size{-1};
};

class NetworkForwardPipe {
public:
    virtual ~NetworkForwardPipe() = default;

    virtual void Initialize(std::shared_ptr<DNNWeights> weights) = 0;

    virtual OutputResult Forward(const InputData& inpnt) = 0;

    virtual void Construct(ForwardPipeOption option, std::shared_ptr<DNNWeights> weights) = 0;

    virtual void Release() = 0;

    virtual void Destroy() = 0;

    virtual bool Valid() const = 0;

    virtual int GetNumWorkers() const {
        return 0;
    }

    inline std::string GetName() const {
        return Valid() ? weights_->name : "random";
    }

    inline std::string GetPath() const {
        return Valid() ? weights_->path : "";
    }

    inline int GetEncoderVersion() const {
        return Valid() ? weights_->encoder_version : kDefaultEncoderVersion;
    }

    inline int GetOutputsVersion() const {
        return Valid() ? weights_->outputs_version : 0;
    }

    std::shared_ptr<DNNWeights> weights_{nullptr};
};
