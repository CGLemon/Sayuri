#include "selfplay/engine.h"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

#include "config.h"
#include "game/game_state.h"
#include "game/sgf.h"
#include "mcts/search.h"
#include "utils/komi.h"
#include "utils/log.h"
#include "utils/random.h"
#include "utils/splitter.h"

namespace {

// The 'prob' of the queries add up to 1.
template <typename Query> const Query& PickQuery(const std::vector<Query>& queries) {
    constexpr std::uint32_t kRange = 1000000;
    const auto rand = Random<>::Get().RandFix(kRange);

    auto acc_prob = 0.f;
    for (const auto& query : queries) {
        acc_prob += query.prob;
        if (rand <= kRange * acc_prob) {
            return query;
        }
    }
    return queries.front();
}

} // namespace

void Engine::Initialize() {
    default_playouts_ = GetOption<int>("playouts");
    komi_stddev_ = GetOption<float>("komi_stddev");
    komi_big_stddev_ = GetOption<float>("komi_big_stddev");
    komi_big_stddev_prob_ = GetOption<float>("komi_big_stddev_prob");
    handicap_fair_komi_prob_ = GetOption<float>("handicap_fair_komi_prob");
    random_opening_prob_ = GetOption<float>("random_opening_prob");
    random_moves_factor_ = GetOption<float>("random_moves_factor");
    random_opening_temp_ = GetOption<float>("random_opening_temp");
    agents_ = std::make_unique<ParallelAgents>(GetOption<int>("parallel_games"));

    ParseQueries();
}

void Engine::Abort() {
    agents_->Shutdown();
}

bool Engine::ShouldHalt() const {
    return agents_->ShouldHalt();
}

void Engine::ParseQueries() {
    const auto query_cnt = IsOptionDefault("selfplay_query") ? 0 : GetOptionCount("selfplay_query");
    float bq_acc_prob = 0.f;

    for (int idx = 0; idx < query_cnt; ++idx) {
        auto query = GetOption<std::string>("selfplay_query", idx);
        const auto raw_query = query;

        if (query.empty()) {
            break;
        }
        for (char& c : query) {
            if (c == ':') {
                c = ' ';
            }
        }
        auto spt = Splitter(query);
        auto maintoken = spt.GetWord(0);

        if (maintoken->Get<>() == "bkp" && spt.GetCount() == 4) {
            // boardsize-komi-probabilities
            // "bkp:19:7.5:0.2"

            // Assume the query is valid.
            BoardQuery q;
            q.board_size = spt.GetWord(1)->Get<int>();
            q.komi = spt.GetWord(2)->Get<float>();
            q.prob = spt.GetWord(3)->Get<float>();
            board_queries_.emplace_back(q);
            bq_acc_prob += q.prob;
        } else if (maintoken->Get<>() == "bhp" && spt.GetCount() == 4) {
            // boardsize-handicaps-probabilities
            // "bhp:9:2:0.1"

            HandicapQuery q;
            q.board_size = spt.GetWord(1)->Get<int>();
            q.handicaps = spt.GetWord(2)->Get<int>();
            q.probabilities = spt.GetWord(3)->Get<float>();
            if (q.handicaps >= 2) {
                handicap_queries_.emplace_back(q);
            }
        } else if (maintoken->Get<>() == "rsp") {
            // rule set-probabilities, where "any" expands into every legal value
            // "rsp:scoring=any,tax=seki:0.5"
            auto error = spt.GetCount() != 3;
            const auto weight = error ? 0.f : spt.GetWord(2)->Get<float>(0.f, error);
            if (error) {
                throw std::invalid_argument("the query '" + raw_query +
                                            "' needs the form rsp:<rule set>:<weight>");
            }
            const auto rule_sets = RuleSet::Get().Expand(spt.GetWord(1)->Get<>());
            for (const auto& rule_set : rule_sets) {
                const auto prob = weight / static_cast<float>(rule_sets.size());
                auto it = std::find_if(std::begin(rule_queries_),
                                       std::end(rule_queries_),
                                       [&](const RuleQuery& q) { return q.rule_set == rule_set; });
                if (it == std::end(rule_queries_)) {
                    rule_queries_.emplace_back(RuleQuery{rule_set, prob});
                } else {
                    it->prob += prob;
                }
            }
        } else if (maintoken->Get<>() == "srs") {
            throw std::invalid_argument("the query srs is removed, use rsp:<rule set>:<weight>");
        }
    }

    int max_bsize = -1;
    if (board_queries_.empty()) {
        BoardQuery q;
        q.board_size = GetOption<int>("default_boardsize");
        q.komi = GetOption<float>("default_komi");
        q.prob = 1.f;
        board_queries_.emplace_back(q);
        max_bsize = q.board_size;
    } else {
        for (auto& q : board_queries_) {
            q.prob /= bq_acc_prob;
            max_bsize = std::max(q.board_size, max_bsize);
        }
    }

    if (rule_queries_.empty()) {
        rule_queries_.emplace_back(RuleQuery{RuleSet{}, 1.f});
    }

    // The cleanup of territory scoring plays on under the same rule set with area scoring.
    auto rq_acc_prob = 0.f;
    for (const auto& q : rule_queries_) {
        const auto cleanup = q.rule_set.WithScoring(kArea);
        const auto has_cleanup =
            std::any_of(std::begin(rule_queries_),
                        std::end(rule_queries_),
                        [&](const RuleQuery& other) { return other.rule_set == cleanup; });
        if (!has_cleanup) {
            throw std::invalid_argument("the rule set " + q.rule_set.ToString(false) + " needs " +
                                        cleanup.ToString(false) + " in rsp for its cleanup");
        }
        LOGGING << "Rule set " << q.rule_set.ToString(false) << " has the weight " << q.prob
                << ".\n";
        rq_acc_prob += q.prob;
    }
    for (auto& q : rule_queries_) {
        q.prob /= rq_acc_prob;
    }

    // Adjust the matched NN size.
    agents_->GetNetwork().Reconstruct(Network::Option::Get().SetBoardSize(max_bsize));
}

void Engine::GatherSgfString(std::string& sgf, int g) {
    auto& state = agents_->GetContext(g).GetState();
    state.RewriteComment(state.GetRuleSet().ToString(false), 0);
    sgf = Sgf::Get().ToString(state);
}

void Engine::GatherTrainingData(std::vector<TrainingData>& chunk, int g) {
    agents_->GetContext(g).GetSearch().GatherTrainingBuffer(chunk);
}

void Engine::PrepareGame(int g) {
    auto& state = agents_->GetContext(g).GetState();

    state.ClearBoard();

    const auto& board_query = PickQuery(board_queries_);
    state.Reset(board_query.board_size, board_query.komi, PickQuery(rule_queries_).rule_set);

    const int h = GetHandicaps(g);
    if (h > 0) {
        SetHandicapGame(g, h);
    } else {
        SetNormalGame(g);
    }
}

void Engine::Selfplay(int g) {
    auto& ctx = agents_->GetContext(g);
    auto& state = ctx.GetState();
    while (!state.IsGameOver()) {
        state.PlayMove(ctx.GetSearch().GetSelfPlayMove());
    }
    ctx.GetSearch().UpdateTerritoryHelper();
}

void Engine::SetNormalGame(int g) {
    if (Random<>::Get().Roulette(random_opening_prob_)) {
        SetRandomOpeningGame(g);
    }
    SetUnfairKomi(g);
}

void Engine::SetHandicapGame(int g, int handicaps) {
    auto& ctx = agents_->GetContext(g);
    auto& state = ctx.GetState();

    for (int i = 0; i < handicaps - 1; ++i) {
        state.SetToMove(kBlack);
        int random_move = ctx.GetNetwork().GetVertexWithPolicy(state, 0.8f, false);
        state.AppendMove(random_move, kBlack);
    }
    state.SetHandicap(handicaps);
    SetFairKomi(g);

    if (Random<>::Get().Roulette(random_opening_prob_)) {
        SetRandomOpeningGame(g);
    }
    if (!Random<>::Get().Roulette(handicap_fair_komi_prob_)) {
        SetUnfairKomi(g);
    }
}

void Engine::SetRandomOpeningGame(int g) {
    auto& ctx = agents_->GetContext(g);
    auto& state = ctx.GetState();

    const int board_size = state.GetBoardSize();
    const int random_moves_cnt = random_moves_factor_ * state.GetNumIntersections();
    auto dist = std::normal_distribution<float>(0.f, (float)board_size / 4);
    const int remainig_random_moves =
        std::max(int(dist(Random<>::Get())) + random_moves_cnt - state.GetMoveNumber(), 0);

    const float lambda = 0.69314718056f / board_size;
    const float init_temp = random_opening_temp_;
    int times = 0;
    for (int i = 0; i < remainig_random_moves; ++i) {
        if (state.GetPasses() >= 2) {
            break;
        }
        float curr_temp = std::max(init_temp * std::exp(-(lambda * times)), 0.8f);

        int random_move = ctx.GetNetwork().GetVertexWithPolicy(state, curr_temp, false);
        state.PlayMove(random_move);
        times += 1;
    }
    SetFairKomi(g);
}

void Engine::SetUnfairKomi(int g) {
    auto& state = agents_->GetContext(g).GetState();
    float komi = state.GetKomi();

    float stddev = komi_stddev_;
    if (Random<>::Get().Roulette(komi_big_stddev_prob_)) {
        stddev = komi_big_stddev_;
    }

    auto dist = std::normal_distribution<float>(0.f, stddev);
    float bonus = dist(Random<>::Get());

    state.SetKomi(AdjustKomi<float>(komi + bonus));
}

void Engine::SetFairKomi(int g) {
    auto& ctx = agents_->GetContext(g);
    auto& state = ctx.GetState();

    auto result = ctx.GetSearch().Computation(default_playouts_, Search::kNoExploring);
    auto komi = state.GetKomi();
    auto score_lead = result.root_score_lead;

    if (state.GetToMove() == kWhite) {
        score_lead = 0.0f - score_lead;
    }

    state.SetKomi(AdjustKomi<float>(komi + score_lead));
}

int Engine::GetHandicaps(int g) {
    auto& state = agents_->GetContext(g).GetState();

    for (auto& q : handicap_queries_) {
        if (state.GetBoardSize() == q.board_size) {
            if (Random<>::Get().Roulette(q.probabilities)) {
                return Random<>::Get().Generate() % (q.handicaps - 1) + 2;
            }
        }
    }
    return 0;
}

int Engine::GetParallelGames() const {
    return agents_->GetNumContexts();
}

int Engine::GetEncoderVersion() const {
    return agents_->GetNetwork().GetEncoderVersion();
}

std::string Engine::GetNetReportQueries() {
    auto oss = std::ostringstream{};
    oss << agents_->GetNetwork().GetName() << " " << agents_->GetNetwork().GetNumQueries();
    return oss.str();
}
