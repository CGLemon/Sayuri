#include "game/game_state.h"

#include <algorithm>
#include <cmath>
#include <random>

#include "game/types.h"
#include "pattern/gammas_dict.h"
#include "pattern/pattern.h"
#include "utils/komi.h"
#include "utils/log.h"
#include "utils/logits.h"
#include "utils/random.h"
#include "utils/splitter.h"

void GameState::Reset(const int boardsize, const float komi, const RuleSet& rule_set) {
    board_.Reset(boardsize);
    SetKomi(komi);
    SetRuleSet(rule_set);
    ko_hash_history_.clear();
    game_history_.clear();
    append_moves_.clear();
    comments_.clear();

    ko_hash_history_.emplace_back(GetKoHash());
    game_history_.emplace_back(std::make_shared<Board>(board_));
    comments_.emplace_back(std::string{});

    winner_ = kUndecide;
    handicap_ = 0;
    move_number_ = 0;
    last_comment_.clear();
    ClearCleanupEnd();
}

void GameState::SetBoardSize(const int boardsize) {
    const auto rule_set = rule_set_;
    float komi = GetKomi();

    Reset(boardsize, komi, rule_set);
}

void GameState::ClearBoard() {
    const auto rule_set = rule_set_;
    int boardsize = GetBoardSize();
    float komi = GetKomi();

    Reset(boardsize, komi, rule_set);
}

void GameState::PlayMoveFast(const int vtx, const int color) {
    if (vtx != kResign) {
        board_.PlayMoveAssumeLegal(vtx, color);
        move_number_++;
    }
}

bool GameState::AppendMove(const int vtx, const int color) {
    if (vtx == kResign || vtx == kPass) {
        return false;
    }
    if (move_number_ != 0) {
        ClearBoard(); // Be sure appended Moves are the first move.
    }

    if (IsLegalMove(vtx, color)) {
        board_.PlayMoveAssumeLegal(vtx, color);
        board_.SetToMove(kBlack);
        board_.SetLastMove(kNullVertex, kNullVertex);

        last_comment_.clear();
        move_number_ = 0;

        // Clear the history buffer. Be sure the first game state
        // in the history buffer should be current game state.
        ko_hash_history_.clear();
        game_history_.clear();
        comments_.clear();

        ko_hash_history_.emplace_back(GetKoHash());
        game_history_.emplace_back(std::make_shared<Board>(board_));
        append_moves_.emplace_back(vtx, color);
        comments_.emplace_back(std::string{});

        return true;
    }
    return false;
}

bool GameState::PlayMove(const int vtx) {
    return PlayMove(vtx, GetToMove());
}

bool GameState::PlayMove(const int vtx, const int color) {
    if (vtx == kResign) {
        if (color == kBlack) {
            winner_ = kWhiteWon;
        } else {
            winner_ = kBlackWon;
        }
        return true;
    }

    if (IsLegalMove(vtx, color)) {
        board_.PlayMoveAssumeLegal(vtx, color);
        move_number_++;

        // Cut off unused history.
        ko_hash_history_.resize(move_number_);
        game_history_.resize(move_number_);
        comments_.resize(move_number_);

        ko_hash_history_.emplace_back(GetKoHash());
        game_history_.emplace_back(std::make_shared<Board>(board_));
        PushComment();
        ClearCleanupEnd();

        return true;
    }
    return false;
}

bool GameState::UndoMove() {
    if (move_number_ >= 1) {
        // Cut off unused history.
        ko_hash_history_.resize(move_number_);
        game_history_.resize(move_number_);
        comments_.resize(move_number_);

        board_ = *game_history_[move_number_ - 1];

        winner_ = kUndecide;
        move_number_--;
        ClearCleanupEnd();

        return true;
    }
    return false;
}

int GameState::TextToVertex(std::string text) const {
    if (text.size() < 2) {
        return kNullVertex;
    }

    if (text == "PASS" || text == "pass") {
        return kPass;
    } else if (text == "RESIGN" || text == "resign") {
        return kResign;
    }

    int x = -1;
    int y = -1;
    if (text[0] >= 'a' && text[0] <= 'z') {
        x = text[0] - 'a';
        if (text[0] >= 'i')
            x--;
    } else if (text[0] >= 'A' && text[0] <= 'Z') {
        x = text[0] - 'A';
        if (text[0] >= 'I')
            x--;
    }
    auto y_str = std::string{};
    auto skip = bool{false};
    std::for_each(std::next(std::begin(text), 1), std::end(text), [&](const auto in) -> void {
        if (skip) {
            return;
        }
        if (in >= '0' && in <= '9') {
            y_str += in;
        } else {
            y_str = std::string{};
            skip = true;
        }
    });
    if (!y_str.empty()) {
        y = std::stoi(y_str) - 1;
    }

    if (x == -1 || y == -1) {
        return kNullVertex;
    }
    return board_.GetVertex(x, y);
}

int GameState::TextToColor(std::string text) const {
    auto lower = text;
    for (auto& c : lower) {
        c = std::tolower(c);
    }

    if (lower == "b" || lower == "black") {
        return kBlack;
    } else if (lower == "w" || lower == "white") {
        return kWhite;
    }
    return kInvalid;
}

std::string GameState::VertexToSgf(const int vtx) const {
    assert(vtx != kNullVertex);

    if (vtx == kPass || vtx == kResign) {
        return std::string{};
    }

    auto out = std::ostringstream{};
    const auto x = GetX(vtx);
    const auto y = GetBoardSize() - GetY(vtx) - 1;

    if (x >= 26) {
        out << static_cast<char>(x - 26 + 'A');
    } else {
        out << static_cast<char>(x + 'a');
    }

    if (y >= 26) {
        out << static_cast<char>(y - 26 + 'A');
    } else {
        out << static_cast<char>(y + 'a');
    }

    return out.str();
}

std::string GameState::VertexToText(const int vtx) const {
    assert(vtx != kNullVertex);

    if (vtx == kPass) {
        return "pass";
    }
    if (vtx == kResign) {
        return "resign";
    }

    auto out = std::ostringstream{};
    const auto x = GetX(vtx);
    const auto y = GetY(vtx);

    auto offset = 0;
    if (static_cast<char>(x + 'A') >= 'I') {
        offset = 1;
    }

    out << static_cast<char>(x + offset + 'A');
    out << y + 1;

    return out.str();
}

bool GameState::PlayTextMove(std::string input) {
    int color = kInvalid;
    int vertex = kNullVertex;

    auto spt = Splitter(input);

    if (spt.GetCount() == 2) {
        const auto color_str = spt.GetWord(0)->Get<>();
        const auto vtx_str = spt.GetWord(1)->Get<>();
        color = TextToColor(color_str);
        vertex = TextToVertex(vtx_str);
    } else if (spt.GetCount() == 1) {
        const auto vtx_str = spt.GetWord(0)->Get<>();
        color = board_.GetToMove();
        vertex = TextToVertex(vtx_str);
    }

    if (color == kInvalid || vertex == kNullVertex) {
        return false;
    }

    return PlayMove(vertex, color);
}

void GameState::ShowMoveTypes(int vtx, int color) const {
    if (color == kBlack) {
        LOGGING << "Black ";
    } else {
        LOGGING << "White ";
    }
    LOGGING << VertexToText(vtx) << ' ' << board_.GetMoveDebugString(vtx, color) << std::endl;
}

std::string GameState::GetStateString() const {
    auto out = std::ostringstream{};
    out << "{";
    out << "Next Player: ";
    if (GetToMove() == kBlack) {
        out << "Black";
    } else if (GetToMove() == kWhite) {
        out << "White";
    } else {
        out << "Error";
    }
    out << ", ";
    out << "Move Number: " << move_number_ << ", ";
    out << "Komi: " << GetKomi() << ", ";
    out << "Board Size: " << GetBoardSize() << ", ";
    out << "Handicap: " << GetHandicap() << ", ";
    out << "Rule: " << rule_set_.ToString(false);

    out << "}" << std::endl;
    return out.str();
}

void GameState::ShowBoard() const {
    LOGGING << board_.GetBoardString(board_.GetLastMove(), false);
    LOGGING << GetStateString();
}

void GameState::SetWinner(GameResult result) {
    winner_ = result;
}

void GameState::SetKomi(float komi) {
    bool negative = komi < 0.f;
    if (negative) {
        komi = -komi;
    }

    int integer_part = static_cast<int>(komi);
    float float_part = komi - static_cast<float>(integer_part);

    if (IsSameKomi(float_part, 0.f)) {
        komi_half_ = false;
    } else if (IsSameKomi(float_part, 0.5f)) {
        komi_half_ = true;
    } else {
        LOGGING << "Only accept for integer komi or half komi." << std::endl;
        return;
    }

    komi_negative_ = negative;
    komi_integer_ = integer_part;

    komi_hash_ =
        Zobrist::kKomi[std::min(komi_integer_, static_cast<int>(Zobrist::kKomi.size()) - 1)];
    if (komi_negative_) {
        komi_hash_ ^= Zobrist::kNegativeKomi;
    }
    if (komi_half_) {
        komi_hash_ ^= Zobrist::kHalfKomi;
    }
}

void GameState::SetToMove(const int color) {
    board_.SetToMove(color);
}

void GameState::SetHandicap(int handicap) {
    handicap_ = handicap;
}

void GameState::SetRuleSet(const RuleSet& rule_set) {
    board_.EnableButton(rule_set.HasButton());
    for (auto& board : game_history_) {
        if ((board->GetButton() != ButtonState::kNone) != rule_set.HasButton()) {
            auto copy = std::make_shared<Board>(*board);
            copy->EnableButton(rule_set.HasButton());
            board = copy;
        }
    }
    rule_set_ = rule_set;
}

void GameState::SetCleanupEnd(const Board& cleanup_end) {
    cleanup_end.ComputeOwnerArea(cleanup_owner_, {});
    cleanup_end.ComputeRegionArea(cleanup_region_, cleanup_owner_);
}

void GameState::ClearCleanupEnd() {
    cleanup_owner_.clear();
    cleanup_region_.clear();
}

bool GameState::IsGameOver() const {
    return winner_ != kUndecide || GetPasses() >= 2;
}

bool GameState::IsSuperko() const {
    auto first = std::crbegin(ko_hash_history_);
    auto last = std::crend(ko_hash_history_);

    auto res = std::find(++first, last, GetKoHash());

    return res != last;
}

std::vector<int> GameState::GetSuperkoMoves() const {
    const auto color = GetToMove();
    auto moves = std::vector<int>{};

    for (int i = 0; i < board_.GetEmptyCount(); ++i) {
        const auto vtx = board_.GetEmpty(i);
        // The repeated position has a stone on the vertex, so the vertex once held one.
        if (!board_.HasEverHeldStone(vtx) || !board_.IsLegalMove(vtx, color)) {
            continue;
        }
        const auto ko_hash = board_.ComputeKoHashAfterMove(vtx, color);
        if (std::find(std::begin(ko_hash_history_), std::end(ko_hash_history_), ko_hash) !=
            std::end(ko_hash_history_)) {
            moves.emplace_back(vtx);
        }
    }
    return moves;
}

bool GameState::IsLegalMove(const int vertex) const {
    return board_.IsLegalMove(vertex, GetToMove());
}

bool GameState::IsLegalMove(const int vertex, const int color) const {
    return board_.IsLegalMove(vertex, color);
}

bool GameState::IsLegalMove(const int vertex,
                            const int color,
                            std::function<bool(int, int)> AvoidToMove) const {
    return board_.IsLegalMove(vertex, color, AvoidToMove);
}

bool GameState::SetFixdHandicap(int handicap) {
    const auto ValidHandicap = [](int bsize, int handicap) {
        if (handicap < 2 || handicap > 9) {
            return false;
        }
        if (bsize % 2 == 0 && handicap > 4) {
            return false;
        }
        if (bsize == 7 && handicap > 4) {
            return false;
        }
        if (bsize < 7 && handicap > 0) {
            return false;
        }
        return true;
    };
    // Maybe like this, https://senseis.xmp.net/?HandicapPlacement

    const int board_size = GetBoardSize();
    const int high = board_size >= 13 ? 3 : 2;
    const int mid = board_size / 2;
    const int low = board_size - 1 - high;

    if (!ValidHandicap(board_size, handicap)) {
        return false;
    }

    auto movelist_vertex = std::vector<int>{};

    if (handicap >= 2) {
        movelist_vertex.emplace_back(GetVertex(low, low));
        movelist_vertex.emplace_back(GetVertex(high, high));
    }

    if (handicap >= 3) {
        movelist_vertex.emplace_back(GetVertex(high, low));
    }

    if (handicap >= 4) {
        movelist_vertex.emplace_back(GetVertex(low, high));
    }

    if (handicap >= 5 && handicap % 2 == 1) {
        movelist_vertex.emplace_back(GetVertex(mid, mid));
    }

    if (handicap >= 6) {
        movelist_vertex.emplace_back(GetVertex(low, mid));
        movelist_vertex.emplace_back(GetVertex(high, mid));
    }

    if (handicap >= 8) {
        movelist_vertex.emplace_back(GetVertex(mid, low));
        movelist_vertex.emplace_back(GetVertex(mid, high));
    }

    PlayHandicapStones(movelist_vertex, true);

    return true;
}

bool GameState::SetFreeHandicap(std::vector<std::string> movelist) {
    auto movelist_vertex = std::vector<int>(movelist.size());
    std::transform(std::begin(movelist),
                   std::end(movelist),
                   std::begin(movelist_vertex),
                   [this](auto text) { return TextToVertex(text); });
    return PlayHandicapStones(movelist_vertex, true);
}

std::vector<int> GameState::PlaceFreeHandicap(int handicap) {
    auto stones_list = std::vector<int>{};
    auto num_intersections = GetNumIntersections();

    if (SetFixdHandicap(handicap)) {
        for (int idx = 0; idx < num_intersections; ++idx) {
            const auto vtx = IndexToVertex(idx);
            if (GetState(vtx) == kBlack) {
                stones_list.emplace_back(vtx);
            }
        }
    }

    return stones_list;
}

bool GameState::PlayHandicapStones(std::vector<int> movelist_vertex,
                                   bool kata_like_handicap_style) {
    auto fork_state = *this;
    fork_state.ClearBoard();

    const int size = movelist_vertex.size();

    for (int i = 0; i < size; ++i) {
        const auto vtx = movelist_vertex[i];
        if (fork_state.IsLegalMove(vtx, kBlack)) {
            if (i == size - 1 && kata_like_handicap_style) {
                // The last handicap move is not appending move
                // in the KataGo's SGF.
                fork_state.PlayMove(vtx, kBlack);
            } else {
                fork_state.AppendMove(vtx, kBlack);
            }
        } else {
            return false;
        }
    }

    // Legal status. Copy the status.
    *this = fork_state;

    SetHandicap(movelist_vertex.size());
    SetToMove(kWhite);

    return true;
}

std::vector<int> GameState::GetOwnership() const {
    auto res = std::vector<int>(GetNumIntersections(), kInvalid);

    if (GetScoringRule() == kTerritory) {
        board_.ComputeOwnerArea(res, cleanup_owner_);
    } else {
        board_.ComputeOwnerArea(res, {});
    }

    return res;
}

int GameState::GetCaptureAllDeadMove(const std::vector<float>& ownership,
                                     const float threshold) const {
    const auto color = GetToMove();

    // Not the ownership of GetOwnership(), which gives a whole living area to one side and
    // hides the dead stones in it.
    auto reach_area = std::vector<int>(GetNumIntersections(), kInvalid);
    board_.ComputeReachArea(reach_area);

    auto moves = std::vector<int>{};
    for (int idx = 0; idx < GetNumIntersections(); ++idx) {
        const auto vtx = IndexToVertex(idx);
        const auto beside_own_string = reach_area[idx] == kEmpty && IsNeighborColor(vtx, color);
        const auto in_opponent_eye = reach_area[idx] == (!color);
        if (ownership[idx] > threshold && IsLegalMove(vtx, color) &&
            (beside_own_string || in_opponent_eye)) {
            moves.emplace_back(vtx);
        }
    }
    std::shuffle(std::begin(moves), std::end(moves), Random<>::Get());
    std::stable_partition(std::begin(moves), std::end(moves), [&](const int vtx) {
        return board_.IsCaptureMove(vtx, color);
    });

    for (const auto vtx : moves) {
        auto fork_state = *this;
        fork_state.PlayMove(vtx, color);
        if (!fork_state.IsSuperko()) {
            return vtx;
        }
    }
    return kNullVertex;
}

void GameState::PlayRandomMove() {
    auto candidate_moves = std::vector<int>{};
    const int color = GetToMove();

    board_.GenerateCandidateMoves(candidate_moves, color);
    std::shuffle(std::begin(candidate_moves), std::end(candidate_moves), Random<>::Get());

    if (Random<>::Get().Roulette(0.90)) {
        // ~90%: capture
        for (const auto vtx : candidate_moves) {
            if (board_.IsCaptureMove(vtx, color)) {
                PlayMoveFast(vtx, color);
                return;
            }
        }
    }
    if (Random<>::Get().Roulette(0.95)) {
        // ~95%: pattern3
        for (const auto vtx : candidate_moves) {
            if (board_.MatchPattern3(vtx) && !board_.IsSelfAtariMove(vtx, color)) {
                PlayMoveFast(vtx, color);
                return;
            }
        }
    }
    if (Random<>::Get().Roulette(0.90)) {
        // ~90%: atari
        for (const auto vtx : candidate_moves) {
            if (board_.IsAtariMove(vtx, color) && !board_.IsSelfAtariMove(vtx, color)) {
                PlayMoveFast(vtx, color);
                return;
            }
        }
    }
    if (Random<>::Get().Roulette(0.90)) {
        // ~90%: escape
        for (const auto vtx : candidate_moves) {
            if (board_.IsEscapeMove(vtx, color) && !board_.IsSelfAtariMove(vtx, color)) {
                PlayMoveFast(vtx, color);
                return;
            }
        }
    }

    // gather the legal moves
    const int empty_cnt = board_.GetEmptyCount();
    auto legal_moves = std::vector<int>{};

    for (int i = 0; i < empty_cnt; ++i) {
        const auto vtx = board_.GetEmpty(i);

        if (IsLegalMove(vtx, color) &&
            !(board_.IsSimpleEye(vtx, color) && !board_.IsCaptureMove(vtx, color) &&
              !board_.IsEscapeMove(vtx, color))) {
            legal_moves.emplace_back(vtx);
        }
    }

    // there is no legal move
    if (legal_moves.empty()) {
        PlayMoveFast(kPass, color);
        return;
    }

    int selected = Random<>::Get().Generate() % legal_moves.size();
    PlayMoveFast(legal_moves[selected], color);
}

float GameState::GetGammaValue(const int vtx, const int color) const {
    if (board_.GetState(vtx) != kEmpty || !board_.IsLegalMove(vtx, color)) {
        return 0.f;
    }

    float val = 1.f;

    std::uint64_t hash = 0ULL;
    float gamma = 0.f;

    for (int d = 2; d < kMaxPatternDist + 1; ++d) {
        hash = board_.GetSurroundPatternHash(hash, vtx, color, d);

        if (GammasDict::Get().ProbePattern(hash, gamma)) {
            val *= gamma;
        }
    }

    for (int i = 0; i < Board::GetMaxFeatures(); ++i) {
        if (board_.GetFeatureWrapper(i, vtx, color, hash)) {
            if (GammasDict::Get().ProbeFeature(hash, gamma)) {
                val *= gamma;
            }
        }
    }

    return val;
}

std::vector<float> GameState::GetGammasPolicy(const int color, const float* ownership) const {
    auto num_intersections = GetNumIntersections();
    auto policy = std::vector<float>(num_intersections, 0);

    // imported from Pachi
    constexpr float kMcOwnerGammas[] = {
        0.130817f, 0.67241f, 1.0993f, 1.22413f, 1.18569f, 1.05496f, 0.800636f, 0.406365f};
    if (GammasDict::Get().Valid()) {
        for (int idx = 0; idx < num_intersections; ++idx) {
            auto gval = GetGammaValue(IndexToVertex(idx), color);
            if (ownership) {
                float owner = (ownership[idx] + 1.f) / 2.f;
                int owner_level = std::min(7, static_cast<int>(owner * 8));
                gval *= kMcOwnerGammas[owner_level];
            }
            policy[idx] = std::log(gval);
        }
    }

    return Softmax(policy, 1.f);
}

void GameState::RemoveDeadStrings(std::vector<int>& dead_list) {
    board_.RemoveMarkedStrings(dead_list);
}

float GameState::GetFinalScore(const int color) const {
    auto score_area = std::vector<float>{};
    const auto black_score =
        board_.ComputeScoreArea(score_area, rule_set_, cleanup_owner_, cleanup_region_) -
        GetKomiWithPenalty();
    return color == kBlack ? black_score : -black_score;
}

std::vector<float> GameState::GetScoreArea() const {
    auto score_area = std::vector<float>{};
    board_.ComputeScoreArea(score_area, rule_set_, cleanup_owner_, cleanup_region_);
    return score_area;
}

int GameState::GetVertex(const int x, const int y) const {
    return board_.GetVertex(x, y);
}

int GameState::GetIndex(const int x, const int y) const {
    return board_.GetIndex(x, y);
}

int GameState::GetX(const int vtx) const {
    return board_.GetX(vtx);
}

int GameState::GetY(const int vtx) const {
    return board_.GetY(vtx);
}

int GameState::IndexToVertex(int idx) const {
    return board_.IndexToVertex(idx);
}

int GameState::IndexToVertexIncludingPass(int idx) const {
    return board_.IndexToVertexIncludingPass(idx);
}

int GameState::IndexToRowMajorIndex(int idx) const {
    return board_.IndexToRowMajorIndex(idx);
}

int GameState::VertexToIndex(int vtx) const {
    return board_.VertexToIndex(vtx);
}

int GameState::VertexToIndexIncludingPass(int vtx) const {
    return board_.VertexToIndexIncludingPass(vtx);
}

float GameState::GetPenalty() const {
    return GetPenalty(GetScoringRule());
}

float GameState::GetPenalty(int scoring_rule) const {
    float penalty = 0.f;

    if (scoring_rule == kTerritory) {
        penalty += board_.GetPlayedStones(kBlack);
        penalty -= board_.GetPlayedStones(kWhite);
    }
    if (scoring_rule == kArea) {
        penalty += handicap_;
    }
    if (board_.GetButton() == ButtonState::kPressedByBlack) {
        penalty -= 0.5f;
    } else if (board_.GetButton() == ButtonState::kPressedByWhite) {
        penalty += 0.5f;
    }
    penalty -= rule_set_.GetCapture() * (board_.GetPrisoner(kBlack) - board_.GetPrisoner(kWhite));
    return penalty;
}

float GameState::GetPenaltyOffset(int new_scoring_rule, int old_scoring_rule) const {
    // We call the new penalty is P_n, old penalty P_o, penalty offset
    // is P_s. We want to make 'P_n + P_s = P_o' so we get
    //
    // 1.    P_n + P_s = P_o
    // 2.    P_n + P_s = P_o + P_n - P_n
    // 3.    P_n + P_s = P_n + (P_o - P_n)
    // 4.    P_s = P_o - P_n

    if (new_scoring_rule != old_scoring_rule) {
        return GetPenalty(old_scoring_rule) - GetPenalty(new_scoring_rule);
    }
    return GetPenalty(new_scoring_rule);
}

float GameState::GetKomiWithPenalty() const {
    return GetKomi() + GetPenalty();
}

float GameState::GetKomi() const {
    float komi = static_cast<float>(komi_integer_) + static_cast<float>(komi_half_) * 0.5f;
    if (komi_negative_) {
        komi = -komi;
    }
    return komi;
}

int GameState::GetWinner() const {
    return winner_;
}

int GameState::GetHandicap() const {
    return handicap_;
}

int GameState::GetPrisoner(const int color) const {
    return board_.GetPrisoner(color);
}

int GameState::GetMoveNumber() const {
    return move_number_;
}

int GameState::GetBoardSize() const {
    return board_.GetBoardSize();
}

int GameState::GetNumIntersections() const {
    return board_.GetNumIntersections();
}

int GameState::GetNumVertices() const {
    return board_.GetNumVertices();
}

int GameState::GetToMove() const {
    return board_.GetToMove();
}

int GameState::GetLastMove() const {
    return board_.GetLastMove();
}

int GameState::GetKoMove() const {
    return board_.GetKoMove();
}

int GameState::GetPasses() const {
    return board_.GetPasses();
}

std::uint64_t GameState::GetKoHash() const {
    return board_.GetKoHash();
}

bool GameState::IsButtonAvailable() const {
    return board_.GetButton() == ButtonState::kAvailable;
}

std::uint64_t GameState::GetHash() const {
    return board_.GetHash() ^ komi_hash_ ^ rule_set_.GetHash();
}

std::uint64_t GameState::GetMoveHash(const int vtx, const int color) const {
    return board_.GetMoveHash(vtx, color);
}

int GameState::GetState(const int vtx) const {
    return board_.GetState(vtx);
}

int GameState::GetState(const int x, const int y) const {
    return board_.GetState(x, y);
}

int GameState::GetLiberties(const int vtx) const {
    return board_.GetLiberties(vtx);
}

std::vector<int> GameState::GetAppendMoves(int color) const {
    auto move_list = std::vector<int>{};
    for (const auto& m : append_moves_) {
        if (m.second == color)
            move_list.emplace_back(m.first);
    }
    return move_list;
}

std::shared_ptr<const Board> GameState::GetPastBoard(unsigned int p) const {
    assert(p <= (unsigned)move_number_);
    return game_history_[(unsigned)move_number_ - p];
}

const std::vector<std::shared_ptr<const Board>>& GameState::GetHistory() const {
    return game_history_;
}

std::vector<int> GameState::GetStringList(const int vtx) const {
    return board_.GetStringList(vtx);
}

int GameState::GetScoringRule() const {
    return rule_set_.GetScoring();
}

const RuleSet& GameState::GetRuleSet() const {
    return rule_set_;
}

std::vector<bool> GameState::GetStrictSafeArea() const {
    auto result = std::vector<bool>(GetNumIntersections(), false);
    board_.ComputeSafeArea(result, false);
    return result;
}

std::uint64_t GameState::ComputeSymmetryHash(const int symm) const {
    return board_.ComputeSymmetryHash(board_.GetKoMove(), symm) ^ komi_hash_ ^ rule_set_.GetHash();
}

std::uint64_t GameState::ComputeSymmetryKoHash(const int symm) const {
    return board_.ComputeKoHash(symm);
}

void GameState::SetComment(std::string c) {
    last_comment_ = c;
}

void GameState::RewriteComment(std::string c, size_t i) {
    if (i < comments_.size()) {
        comments_[i] = c;
    }
}

std::string GameState::GetComment(size_t i) const {
    if (i >= comments_.size()) {
        return std::string{};
    }
    return comments_[i];
}

void GameState::PushComment() {
    comments_.emplace_back(last_comment_);
    last_comment_.clear();
}

float GameState::GetWave() const {
    if (GetScoringRule() == kTerritory || rule_set_.HasBoundaryTax() ||
        std::fmod(rule_set_.GetCapture(), 2.f) != 0.f) {
        return 0.f;
    }

    float curr_komi = GetKomiWithPenalty();
    if (GetToMove() == kWhite) {
        curr_komi = 0.f - curr_komi;
    }

    bool is_board_area_even = (GetNumIntersections()) % 2 == 0;

    // Find the difference between the komi viewed from our perspective and
    // the nearest drawable komi below it.
    float komi_floor;
    if (is_board_area_even) {
        komi_floor = std::floor(curr_komi / 2.0f) * 2.0f;
    } else {
        komi_floor = std::floor((curr_komi - 1.0f) / 2.0f) * 2.0f + 1.0f;
    }

    // Cap just in case we have floating point weirdness.
    float delta = curr_komi - komi_floor;
    delta = std::max(delta, 0.f);
    delta = std::min(delta, 2.f);

    // Create the triangle wave based on the difference.
    float wave;
    if (delta < 0.5f) {
        wave = delta;
    } else if (delta < 1.5f) {
        wave = 1.f - delta;
    } else {
        wave = delta - 2.f;
    }
    return wave;
}

bool GameState::IsNeighborColor(const int vtx, const int color) const {
    return board_.IsNeighborColor(vtx, color);
}

bool GameState::IsSeki(const int vtx) const {
    return board_.IsSeki(vtx);
}
