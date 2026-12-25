#include "game/rule_set.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include "game/zobrist.h"

struct NamedRuleSet {
    std::string name;
    std::string rule_set;
};

const std::array<NamedRuleSet, 4> kNamedRuleSets = {{
    {"chinese", "scoring=area"},
    {"japanese", "scoring=territory,tax=seki"},
    {"stone-scoring", "scoring=area,tax=seki+group"},
    {"sunjang", "scoring=area,tax=seki+boundary"},
}};

// Indexed by ScoringRuleType.
const std::array<std::string, 2> kScoringNames = {"area", "territory"};

const std::array<std::string, 3> kTaxNames = {"seki", "group", "boundary"};
constexpr std::size_t kSekiTax = 0;
constexpr std::size_t kGroupTax = 1;
constexpr std::size_t kBoundaryTax = 2;

// The build's -ffast-math folds std::isfinite() and NaN comparisons away, so test the
// exponent bits.
bool RuleSet::IsFinite(const double value) const {
    auto bits = std::uint64_t{0};
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7ff0000000000000u) != 0x7ff0000000000000u;
}

std::optional<std::string> RuleSet::FindNamedRuleSet(const std::string& name) const {
    for (const auto& named : kNamedRuleSets) {
        if (name == named.name) {
            return named.rule_set;
        }
    }
    return std::nullopt;
}

std::vector<std::string> RuleSet::Split(const std::string& text, const char delimiter) const {
    auto out = std::vector<std::string>{};
    auto begin = std::size_t{0};
    while (true) {
        const auto end = text.find(delimiter, begin);
        out.emplace_back(text.substr(begin, end - begin));
        if (end == std::string::npos) {
            return out;
        }
        begin = end + 1;
    }
}

std::invalid_argument RuleSet::FormatError(const std::string& text,
                                           const std::string& problem) const {
    return std::invalid_argument(problem + " in the rule set '" + text + "'");
}

std::vector<ScoringRuleType> RuleSet::ParseScoring(const std::string& text,
                                                   const std::string& value,
                                                   const bool allow_any) const {
    for (std::size_t i = 0; i < std::size(kScoringNames); ++i) {
        if (value == kScoringNames[i]) {
            return {static_cast<ScoringRuleType>(i)};
        }
    }
    if (allow_any && value == "any") {
        return {kArea, kTerritory};
    }
    throw FormatError(text, "unknown scoring '" + value + "'");
}

std::vector<RuleSet::Taxes>
RuleSet::ParseTaxes(const std::string& text, const std::string& value, const bool allow_any) const {
    static_assert(std::tuple_size_v<Taxes> == std::size(kTaxNames));

    if (allow_any && value == "any") {
        auto out = std::vector<Taxes>{};
        for (unsigned bits = 0; bits < (1u << std::size(kTaxNames)); ++bits) {
            auto taxes = Taxes{};
            for (std::size_t i = 0; i < taxes.size(); ++i) {
                taxes[i] = (bits >> i) & 1u;
            }
            out.emplace_back(taxes);
        }
        return out;
    }
    auto taxes = Taxes{};
    for (const auto& name : Split(value, '+')) {
        const auto it = std::find(std::begin(kTaxNames), std::end(kTaxNames), name);
        if (it == std::end(kTaxNames)) {
            throw FormatError(text, "unknown tax '" + name + "'");
        }
        auto& tax = taxes[std::distance(std::begin(kTaxNames), it)];
        if (tax) {
            throw FormatError(text, "duplicate tax '" + name + "'");
        }
        tax = true;
    }
    return {taxes};
}

std::vector<bool> RuleSet::ParseButton(const std::string& text,
                                       const std::string& value,
                                       const bool allow_any) const {
    if (value == "true") {
        return {true};
    }
    if (value == "false") {
        return {false};
    }
    if (allow_any && value == "any") {
        return {false, true};
    }
    throw FormatError(text, "unknown button '" + value + "'");
}

int RuleSet::ParseCaptureHalfPoints(const std::string& text, const std::string& value) const {
    auto pos = std::size_t{0};
    auto capture = 0.0;
    try {
        capture = std::stod(value, &pos);
    } catch (const std::logic_error&) {
    }
    if (pos != value.size() || std::isspace(static_cast<unsigned char>(value.front()))) {
        throw FormatError(text, "the capture '" + value + "' is not a number");
    }
    if (!IsFinite(capture) || capture < 0.0 || capture > 2.0 ||
        std::floor(capture * 2.0) != capture * 2.0) {
        throw FormatError(text, "the capture must be 0, 0.5, 1, 1.5 or 2");
    }
    return static_cast<int>(capture * 2.0);
}

RuleSet::Pattern RuleSet::ParsePattern(const std::string& text, const bool allow_any) const {
    if (text.empty()) {
        throw std::invalid_argument("the rule set is empty");
    }
    auto pattern = Pattern{};
    auto keys = std::set<std::string>{};

    for (const auto& field : Split(text, ',')) {
        const auto equal = field.find('=');
        if (equal == std::string::npos) {
            throw FormatError(text, "the field '" + field + "' has no '='");
        }
        const auto key = field.substr(0, equal);
        const auto value = field.substr(equal + 1);
        if (value.empty()) {
            throw FormatError(text, "the key '" + key + "' has no value");
        }
        if (!keys.insert(key).second) {
            throw FormatError(text, "duplicate key '" + key + "'");
        }

        if (key == "scoring") {
            pattern.scorings = ParseScoring(text, value, allow_any);
        } else if (key == "tax") {
            pattern.taxes = ParseTaxes(text, value, allow_any);
        } else if (key == "button") {
            pattern.buttons = ParseButton(text, value, allow_any);
        } else if (key == "capture") {
            pattern.capture_half_points = ParseCaptureHalfPoints(text, value);
        } else {
            throw FormatError(text, "unknown key '" + key + "'");
        }
    }
    if (pattern.scorings.empty()) {
        throw FormatError(text, "missing the key 'scoring'");
    }
    return pattern;
}

RuleSet::RuleSet(const ScoringRuleType scoring,
                 const Taxes& taxes,
                 const bool button,
                 const int capture_half_points)
    : scoring_(scoring), taxes_(taxes), button_(button), capture_half_points_(capture_half_points) {
    Validate();
}

const RuleSet& RuleSet::Get() {
    static const RuleSet rule_set;
    return rule_set;
}

RuleSet RuleSet::FromName(const std::string& name) const {
    if (const auto rule_set = FindNamedRuleSet(name)) {
        return FromRuleSet(*rule_set);
    }
    throw std::invalid_argument("unknown rule name '" + name + "'");
}

RuleSet RuleSet::FromRuleSet(const std::string& rule_set) const {
    const auto pattern = ParsePattern(rule_set, false);
    return RuleSet(pattern.scorings.front(),
                   pattern.taxes.front(),
                   pattern.buttons.front(),
                   pattern.capture_half_points);
}

RuleSet RuleSet::FromText(const std::string& text) const {
    if (const auto rule_set = FindNamedRuleSet(text)) {
        return FromRuleSet(*rule_set);
    }
    return FromRuleSet(text);
}

std::vector<RuleSet> RuleSet::Expand(const std::string& pattern) const {
    const auto parsed = ParsePattern(pattern, true);
    auto out = std::vector<RuleSet>{};

    for (const auto scoring : parsed.scorings) {
        for (const auto taxes : parsed.taxes) {
            for (const auto button : parsed.buttons) {
                try {
                    out.emplace_back(RuleSet(scoring, taxes, button, parsed.capture_half_points));
                } catch (const std::invalid_argument&) {
                }
            }
        }
    }
    if (out.empty()) {
        throw std::invalid_argument("no legal rule set in '" + pattern + "'");
    }
    return out;
}

RuleSet RuleSet::WithScoring(const ScoringRuleType scoring) const {
    auto out = *this;
    out.scoring_ = scoring;
    out.Validate();
    return out;
}

ScoringRuleType RuleSet::GetScoring() const {
    return scoring_;
}

bool RuleSet::HasSekiTax() const {
    return taxes_[kSekiTax];
}

bool RuleSet::HasGroupTax() const {
    return taxes_[kGroupTax];
}

bool RuleSet::HasBoundaryTax() const {
    return taxes_[kBoundaryTax];
}

bool RuleSet::HasButton() const {
    return button_;
}

float RuleSet::GetCapture() const {
    return capture_half_points_ * 0.5f;
}

std::string RuleSet::ToString(const bool use_rule_name) const {
    if (use_rule_name) {
        for (const auto& named : kNamedRuleSets) {
            if (*this == FromRuleSet(named.rule_set)) {
                return named.name;
            }
        }
    }
    auto out = "scoring=" + kScoringNames[scoring_];
    auto separator = std::string{",tax="};
    for (std::size_t i = 0; i < taxes_.size(); ++i) {
        if (taxes_[i]) {
            out += separator;
            out += kTaxNames[i];
            separator = "+";
        }
    }
    if (button_) {
        out += ",button=true";
    }
    if (capture_half_points_ != 0) {
        auto capture = std::ostringstream{};
        capture << GetCapture();
        out += ",capture=" + capture.str();
    }
    return out;
}

std::uint64_t RuleSet::GetHash() const {
    auto hash = Zobrist::KScoringRule[scoring_];
    for (std::size_t i = 0; i < taxes_.size(); ++i) {
        if (taxes_[i]) {
            hash ^= Zobrist::kTax[i];
        }
    }
    if (button_) {
        hash ^= Zobrist::kButtonRule;
    }
    // By value, not as a table index, so a higher cap needs no larger table.
    hash ^= Zobrist::kCapture * static_cast<std::uint64_t>(capture_half_points_);
    return hash;
}

bool RuleSet::operator==(const RuleSet& other) const {
    return scoring_ == other.scoring_ && taxes_ == other.taxes_ && button_ == other.button_ &&
           capture_half_points_ == other.capture_half_points_;
}

void RuleSet::Validate() const {
    if (scoring_ == kTerritory && HasBoundaryTax()) {
        throw std::invalid_argument("scoring=territory cannot take the boundary tax");
    }
    if (scoring_ == kTerritory && button_) {
        throw std::invalid_argument("scoring=territory cannot take the button");
    }
}
