#include "game/rule_set.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <sstream>
#include <stdexcept>

#include "game/zobrist.h"

namespace {

struct NamedRuleSet {
    const char* name;
    const char* rule_set;
};

constexpr NamedRuleSet kNamedRuleSets[] = {
    {"chinese", "scoring=area"},
    {"japanese", "scoring=territory,tax=seki"},
    {"stone-scoring", "scoring=area,tax=seki+group"},
    {"sunjang", "scoring=area,tax=seki+boundary"},
};

// Indexed by ScoringRuleType.
constexpr const char* kScoringNames[] = {"area", "territory"};

constexpr const char* kTaxNames[] = {"seki", "group", "boundary"};
constexpr std::size_t kSekiTax = 0;
constexpr std::size_t kGroupTax = 1;
constexpr std::size_t kBoundaryTax = 2;

using Taxes = std::array<bool, std::size(kTaxNames)>;

// Every value a rule set allows for each key: one value each, unless "any" expands it.
struct Pattern {
    std::vector<ScoringRuleType> scorings;
    std::vector<Taxes> taxes{Taxes{}};
    std::vector<bool> buttons{false};
    float capture{0.f};
};

// The build's -ffast-math folds std::isfinite() and NaN comparisons away, so test the
// exponent bits.
bool IsFinite(const float value) {
    auto bits = std::uint32_t{0};
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

const char* FindNamedRuleSet(const std::string& name) {
    for (const auto& named : kNamedRuleSets) {
        if (name == named.name) {
            return named.rule_set;
        }
    }
    return nullptr;
}

std::vector<std::string> Split(const std::string& text, const char delimiter) {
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

std::invalid_argument FormatError(const std::string& text, const std::string& problem) {
    return std::invalid_argument(problem + " in the rule set '" + text + "'");
}

std::vector<ScoringRuleType>
ParseScoring(const std::string& text, const std::string& value, const bool allow_any) {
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

std::vector<Taxes>
ParseTaxes(const std::string& text, const std::string& value, const bool allow_any) {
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

std::vector<bool>
ParseButton(const std::string& text, const std::string& value, const bool allow_any) {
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

float ParseCapture(const std::string& text, const std::string& value) {
    const auto error = FormatError(text, "the capture '" + value + "' is not a number");
    if (std::isspace(static_cast<unsigned char>(value.front()))) {
        throw error;
    }
    try {
        auto pos = std::size_t{0};
        const auto capture = std::stod(value, &pos);
        if (pos == value.size()) {
            return static_cast<float>(capture);
        }
    } catch (const std::logic_error&) {
    }
    throw error;
}

Pattern ParsePattern(const std::string& text, const bool allow_any) {
    if (text.empty()) {
        throw std::invalid_argument("the rule set is empty");
    }
    auto pattern = Pattern{};
    auto has_tax = false;
    auto has_button = false;
    auto has_capture = false;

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

        if (key == "scoring") {
            if (!pattern.scorings.empty()) {
                throw FormatError(text, "duplicate key 'scoring'");
            }
            pattern.scorings = ParseScoring(text, value, allow_any);
        } else if (key == "tax") {
            if (has_tax) {
                throw FormatError(text, "duplicate key 'tax'");
            }
            has_tax = true;
            pattern.taxes = ParseTaxes(text, value, allow_any);
        } else if (key == "button") {
            if (has_button) {
                throw FormatError(text, "duplicate key 'button'");
            }
            has_button = true;
            pattern.buttons = ParseButton(text, value, allow_any);
        } else if (key == "capture") {
            if (has_capture) {
                throw FormatError(text, "duplicate key 'capture'");
            }
            has_capture = true;
            pattern.capture = ParseCapture(text, value);
        } else {
            throw FormatError(text, "unknown key '" + key + "'");
        }
    }
    if (pattern.scorings.empty()) {
        throw FormatError(text, "missing the key 'scoring'");
    }
    return pattern;
}

} // namespace

RuleSet::RuleSet(const ScoringRuleType scoring,
                 const std::array<bool, 3>& taxes,
                 const bool button,
                 const float capture)
    : scoring_(scoring), taxes_(taxes), button_(button), capture_(capture) {
    Validate();
}

RuleSet RuleSet::FromName(const std::string& name) {
    if (const auto* rule_set = FindNamedRuleSet(name)) {
        return FromRuleSet(rule_set);
    }
    throw std::invalid_argument("unknown rule name '" + name + "'");
}

RuleSet RuleSet::FromRuleSet(const std::string& rule_set) {
    const auto pattern = ParsePattern(rule_set, false);
    return RuleSet(
        pattern.scorings.front(), pattern.taxes.front(), pattern.buttons.front(), pattern.capture);
}

RuleSet RuleSet::FromText(const std::string& text) {
    if (const auto* rule_set = FindNamedRuleSet(text)) {
        return FromRuleSet(rule_set);
    }
    return FromRuleSet(text);
}

std::vector<RuleSet> RuleSet::Expand(const std::string& pattern) {
    const auto parsed = ParsePattern(pattern, true);
    auto out = std::vector<RuleSet>{};

    for (const auto scoring : parsed.scorings) {
        for (const auto taxes : parsed.taxes) {
            for (const auto button : parsed.buttons) {
                try {
                    out.emplace_back(RuleSet(scoring, taxes, button, parsed.capture));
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
    return capture_;
}

std::string RuleSet::ToString() const {
    for (const auto& named : kNamedRuleSets) {
        if (*this == FromRuleSet(named.rule_set)) {
            return named.name;
        }
    }
    auto out = std::string{"scoring="} + kScoringNames[scoring_];
    const auto* separator = ",tax=";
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
    if (capture_ != 0.f) {
        auto capture = std::ostringstream{};
        capture << capture_;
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
    hash ^= Zobrist::kCapture * static_cast<std::uint64_t>(capture_ * 2.f);
    return hash;
}

bool RuleSet::operator==(const RuleSet& other) const {
    return scoring_ == other.scoring_ && taxes_ == other.taxes_ && button_ == other.button_ &&
           capture_ == other.capture_;
}

void RuleSet::Validate() const {
    if (scoring_ == kTerritory && HasBoundaryTax()) {
        throw std::invalid_argument("scoring=territory cannot take the boundary tax");
    }
    if (scoring_ == kTerritory && button_) {
        throw std::invalid_argument("scoring=territory cannot take the button");
    }
    if (!IsFinite(capture_) || capture_ < 0.f || capture_ > 2.f ||
        std::floor(capture_ * 2.f) != capture_ * 2.f) {
        throw std::invalid_argument("the capture must be 0, 0.5, 1, 1.5 or 2");
    }
}
