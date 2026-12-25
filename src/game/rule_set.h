#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "game/types.h"

// The rules of one game. Only the factories can build a RuleSet, and each of them
// validates it, so every RuleSet in the program is legal.
class RuleSet {
public:
    // The chinese rule, i.e. scoring=area.
    RuleSet() = default;

    // The object to call the factories on.
    static const RuleSet& Get();

    // Each factory throws std::invalid_argument whose message names the problem.
    // The names are chinese, japanese, stone-scoring and sunjang.
    RuleSet FromName(const std::string& name) const;
    // The key=value form, e.g. scoring=territory,tax=seki+group.
    RuleSet FromRuleSet(const std::string& rule_set) const;
    // A name, or else a rule set.
    RuleSet FromText(const std::string& text) const;
    // Expands every "any" into all legal combinations and skips the illegal ones.
    // Throws on a format error, or when no legal combination is left.
    std::vector<RuleSet> Expand(const std::string& pattern) const;

    // Never throws for kArea.
    RuleSet WithScoring(const ScoringRuleType scoring) const;

    ScoringRuleType GetScoring() const;
    bool HasSekiTax() const;
    bool HasGroupTax() const;
    bool HasBoundaryTax() const;
    bool HasButton() const;
    // The points of each captured stone.
    float GetCapture() const;

    // The name if one matches and 'use_rule_name', else the rule set without the keys at
    // their default.
    std::string ToString(const bool use_rule_name) const;
    std::uint64_t GetHash() const;
    bool operator==(const RuleSet& other) const;

private:
    using Taxes = std::array<bool, 3>; // seki, group and boundary

    // Every value a rule set allows for each key: one value each, unless "any" expands it.
    struct Pattern {
        std::vector<ScoringRuleType> scorings;
        std::vector<Taxes> taxes{Taxes{}};
        std::vector<bool> buttons{false};
        int capture_half_points{0};
    };

    // Throws when the combination is illegal.
    RuleSet(const ScoringRuleType scoring,
            const Taxes& taxes,
            const bool button,
            const int capture_half_points);

    void Validate() const;

    std::optional<std::string> FindNamedRuleSet(const std::string& name) const;

    Pattern ParsePattern(const std::string& text, const bool allow_any) const;
    std::vector<ScoringRuleType>
    ParseScoring(const std::string& text, const std::string& value, const bool allow_any) const;
    std::vector<Taxes>
    ParseTaxes(const std::string& text, const std::string& value, const bool allow_any) const;
    std::vector<bool>
    ParseButton(const std::string& text, const std::string& value, const bool allow_any) const;
    int ParseCaptureHalfPoints(const std::string& text, const std::string& value) const;

    std::vector<std::string> Split(const std::string& text, const char delimiter) const;
    std::invalid_argument FormatError(const std::string& text, const std::string& problem) const;
    bool IsFinite(const double value) const;

    ScoringRuleType scoring_{kArea};
    Taxes taxes_{};
    bool button_{false};
    int capture_half_points_{0};
};
