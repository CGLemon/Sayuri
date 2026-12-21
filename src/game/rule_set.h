#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "game/types.h"

// The rules of one game. Only the factories can build a RuleSet, and each of them
// validates it, so every RuleSet in the program is legal.
class RuleSet {
public:
    // The chinese rule, i.e. scoring=area.
    RuleSet() = default;

    // Each factory throws std::invalid_argument whose message names the problem.
    // The names are chinese, japanese, stone-scoring and sunjang.
    static RuleSet FromName(const std::string& name);
    // The key=value form, e.g. scoring=territory,tax=seki+group.
    static RuleSet FromRuleSet(const std::string& rule_set);
    // A name, or else a rule set.
    static RuleSet FromText(const std::string& text);
    // Expands every "any" into all legal combinations and skips the illegal ones.
    // Throws on a format error, or when no legal combination is left.
    static std::vector<RuleSet> Expand(const std::string& pattern);

    // Never throws for kArea.
    RuleSet WithScoring(const ScoringRuleType scoring) const;

    ScoringRuleType GetScoring() const;
    bool HasSekiTax() const;
    bool HasGroupTax() const;
    bool HasBoundaryTax() const;
    bool HasButton() const;
    // The points of each captured stone.
    float GetCapture() const;

    // The name if one matches, else the rule set without the keys at their default.
    std::string ToString() const;
    std::uint64_t GetHash() const;
    bool operator==(const RuleSet& other) const;

private:
    // Throws when the combination is illegal.
    RuleSet(const ScoringRuleType scoring,
            const std::array<bool, 3>& taxes,
            const bool button,
            const int capture_half_points);

    void Validate() const;

    ScoringRuleType scoring_{kArea};
    std::array<bool, 3> taxes_{}; // seki, group and boundary
    bool button_{false};
    int capture_half_points_{0};
};
