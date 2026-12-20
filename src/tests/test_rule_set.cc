#include <algorithm>
#include <set>
#include <string>
#include <vector>

#include "game/rule_set.h"
#include "game/types.h"
#include "tests/unitest.h"

namespace {

std::set<std::string> ToStrings(const std::vector<RuleSet>& rule_sets) {
    auto out = std::set<std::string>{};
    for (const auto& rule_set : rule_sets) {
        out.insert(rule_set.ToString());
    }
    return out;
}

} // namespace

UNITEST(RuleSet, NamesMatchTheirRuleSets) {
    EXPECT_TRUE(RuleSet::FromName("chinese") == RuleSet{});
    EXPECT_TRUE(RuleSet::FromName("chinese") == RuleSet::FromRuleSet("scoring=area"));
    EXPECT_TRUE(RuleSet::FromName("japanese") ==
                RuleSet::FromRuleSet("scoring=territory,tax=seki"));
    EXPECT_TRUE(RuleSet::FromName("stone-scoring") ==
                RuleSet::FromRuleSet("scoring=area,tax=seki+group"));
    EXPECT_TRUE(RuleSet::FromName("sunjang") ==
                RuleSet::FromRuleSet("scoring=area,tax=seki+boundary"));
    EXPECT_FALSE(RuleSet::FromName("japanese") == RuleSet::FromRuleSet("scoring=territory"));
}

UNITEST(RuleSet, GettersReadTheFields) {
    const auto rule_set = RuleSet::FromRuleSet("tax=group+seki,scoring=territory");

    EXPECT_EQ(rule_set.GetScoring(), kTerritory);
    EXPECT_TRUE(rule_set.HasSekiTax());
    EXPECT_TRUE(rule_set.HasGroupTax());
    EXPECT_FALSE(rule_set.HasBoundaryTax());
}

UNITEST(RuleSet, ToStringWritesTheMatchingName) {
    EXPECT_EQ(RuleSet{}.ToString(), "chinese");
    EXPECT_EQ(RuleSet::FromRuleSet("scoring=territory,tax=seki").ToString(), "japanese");
    EXPECT_EQ(RuleSet::FromRuleSet("tax=group+seki,scoring=area").ToString(), "stone-scoring");
    EXPECT_EQ(RuleSet::FromRuleSet("tax=boundary+seki,scoring=area").ToString(), "sunjang");
}

UNITEST(RuleSet, ToStringWritesTheRuleSetInFixedOrder) {
    EXPECT_EQ(RuleSet::FromRuleSet("scoring=territory").ToString(), "scoring=territory");
    EXPECT_EQ(RuleSet::FromRuleSet("tax=boundary+group,scoring=area").ToString(),
              "scoring=area,tax=group+boundary");
    EXPECT_EQ(RuleSet::FromRuleSet("scoring=territory,tax=group+seki").ToString(),
              "scoring=territory,tax=seki+group");
    EXPECT_EQ(RuleSet::FromRuleSet("tax=boundary+group+seki,scoring=area").ToString(),
              "scoring=area,tax=seki+group+boundary");
}

UNITEST(RuleSet, EveryLegalRuleSetReadsBackFromItsString) {
    const auto rule_sets = RuleSet::Expand("scoring=any,tax=any");

    // 16 combinations, minus the 4 of territory with the boundary tax.
    EXPECT_EQ(rule_sets.size(), std::size_t{12});
    for (const auto& rule_set : rule_sets) {
        EXPECT_TRUE(RuleSet::FromText(rule_set.ToString()) == rule_set);
    }
}

UNITEST(RuleSet, FormatErrorsThrow) {
    for (const auto* text : {"",
                             "scoring",
                             "scoring=area,",
                             "scoring=area,,tax=seki",
                             "foo=1",
                             "scoring=area,scoring=area",
                             "tax=seki",
                             "scoring=",
                             "scoring=both",
                             "scoring=area,tax=",
                             "scoring=area,tax=seki+seki",
                             "scoring=area,tax=seki+",
                             "scoring=area,tax=none",
                             "scoring=area, tax=seki",
                             "scoring= area",
                             "Scoring=area",
                             "scoring=Area",
                             "scoring=area,button=true",
                             "scoring=area,capture=2"}) {
        EXPECT_THROW(RuleSet::FromRuleSet(text));
    }
}

UNITEST(RuleSet, TerritoryWithBoundaryTaxThrows) {
    EXPECT_THROW(RuleSet::FromRuleSet("scoring=territory,tax=boundary"));
    EXPECT_THROW(RuleSet::FromRuleSet("scoring=territory,tax=seki+boundary"));
    EXPECT_NO_THROW(RuleSet::FromRuleSet("scoring=area,tax=boundary"));
    EXPECT_NO_THROW(RuleSet::FromRuleSet("scoring=territory,tax=group"));
}

UNITEST(RuleSet, AnyIsRejectedOutsideExpand) {
    EXPECT_THROW(RuleSet::FromRuleSet("scoring=any"));
    EXPECT_THROW(RuleSet::FromRuleSet("scoring=area,tax=any"));
    EXPECT_THROW(RuleSet::FromText("scoring=any"));
    EXPECT_THROW(RuleSet::FromName("any"));
}

UNITEST(RuleSet, FromNameRejectsUnknownNames) {
    EXPECT_THROW(RuleSet::FromName("Japanese"));
    EXPECT_THROW(RuleSet::FromName("aga"));
    EXPECT_THROW(RuleSet::FromName("scoring=area"));
}

UNITEST(RuleSet, FromTextReadsNamesAndRuleSets) {
    EXPECT_TRUE(RuleSet::FromText("sunjang") == RuleSet::FromName("sunjang"));
    EXPECT_TRUE(RuleSet::FromText("scoring=area,tax=group") ==
                RuleSet::FromRuleSet("scoring=area,tax=group"));
    EXPECT_THROW(RuleSet::FromText("korean"));
}

UNITEST(RuleSet, ExpandScoringAny) {
    EXPECT_TRUE(ToStrings(RuleSet::Expand("scoring=any,tax=seki")) ==
                (std::set<std::string>{"scoring=area,tax=seki", "japanese"}));
}

UNITEST(RuleSet, ExpandTaxAnyGivesEveryCombination) {
    const auto rule_sets = RuleSet::Expand("scoring=area,tax=any");

    EXPECT_EQ(rule_sets.size(), std::size_t{8});
    EXPECT_EQ(ToStrings(rule_sets).size(), std::size_t{8});
    EXPECT_EQ(ToStrings(rule_sets).count("chinese"), std::size_t{1});
}

UNITEST(RuleSet, ExpandSkipsIllegalCombinations) {
    EXPECT_TRUE(ToStrings(RuleSet::Expand("scoring=any,tax=boundary")) ==
                (std::set<std::string>{"scoring=area,tax=boundary"}));
    EXPECT_EQ(RuleSet::Expand("scoring=territory,tax=any").size(), std::size_t{4});
}

UNITEST(RuleSet, ExpandWithoutAnyGivesOneRuleSet) {
    const auto rule_sets = RuleSet::Expand("scoring=territory,tax=seki");

    EXPECT_EQ(rule_sets.size(), std::size_t{1});
    EXPECT_TRUE(rule_sets.front() == RuleSet::FromName("japanese"));
}

UNITEST(RuleSet, ExpandThrowsWhenNothingIsLegal) {
    EXPECT_THROW(RuleSet::Expand("scoring=territory,tax=boundary"));
}

UNITEST(RuleSet, ExpandThrowsOnFormatErrors) {
    EXPECT_THROW(RuleSet::Expand("scoring=any,foo=1"));
    EXPECT_THROW(RuleSet::Expand("tax=any"));
    EXPECT_THROW(RuleSet::Expand("scoring=area,tax=seki+any"));
    EXPECT_THROW(RuleSet::Expand("scoring=area,tax=any+any"));
    EXPECT_THROW(RuleSet::Expand("japanese"));
}

UNITEST(RuleSet, WithScoringAreaKeepsTheTaxes) {
    EXPECT_EQ(RuleSet::FromName("japanese").WithScoring(kArea).ToString(), "scoring=area,tax=seki");
    EXPECT_TRUE(RuleSet::FromRuleSet("scoring=territory,tax=group").WithScoring(kArea) ==
                RuleSet::FromRuleSet("scoring=area,tax=group"));
    EXPECT_THROW(RuleSet::FromName("sunjang").WithScoring(kTerritory));
}

UNITEST(RuleSet, EachRuleSetHasItsOwnHash) {
    auto hashes = std::vector<std::uint64_t>{};
    for (const auto& rule_set : RuleSet::Expand("scoring=any,tax=any")) {
        hashes.emplace_back(rule_set.GetHash());
    }
    std::sort(std::begin(hashes), std::end(hashes));

    EXPECT_TRUE(std::unique(std::begin(hashes), std::end(hashes)) == std::end(hashes));
    EXPECT_EQ(RuleSet::FromRuleSet("tax=group+seki,scoring=area").GetHash(),
              RuleSet::FromName("stone-scoring").GetHash());
}
