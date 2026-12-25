#include <string>

#include "game/game_state.h"
#include "game/rule_set.h"
#include "game/sgf.h"
#include "tests/unitest.h"

namespace {

std::string WrittenRule(const std::string& rule_set, const bool use_rule_name) {
    GameState state;
    state.Reset(9, 0.f, RuleSet::Get().FromText(rule_set));
    const auto sgf = Sgf::Get().ToString(state, use_rule_name);
    const auto begin = sgf.find("RU[") + 3;
    return sgf.substr(begin, sgf.find(']', begin) - begin);
}

} // namespace

UNITEST(Sgf, ToStringWritesTheRuleSetByDefault) {
    GameState state;
    state.Reset(9, 0.f, RuleSet::Get().FromName("japanese"));

    EXPECT_NE(Sgf::Get().ToString(state).find("RU[scoring=territory,tax=seki]"), std::string::npos);
}

UNITEST(Sgf, ToStringWritesTheRuleNameOnRequest) {
    EXPECT_EQ(WrittenRule("scoring=territory,tax=seki", false), "scoring=territory,tax=seki");
    EXPECT_EQ(WrittenRule("scoring=territory,tax=seki", true), "japanese");
    EXPECT_EQ(WrittenRule("scoring=area,tax=group", true), "scoring=area,tax=group");
}
