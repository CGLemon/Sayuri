#include <filesystem>
#include <fstream>
#include <string>

#include "game/game_state.h"
#include "game/rule_set.h"
#include "game/sgf.h"
#include "game/types.h"
#include "tests/unitest.h"

namespace {

std::string WrittenRule(const std::string& rule_set, const bool use_rule_name) {
    GameState state;
    state.Reset(9, 0.f, RuleSet::Get().FromText(rule_set));
    const auto sgf = Sgf::Get().ToString(state, use_rule_name);
    const auto begin = sgf.find("RU[") + 3;
    return sgf.substr(begin, sgf.find(']', begin) - begin);
}

std::string SgfWithRule(const std::string& ru_property) {
    return "(;GM[1]FF[4]SZ[9]KM[6]" + ru_property + ";B[ee];W[tt])";
}

std::string RuleFromString(const std::string& ru_property) {
    return Sgf::Get().FromString(SgfWithRule(ru_property), 9999).GetRuleSet().ToString(false);
}

GameState StateFromFile(const std::string& ru_property) {
    const auto filename =
        (std::filesystem::temp_directory_path() / "sayuri_test_rule.sgf").string();
    std::ofstream{filename} << SgfWithRule(ru_property);
    const auto state = Sgf::Get().FromFile(filename, 9999);
    std::filesystem::remove(filename);
    return state;
}

std::string RuleFromFile(const std::string& ru_property) {
    return StateFromFile(ru_property).GetRuleSet().ToString(false);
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

UNITEST(Sgf, FromStringTakesTheRuleOfRu) {
    EXPECT_EQ(RuleFromString("RU[scoring=territory,tax=seki]"), "scoring=territory,tax=seki");
    EXPECT_EQ(RuleFromString("RU[japanese]"), "scoring=territory,tax=seki");
}

UNITEST(Sgf, FromStringIgnoresTheCaseOfRu) {
    EXPECT_EQ(RuleFromString("RU[Japanese]"), "scoring=territory,tax=seki");
    EXPECT_EQ(RuleFromString("RU[CHINESE]"), "scoring=area");
    EXPECT_EQ(RuleFromString("RU[Scoring=Territory,Tax=Seki]"), "scoring=territory,tax=seki");
}

UNITEST(Sgf, FromStringTakesTheChineseRuleWithoutAReadableRu) {
    EXPECT_EQ(RuleFromString(""), "scoring=area");
    EXPECT_EQ(RuleFromString("RU[Korean]"), "scoring=area");
}

UNITEST(Sgf, FromStringPressesTheButtonOnAPass) {
    const auto state = Sgf::Get().FromString(SgfWithRule("RU[scoring=area,button=true]"), 9999);

    EXPECT_TRUE(state.GetPastBoard(1)->GetButton() == ButtonState::kAvailable);
    EXPECT_TRUE(state.GetPastBoard(0)->GetButton() == ButtonState::kPressedByWhite);
}

UNITEST(Sgf, FromFileReadsRuLikeFromString) {
    EXPECT_EQ(RuleFromFile("RU[scoring=territory,tax=seki]"), "scoring=territory,tax=seki");
    EXPECT_EQ(RuleFromFile("RU[Japanese]"), "scoring=territory,tax=seki");
    EXPECT_EQ(RuleFromFile("RU[CHINESE]"), "scoring=area");
    EXPECT_EQ(RuleFromFile("RU[Scoring=Territory,Tax=Seki]"), "scoring=territory,tax=seki");
    EXPECT_EQ(RuleFromFile(""), "scoring=area");
    EXPECT_EQ(RuleFromFile("RU[Korean]"), "scoring=area");
}

UNITEST(Sgf, FromFilePressesTheButtonOnAPass) {
    const auto state = StateFromFile("RU[scoring=area,button=true]");

    EXPECT_TRUE(state.GetPastBoard(1)->GetButton() == ButtonState::kAvailable);
    EXPECT_TRUE(state.GetPastBoard(0)->GetButton() == ButtonState::kPressedByWhite);
}
