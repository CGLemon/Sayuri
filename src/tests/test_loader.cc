#include <string>
#include <unordered_map>

#include "neural/loader.h"
#include "tests/unitest.h"

namespace {

using NetInfo = std::unordered_map<std::string, std::string>;

} // namespace

UNITEST(Loader, V6NetworkWithoutAVersionKeyThrows) {
    const auto no_encoder = NetInfo{{"Version", "6"}, {"OutputsVersion", "2"}};
    const auto no_outputs = NetInfo{{"Version", "6"}, {"EncoderVersion", "3"}};

    EXPECT_THROW(ReadNetworkVersions(no_encoder));
    EXPECT_THROW(ReadNetworkVersions(no_outputs));
}

UNITEST(Loader, V6NetworkReadsBothVersions) {
    const auto info = NetInfo{{"Version", "6"}, {"EncoderVersion", "2"}, {"OutputsVersion", "1"}};
    const auto versions = ReadNetworkVersions(info);

    EXPECT_EQ(versions.network, 6);
    EXPECT_EQ(versions.encoder, 2);
    EXPECT_EQ(versions.outputs, 1);
}

UNITEST(Loader, V6NetworkReadsOutputsThree) {
    const auto info = NetInfo{{"Version", "6"}, {"EncoderVersion", "3"}, {"OutputsVersion", "3"}};

    EXPECT_EQ(ReadNetworkVersions(info).outputs, 3);
}

UNITEST(Loader, OlderNetworksDeriveTheVersions) {
    const auto v5 = ReadNetworkVersions(NetInfo{{"Version", "5"}});
    const auto v3 = ReadNetworkVersions(NetInfo{{"Version", "3"}});
    const auto v2 = ReadNetworkVersions(NetInfo{{"Version", "2"}});
    const auto no_version = ReadNetworkVersions(NetInfo{});

    EXPECT_EQ(v5.encoder, 2);
    EXPECT_EQ(v5.outputs, 2);
    EXPECT_EQ(v3.encoder, 2);
    EXPECT_EQ(v3.outputs, 2);
    EXPECT_EQ(v2.encoder, 1);
    EXPECT_EQ(v2.outputs, 1);
    EXPECT_EQ(no_version.network, 1);
    EXPECT_EQ(no_version.encoder, 1);
    EXPECT_EQ(no_version.outputs, 1);
}

UNITEST(Loader, UnsupportedVersionsThrow) {
    const auto v7 = NetInfo{{"Version", "7"}};
    const auto encoder_4 =
        NetInfo{{"Version", "6"}, {"EncoderVersion", "4"}, {"OutputsVersion", "2"}};
    const auto outputs_4 =
        NetInfo{{"Version", "6"}, {"EncoderVersion", "3"}, {"OutputsVersion", "4"}};

    EXPECT_THROW(ReadNetworkVersions(v7));
    EXPECT_THROW(ReadNetworkVersions(encoder_4));
    EXPECT_THROW(ReadNetworkVersions(outputs_4));
}
