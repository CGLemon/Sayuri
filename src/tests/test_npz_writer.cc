#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "tests/unitest.h"
#include "utils/npz_writer.h"

#ifdef USE_ZLIB
#include "zlib.h"
#endif

namespace {

struct ZipEntry {
    int method{-1};
    std::uint32_t crc{0};
    std::string data; // uncompressed
};

std::uint32_t ReadLe(const std::string& buf, std::size_t pos, int bytes) {
    if (pos + bytes > buf.size()) {
        throw std::runtime_error{"read past the end of the archive"};
    }
    auto value = std::uint32_t{0};
    for (int i = bytes - 1; i >= 0; --i) {
        value = (value << 8) | static_cast<unsigned char>(buf[pos + i]);
    }
    return value;
}

std::string Inflate(const std::string& compressed, std::size_t size) {
#ifdef USE_ZLIB
    auto out = std::string(size, '\0');
    auto stream = z_stream{};
    if (inflateInit2(&stream, -MAX_WBITS) != Z_OK) {
        throw std::runtime_error{"inflateInit2 failed"};
    }
    stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(compressed.data()));
    stream.avail_in = compressed.size();
    stream.next_out = reinterpret_cast<Bytef*>(out.data());
    stream.avail_out = out.size();
    const auto ret = inflate(&stream, Z_FINISH);
    inflateEnd(&stream);
    if (ret != Z_STREAM_END) {
        throw std::runtime_error{"inflate failed"};
    }
    return out;
#else
    (void)compressed;
    (void)size;
    throw std::runtime_error{"deflate entry in a build without zlib"};
#endif
}

// Follows the central directory to each local header, as a zip reader does.
std::map<std::string, ZipEntry> ReadZip(const std::string& filename) {
    auto file = std::ifstream{filename, std::ios::binary};
    const auto buf = std::string{std::istreambuf_iterator<char>(file), {}};

    // Without an archive comment the end record is the last 22 bytes.
    if (buf.size() < 22 || ReadLe(buf, buf.size() - 22, 4) != 0x06054b50) {
        throw std::runtime_error{"no end of central directory record"};
    }
    const auto eocd = buf.size() - 22;
    const auto num_entries = ReadLe(buf, eocd + 10, 2);
    auto pos = std::size_t{ReadLe(buf, eocd + 16, 4)};

    auto entries = std::map<std::string, ZipEntry>{};
    for (std::uint32_t i = 0; i < num_entries; ++i) {
        if (ReadLe(buf, pos, 4) != 0x02014b50) {
            throw std::runtime_error{"bad central directory header"};
        }
        auto entry = ZipEntry{};
        entry.method = ReadLe(buf, pos + 10, 2);
        entry.crc = ReadLe(buf, pos + 16, 4);
        const auto compressed_size = ReadLe(buf, pos + 20, 4);
        const auto size = ReadLe(buf, pos + 24, 4);
        const auto name_len = ReadLe(buf, pos + 28, 2);
        const auto extra_len = ReadLe(buf, pos + 30, 2);
        const auto comment_len = ReadLe(buf, pos + 32, 2);
        const auto local = ReadLe(buf, pos + 42, 4);
        const auto name = buf.substr(pos + 46, name_len);
        pos += 46 + name_len + extra_len + comment_len;

        if (ReadLe(buf, local, 4) != 0x04034b50 || ReadLe(buf, local + 18, 4) != compressed_size ||
            buf.substr(local + 30, ReadLe(buf, local + 26, 2)) != name) {
            throw std::runtime_error{"local header does not match the central directory"};
        }
        const auto data_pos = local + 30 + ReadLe(buf, local + 26, 2) + ReadLe(buf, local + 28, 2);
        const auto raw = buf.substr(data_pos, compressed_size);
        entry.data = entry.method == 8 ? Inflate(raw, size) : raw;
        entries[name] = entry;
    }
    return entries;
}

std::string TempNpzPath(const std::string& name) {
    return (std::filesystem::temp_directory_path() / ("sayuri_test_" + name + ".npz")).string();
}

// The expected bytes follow the npy 1.0 format: magic, version, header length,
// then the header dict padded with spaces to a multiple of 64 bytes.
std::string NpyBytes(const std::string& dict, int padding, const std::string& data) {
    const auto header_len = static_cast<int>(dict.size()) + padding + 1;
    auto out = std::string{"\x93NUMPY\x01\x00", 8};
    out += static_cast<char>(header_len & 0xff);
    out += static_cast<char>(header_len >> 8);
    return out + dict + std::string(padding, ' ') + "\n" + data;
}

} // namespace

UNITEST(NpzWriter, SavedEntryIsNpyArray) {
    const auto filename = TempNpzPath("int8");
    auto writer = NpzWriter{};
    writer.Add<std::int8_t>("a", {3}, {1, -1, 0});
    EXPECT_TRUE(writer.Save(filename));

    const auto entries = ReadZip(filename);
    std::filesystem::remove(filename);
    EXPECT_EQ(entries.size(), 1u);
    EXPECT_EQ(entries.at("a.npy").data,
              NpyBytes("{'descr': '|i1', 'fortran_order': False, 'shape': (3,), }",
                       60,
                       std::string{"\x01\xff\x00", 3}));
}

UNITEST(NpzWriter, CrcMatchesKnownValue) {
    const auto filename = TempNpzPath("crc");
    auto writer = NpzWriter{};
    writer.Add<std::int8_t>("a", {3}, {1, -1, 0});
    EXPECT_TRUE(writer.Save(filename));

    const auto entries = ReadZip(filename);
    std::filesystem::remove(filename);
    // Computed by zlib.crc32 of Python on the npy bytes above.
    EXPECT_EQ(entries.at("a.npy").crc, 0x560c5f84u);
}

UNITEST(NpzWriter, HeaderDescribesTypeAndShape) {
    const auto filename = TempNpzPath("types");
    auto writer = NpzWriter{};
    writer.Add<float>("f", {2, 3}, {1.0f, -2.5f, 0.0f, 0.5f, 3.0f, -1.0f});
    writer.Add<std::int32_t>("v", {}, {2});
    writer.Add<std::uint8_t>("u", {2}, {0, 255});
    EXPECT_TRUE(writer.Save(filename));

    const auto entries = ReadZip(filename);
    std::filesystem::remove(filename);
    EXPECT_EQ(entries.size(), 3u);
    EXPECT_EQ(entries.at("f.npy").data,
              NpyBytes("{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }",
                       58,
                       std::string{"\x00\x00\x80\x3f\x00\x00\x20\xc0\x00\x00\x00\x00"
                                   "\x00\x00\x00\x3f\x00\x00\x40\x40\x00\x00\x80\xbf",
                                   24}));
    EXPECT_EQ(entries.at("v.npy").data,
              NpyBytes("{'descr': '<i4', 'fortran_order': False, 'shape': (), }",
                       62,
                       std::string{"\x02\x00\x00\x00", 4}));
    EXPECT_EQ(entries.at("u.npy").data,
              NpyBytes("{'descr': '|u1', 'fortran_order': False, 'shape': (2,), }",
                       60,
                       std::string{"\x00\xff", 2}));
}

UNITEST(NpzWriter, DeflatesOnlyWithZlib) {
    const auto filename = TempNpzPath("method");
    auto writer = NpzWriter{};
    writer.Add<float>("zeros", {1000}, std::vector<float>(1000, 0.0f));
    EXPECT_TRUE(writer.Save(filename));

    const auto entries = ReadZip(filename);
    std::filesystem::remove(filename);
    const auto& entry = entries.at("zeros.npy");
#ifdef USE_ZLIB
    EXPECT_EQ(entry.method, 8);
#else
    EXPECT_EQ(entry.method, 0);
#endif
    EXPECT_EQ(entry.data.substr(entry.data.size() - 4000), std::string(4000, '\0'));
}
