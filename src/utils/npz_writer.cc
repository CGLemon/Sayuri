#include "utils/npz_writer.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <numeric>
#include <type_traits>
#include <utility>

#ifdef USE_ZLIB
#include "zlib.h"
#endif

namespace {

constexpr std::uint32_t kStored = 0;
constexpr std::uint32_t kDeflated = 8;

template <typename T> const char* NpyDescr();
template <> const char* NpyDescr<std::int8_t>() {
    return "|i1";
}
template <> const char* NpyDescr<std::uint8_t>() {
    return "|u1";
}
template <> const char* NpyDescr<std::int32_t>() {
    return "<i4";
}
template <> const char* NpyDescr<float>() {
    return "<f4";
}

void PutLe(std::string& out, const std::uint32_t value, const int bytes) {
    for (int i = 0; i < bytes; ++i) {
        out += static_cast<char>((value >> (8 * i)) & 0xff);
    }
}

template <typename T> void PutValueLe(std::string& out, const T value) {
    using Bits = std::conditional_t<sizeof(T) == 1, std::uint8_t, std::uint32_t>;
    static_assert(sizeof(T) == sizeof(Bits));
    auto bits = Bits{};
    std::memcpy(&bits, &value, sizeof(T));
    PutLe(out, bits, sizeof(T));
}

std::uint32_t Crc32(const std::string& data) {
    auto crc = 0xffffffffu;
    for (const auto c : data) {
        crc ^= static_cast<unsigned char>(c);
        for (int k = 0; k < 8; ++k) {
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

// Returns the zip compression method and the bytes to store.
std::pair<std::uint32_t, std::string> Compress(const std::string& data) {
#ifdef USE_ZLIB
    auto stream = z_stream{};
    // Negative window bits give raw deflate, without the zlib wrapper zip does not use.
    if (deflateInit2(&stream, Z_BEST_COMPRESSION, Z_DEFLATED, -MAX_WBITS, 8, Z_DEFAULT_STRATEGY) ==
        Z_OK) {
        auto out = std::string(deflateBound(&stream, data.size()), '\0');
        stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(data.data()));
        stream.avail_in = data.size();
        stream.next_out = reinterpret_cast<Bytef*>(out.data());
        stream.avail_out = out.size();
        const auto ret = deflate(&stream, Z_FINISH);
        out.resize(stream.total_out);
        deflateEnd(&stream);
        if (ret == Z_STREAM_END) {
            return {kDeflated, std::move(out)};
        }
    }
#endif
    return {kStored, data};
}

std::string ShapeTuple(const std::vector<std::size_t>& shape) {
    auto out = std::string{"("};
    for (std::size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            out += ", ";
        }
        out += std::to_string(shape[i]);
    }
    if (shape.size() == 1) {
        out += ",";
    }
    return out + ")";
}

} // namespace

template <typename T>
void NpzWriter::Add(const std::string& name,
                    const std::vector<std::size_t>& shape,
                    const std::vector<T>& data) {
    assert(std::accumulate(std::begin(shape),
                           std::end(shape),
                           std::size_t{1},
                           std::multiplies<std::size_t>()) == data.size());

    constexpr std::size_t kPrefixSize = 10; // magic, version and header length
    constexpr std::size_t kAlignment = 64;

    auto header = std::string{"{'descr': '"} + NpyDescr<T>() +
                  "', 'fortran_order': False, 'shape': " + ShapeTuple(shape) + ", }";
    const auto padding = (kAlignment - (kPrefixSize + header.size() + 1) % kAlignment) % kAlignment;
    header += std::string(padding, ' ') + "\n";

    auto npy = std::string{"\x93NUMPY\x01\x00", 8};
    PutLe(npy, header.size(), 2);
    npy += header;
    npy.reserve(npy.size() + data.size() * sizeof(T));
    for (const auto v : data) {
        PutValueLe(npy, v);
    }
    entries_.push_back({name + ".npy", std::move(npy)});
}

bool NpzWriter::Save(const std::string& filename) const {
    constexpr std::uint32_t kZipVersion = 20;
    constexpr std::uint32_t kDosDate = (1 << 5) | 1; // 1980-01-01
    constexpr std::uint32_t kLocalHeaderSignature = 0x04034b50;
    constexpr std::uint32_t kCentralHeaderSignature = 0x02014b50;
    constexpr std::uint32_t kEndOfCentralDirectorySignature = 0x06054b50;

    auto archive = std::string{};
    auto central = std::string{};
    for (const auto& entry : entries_) {
        const auto [method, payload] = Compress(entry.npy);
        const auto crc = Crc32(entry.npy);

        // The fields shared by the local header and the central directory.
        auto fields = std::string{};
        PutLe(fields, kZipVersion, 2);
        PutLe(fields, 0, 2); // flags
        PutLe(fields, method, 2);
        PutLe(fields, 0, 2); // time
        PutLe(fields, kDosDate, 2);
        PutLe(fields, crc, 4);
        PutLe(fields, payload.size(), 4);
        PutLe(fields, entry.npy.size(), 4);
        PutLe(fields, entry.name.size(), 2);
        PutLe(fields, 0, 2); // extra field length

        PutLe(central, kCentralHeaderSignature, 4);
        PutLe(central, kZipVersion, 2);
        central += fields;
        PutLe(central, 0, 2); // comment length
        PutLe(central, 0, 2); // disk number
        PutLe(central, 0, 2); // internal attributes
        PutLe(central, 0, 4); // external attributes
        PutLe(central, archive.size(), 4);
        central += entry.name;

        PutLe(archive, kLocalHeaderSignature, 4);
        archive += fields;
        archive += entry.name;
        archive += payload;
    }

    const auto central_offset = archive.size();
    archive += central;
    PutLe(archive, kEndOfCentralDirectorySignature, 4);
    PutLe(archive, 0, 2); // disk number
    PutLe(archive, 0, 2); // disk with the central directory
    PutLe(archive, entries_.size(), 2);
    PutLe(archive, entries_.size(), 2);
    PutLe(archive, central.size(), 4);
    PutLe(archive, central_offset, 4);
    PutLe(archive, 0, 2); // comment length

    auto file = std::ofstream{filename, std::ios::binary | std::ios::trunc};
    if (!file.is_open()) {
        return false;
    }
    file.write(archive.data(), archive.size());
    file.close();
    return !file.fail();
}

template void NpzWriter::Add<std::int8_t>(const std::string&,
                                          const std::vector<std::size_t>&,
                                          const std::vector<std::int8_t>&);
template void NpzWriter::Add<std::uint8_t>(const std::string&,
                                           const std::vector<std::size_t>&,
                                           const std::vector<std::uint8_t>&);
template void NpzWriter::Add<std::int32_t>(const std::string&,
                                           const std::vector<std::size_t>&,
                                           const std::vector<std::int32_t>&);
template void NpzWriter::Add<float>(const std::string&,
                                    const std::vector<std::size_t>&,
                                    const std::vector<float>&);
