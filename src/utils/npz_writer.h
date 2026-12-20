#pragma once

#include <cstddef>
#include <string>
#include <vector>

// Writes the .npz archive of numpy. There is no zip64, so the file must stay
// under 4 GiB.
class NpzWriter {
public:
    // T: std::int8_t, std::uint8_t, std::int32_t or float.
    template <typename T>
    void
    Add(const std::string& name, const std::vector<std::size_t>& shape, const std::vector<T>& data);

    // Deflate with USE_ZLIB, stored otherwise.
    bool Save(const std::string& filename) const;

private:
    struct Entry {
        std::string name;
        std::string npy;
    };

    std::vector<Entry> entries_;
};
