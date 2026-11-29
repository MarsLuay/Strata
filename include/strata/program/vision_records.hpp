#pragma once
// Read-only SVE1 transport. The request directory owns immutable hardlinks;
// mapping lifetimes are scoped to one native generation command.
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::vision {
class Mapping {
    const unsigned char* data_ = nullptr;
    size_t size_ = 0;
public:
    Mapping() = default;
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    ~Mapping() {
        if (!data_) return;
#ifdef _WIN32
        UnmapViewOfFile(data_);
#else
        munmap(const_cast<unsigned char*>(data_), size_);
#endif
    }
    bool open(const std::filesystem::path& path, uint64_t max_bytes) {
#ifdef _WIN32
        HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE,
                                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(file, &size) || size.QuadPart <= 0 ||
            uint64_t(size.QuadPart) > max_bytes || uint64_t(size.QuadPart) > SIZE_MAX) {
            CloseHandle(file); return false;
        }
        HANDLE map = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(file);
        if (!map) return false;
        data_ = static_cast<const unsigned char*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, 0));
        CloseHandle(map);
        if (!data_) return false;
        size_ = size_t(size.QuadPart);
#else
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
            uint64_t(st.st_size) > max_bytes || uint64_t(st.st_size) > SIZE_MAX) {
            ::close(fd); return false;
        }
        size_ = size_t(st.st_size);
        void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) { size_ = 0; return false; }
        data_ = static_cast<const unsigned char*>(p);
#endif
        return true;
    }
    const unsigned char* data() const { return data_; }
    size_t size() const { return size_; }
};

struct Record {
    int64_t n, nx, ny;
    const float* rows;
};
class Records {
    std::vector<std::unique_ptr<Mapping>> maps_;
    uint64_t remaining_ = 0;
    int64_t width_ = 0;
public:
    std::vector<Record> images;
    uint64_t floats = 0;
    bool add(const std::filesystem::path& path, bool single, std::string& err) {
        auto map = std::make_unique<Mapping>();
        // Every row has at least one token. Header overhead is bounded by
        // that same token budget, including malicious concatenated inputs.
        const uint64_t stride = uint64_t(width_) * sizeof(float) + 20;
        if (!remaining_ || stride > UINT64_MAX / remaining_ ||
            !map->open(path, stride * remaining_)) {
            err = "cannot map bounded embeddings file"; return false;
        }
        size_t offset = 0, count = 0;
        while (offset < map->size()) {
            int32_t hdr[5];
            if (map->size() - offset < sizeof hdr) { err = "short embeddings header"; return false; }
            std::memcpy(hdr, map->data() + offset, sizeof hdr);
            offset += sizeof hdr;
            if (hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
                int64_t(hdr[2]) * hdr[3] != hdr[1] || hdr[4] != width_ ||
                uint64_t(hdr[1]) > remaining_) {
                err = "invalid embeddings dimensions or token budget"; return false;
            }
            const uint64_t elems = uint64_t(hdr[1]) * uint64_t(width_);
            if (elems > (map->size() - offset) / sizeof(float)) {
                err = "short embeddings payload"; return false;
            }
            const auto* rows = reinterpret_cast<const float*>(map->data() + offset);
            images.push_back({hdr[1], hdr[2], hdr[3], rows});
            offset += size_t(elems) * sizeof(float);
            remaining_ -= uint64_t(hdr[1]);
            floats += elems;
            ++count;
        }
        if (count == 0 || (single && count != 1)) { err = "invalid image record count"; return false; }
        maps_.push_back(std::move(map));
        return true;
    }
    bool load(const std::string& input, int64_t width, int64_t tokens, std::string& err) {
        if (width <= 0 || width > INT32_MAX || tokens <= 0) { err = "invalid embedding budget"; return false; }
        width_ = width; remaining_ = uint64_t(tokens);
        const auto path = std::filesystem::u8path(input);
        std::error_code ec;
        if (path.extension() != ".svm" || !std::filesystem::is_directory(path, ec))
            return add(path, false, err);
        // A directory bundle has no arbitrary paths in its manifest.
        // Read count from a bounded file and use only fixed numbered names.
        auto manifest = std::make_unique<Mapping>();
        if (!manifest->open(path / "manifest", 64)) { err = "invalid embeddings manifest"; return false; }
        const std::string raw(reinterpret_cast<const char*>(manifest->data()), manifest->size());
        if (raw.size() < 6 || raw.compare(0, 5, "SVM1\n") != 0) { err = "invalid embeddings manifest magic"; return false; }
        uint64_t count = 0;
        for (size_t i = 5; i < raw.size(); ++i) {
            if (raw[i] < '0' || raw[i] > '9' || count > 4096) { err = "invalid manifest count"; return false; }
            count = count * 10 + uint64_t(raw[i] - '0');
        }
        if (!count || count > 4096 || count > remaining_) { err = "invalid manifest image count"; return false; }
        for (uint64_t i = 0; i < count; ++i) {
            if (!add(path / (std::to_string(i) + ".sve"), true, err)) return false;
        }
        return true;
    }
};
} // namespace strata::vision
