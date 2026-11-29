#pragma once
// CUDA vision embedding transport primitives. The control plane must retain
// each export until every importing request has acknowledged closing it.
// Handles are capabilities: exchange only over a trusted local channel.
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::vision {

struct IpcEmbedding {
    uint32_t version = 1;
    cudaUUID_t device{};
    uint64_t bytes = 0;
    cudaIpcMemHandle_t memory{};
    cudaIpcEventHandle_t ready{};
};

inline bool embedding_size(uint64_t rows, uint64_t width, uint64_t limit,
                           size_t& bytes) {
    if (!rows || !width || rows > UINT64_MAX / width) return false;
    const auto elements = rows * width;
    if (elements > UINT64_MAX / sizeof(float)) return false;
    const auto n = elements * sizeof(float);
    if (n > limit || n > std::numeric_limits<size_t>::max()) return false;
    bytes = static_cast<size_t>(n);
    return true;
}

class DeviceScope {
    int previous_ = -1;
    cudaError_t status_;
public:
    explicit DeviceScope(int device) : status_(cudaGetDevice(&previous_)) {
        if (status_ == cudaSuccess && previous_ != device)
            status_ = cudaSetDevice(device);
    }
    ~DeviceScope() {
        if (previous_ >= 0 && status_ == cudaSuccess)
            (void)cudaSetDevice(previous_);
    }
    cudaError_t status() const { return status_; }
    DeviceScope(const DeviceScope&) = delete;
    DeviceScope& operator=(const DeviceScope&) = delete;
};

inline int visible_device(const cudaUUID_t& uuid) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) return -1;
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) == cudaSuccess &&
            std::memcmp(&prop.uuid, &uuid, sizeof(uuid)) == 0) return i;
    }
    return -1;
}

// Export an independent allocation, never the reader's arena or suballocation.
// Allocation is rounded to 2 MiB to avoid exposing adjacent allocator data.
// The caller holds the source until its producer stream finishes copying.
class EmbeddingExport {
    int device_ = -1;
    void* ptr_ = nullptr;
    cudaEvent_t ready_ = nullptr;
public:
    EmbeddingExport() = default;
    EmbeddingExport(const EmbeddingExport&) = delete;
    EmbeddingExport& operator=(const EmbeddingExport&) = delete;
    ~EmbeddingExport() { reset(); }

    cudaError_t publish(int device, const void* source, size_t bytes,
                        cudaStream_t producer, IpcEmbedding& descriptor) {
#if defined(__linux__)
        if (ptr_ || !source || !bytes) return cudaErrorInvalidValue;
        DeviceScope guard(device);
        if (guard.status() != cudaSuccess) return guard.status();
        cudaDeviceProp prop{};
        auto e = cudaGetDeviceProperties(&prop, device);
        if (e != cudaSuccess) return e;
        if (!prop.unifiedAddressing) return cudaErrorNotSupported;
        constexpr size_t alignment = 2u * 1024u * 1024u;
        if (bytes > std::numeric_limits<size_t>::max() - (alignment - 1))
            return cudaErrorInvalidValue;
        const size_t allocated = (bytes + alignment - 1) & ~(alignment - 1);
        device_ = device;
        IpcEmbedding next{};
        next.device = prop.uuid;
        next.bytes = bytes;
        e = cudaMalloc(&ptr_, allocated);
        if (e == cudaSuccess)
            e = cudaMemsetAsync(ptr_, 0, allocated, producer);
        if (e == cudaSuccess)
            e = cudaMemcpyAsync(ptr_, source, bytes, cudaMemcpyDeviceToDevice, producer);
        if (e == cudaSuccess)
            e = cudaEventCreateWithFlags(&ready_, cudaEventInterprocess | cudaEventDisableTiming);
        if (e == cudaSuccess) e = cudaEventRecord(ready_, producer);
        if (e == cudaSuccess) e = cudaIpcGetMemHandle(&next.memory, ptr_);
        if (e == cudaSuccess) e = cudaIpcGetEventHandle(&next.ready, ready_);
        if (e != cudaSuccess) {
            // Work may already be queued even if event creation failed.
            (void)cudaStreamSynchronize(producer);
            reset();
            return e;
        }
        descriptor = next;
        return cudaSuccess;
#else
        (void)device; (void)source; (void)bytes; (void)producer; (void)descriptor;
        return cudaErrorNotSupported;
#endif
    }

    // Only after importer acknowledgements (or proof their processes exited).
    void reset() {
        if (device_ < 0) return;
        DeviceScope guard(device_);
        if (guard.status() != cudaSuccess) return;
        if (ready_) { (void)cudaEventSynchronize(ready_); (void)cudaEventDestroy(ready_); }
        if (ptr_) (void)cudaFree(ptr_);
        ready_ = nullptr; ptr_ = nullptr; device_ = -1;
    }
};

// Import on the inference device. CUDA lazy peer access maps the remote
// allocation directly when topology permits; no host staging is involved.
// All uses of data() must be ordered on the supplied consumer stream.
class EmbeddingImport {
    int device_ = -1;
    void* ptr_ = nullptr;
    cudaEvent_t ready_ = nullptr;
    cudaStream_t consumer_ = nullptr;
    size_t bytes_ = 0;
public:
    EmbeddingImport() = default;
    EmbeddingImport(const EmbeddingImport&) = delete;
    EmbeddingImport& operator=(const EmbeddingImport&) = delete;
    ~EmbeddingImport() { (void)close(); }

    cudaError_t open(const IpcEmbedding& desc, size_t expected,
                     int target, cudaStream_t consumer) {
#if defined(__linux__)
        if (ptr_ || ready_ || desc.version != 1 || !expected ||
            desc.bytes != expected) return cudaErrorInvalidValue;
        const int source = visible_device(desc.device);
        if (source < 0) return cudaErrorNotSupported;
        DeviceScope guard(target);
        if (guard.status() != cudaSuccess) return guard.status();
        if (source != target) {
            int peer = 0;
            auto e = cudaDeviceCanAccessPeer(&peer, target, source);
            if (e != cudaSuccess) return e;
            if (!peer) return cudaErrorNotSupported;
        }
        device_ = target; consumer_ = consumer;
        auto e = cudaIpcOpenMemHandle(&ptr_, desc.memory, cudaIpcMemLazyEnablePeerAccess);
        if (e == cudaSuccess) e = cudaIpcOpenEventHandle(&ready_, desc.ready);
        if (e == cudaSuccess) e = cudaStreamWaitEvent(consumer_, ready_, 0);
        if (e != cudaSuccess) { (void)close(); return e; }
        bytes_ = expected;
        return cudaSuccess;
#else
        (void)desc; (void)expected; (void)target; (void)consumer;
        return cudaErrorNotSupported;
#endif
    }

    const void* data() const { return ptr_; }
    size_t size() const { return bytes_; }

    // Queue a device-local copy if the inference kernel prefers local VRAM.
    // With a peer mapping, this is peer DMA; with same-device IPC it is D2D.
    cudaError_t copy_to(void* destination, size_t offset, size_t length) const {
        if (!ptr_ || !destination || !length || offset > bytes_ ||
            length > bytes_ - offset) return cudaErrorInvalidValue;
        DeviceScope guard(device_);
        if (guard.status() != cudaSuccess) return guard.status();
        return cudaMemcpyAsync(destination,
            static_cast<const unsigned char*>(ptr_) + offset, length,
            cudaMemcpyDeviceToDevice, consumer_);
    }

    // A successful close is the only signal that it is safe to acknowledge
    // the lease. An error must be treated as an unacknowledged lease.
    cudaError_t close() {
        if (device_ < 0) return cudaSuccess;
        DeviceScope guard(device_);
        if (guard.status() != cudaSuccess) return guard.status();
        auto e = cudaStreamSynchronize(consumer_);
        if (e != cudaSuccess) return e;
        if (ptr_) {
            e = cudaIpcCloseMemHandle(ptr_);
            if (e != cudaSuccess) return e;
            ptr_ = nullptr;
        }
        if (ready_) {
            e = cudaEventDestroy(ready_);
            if (e != cudaSuccess) return e;
            ready_ = nullptr;
        }
        device_ = -1; consumer_ = nullptr; bytes_ = 0;
        return cudaSuccess;
    }
};

} // namespace strata::vision
