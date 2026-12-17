#ifndef ER_GPU_MEM_H
#define ER_GPU_MEM_H

// Device allocations and frees are ordered on the default stream. The CUDA
// pool holds freed blocks up to its release threshold and grows on demand.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

namespace gpu_mem {

inline constexpr cudaStream_t stream = nullptr;

inline double context_ms = 0.0;
inline double pool_ms = 0.0;
inline size_t reserved_bytes = 0;
inline int sm_count = 0;

struct Usage {
  size_t used_high;     // most bytes handed out at once since init()
  size_t reserved_high; // most bytes the pool ever held from the driver
  bool grown;
};

inline void check(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    fprintf(stderr, "gpu_mem: %s failed: %s\n", what, cudaGetErrorString(err));
    exit(1);
  }
}

// Initialize CUDA and reserve up to 90% of free device memory before timing.
inline void init(size_t want_bytes) {
  using Clock = std::chrono::steady_clock;
  auto ms_since = [](Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  };

  const auto context_t0 = Clock::now();
  check(cudaFree(nullptr), "context creation");
  check(cudaDeviceSynchronize(), "context creation");
  context_ms = ms_since(context_t0);

  const auto pool_t0 = Clock::now();
  int device = 0;
  check(cudaGetDevice(&device), "cudaGetDevice");
  check(
      cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device),
      "cudaDeviceGetAttribute(MultiProcessorCount)");
  int supported = 0;
  check(cudaDeviceGetAttribute(&supported, cudaDevAttrMemoryPoolsSupported,
                               device),
        "cudaDeviceGetAttribute");
  if (!supported) {
    fprintf(stderr,
            "gpu_mem: device %d does not support CUDA memory pools "
            "(cudaMallocAsync)\n",
            device);
    exit(1);
  }
  cudaMemPool_t pool = nullptr;
  check(cudaDeviceGetDefaultMemPool(&pool, device),
        "cudaDeviceGetDefaultMemPool");
  // Keep freed memory in the pool.  The default threshold is 0, which returns
  // it to the driver at every synchronisation.
  uint64_t keep = UINT64_MAX;
  check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep),
        "cudaMemPoolSetAttribute(ReleaseThreshold)");

  size_t free_bytes = 0, total_bytes = 0;
  check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
  const size_t limit = free_bytes / 10 * 9;
  const size_t bytes = want_bytes < limit ? want_bytes : limit;
  if (bytes < want_bytes) {
    fprintf(stderr,
            "gpu_mem: reserving %zu MB instead of %zu MB (%zu MB free on the "
            "device)\n",
            bytes >> 20, want_bytes >> 20, free_bytes >> 20);
  }
  if (bytes > 0) {
    void *block = nullptr;
    if (cudaMallocAsync(&block, bytes, stream) == cudaSuccess) {
      check(cudaFreeAsync(block, stream), "cudaFreeAsync");
    } else {
      cudaGetLastError(); // clear it; the pool grows on demand instead
      fprintf(stderr,
              "gpu_mem: could not reserve %zu MB; allocations will go to the "
              "driver inside the run\n",
              bytes >> 20);
    }
  }
  check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
  uint64_t reserved = 0;
  check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent,
                                &reserved),
        "cudaMemPoolGetAttribute(ReservedMemCurrent)");
  reserved_bytes = (size_t)reserved;
  // The reservation block is not memory the engine used.
  uint64_t zero = 0;
  check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &zero),
        "cudaMemPoolSetAttribute(UsedMemHigh)");
  pool_ms = ms_since(pool_t0);
}

inline size_t used_bytes() {
  int device = 0;
  check(cudaGetDevice(&device), "cudaGetDevice");
  cudaMemPool_t pool = nullptr;
  check(cudaDeviceGetDefaultMemPool(&pool, device),
        "cudaDeviceGetDefaultMemPool");
  uint64_t used = 0;
  check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used),
        "cudaMemPoolGetAttribute(UsedMemCurrent)");
  return (size_t)used;
}

inline Usage usage() {
  int device = 0;
  check(cudaGetDevice(&device), "cudaGetDevice");
  cudaMemPool_t pool = nullptr;
  check(cudaDeviceGetDefaultMemPool(&pool, device),
        "cudaDeviceGetDefaultMemPool");
  uint64_t used_high = 0, reserved_high = 0;
  check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &used_high),
        "cudaMemPoolGetAttribute(UsedMemHigh)");
  check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemHigh,
                                &reserved_high),
        "cudaMemPoolGetAttribute(ReservedMemHigh)");
  Usage u;
  u.used_high = (size_t)used_high;
  u.reserved_high = (size_t)reserved_high;
  u.grown = u.reserved_high > reserved_bytes;
  return u;
}

} // namespace gpu_mem

#endif // ER_GPU_MEM_H
