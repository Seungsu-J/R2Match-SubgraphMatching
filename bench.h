#ifndef ALGO_BENCH_H
#define ALGO_BENCH_H

// Algorithm-only benchmark mode.
//
// Counted (ALGO_MS):
//   CPU: query planning/order, the query-side preparation of the filter,
//        candidate-graph construction, masks, and host-side dynamic allocation
//        that happens while the algorithm runs.
//   Filter: the whole stage by host wall clock -- kernels, the wait for them
//        and the readback of the candidate sets included (stricter than the
//        "no D2H" rule below, which still applies to the search).
//        `filter_gpu` is its device part and is reported under gpu.
//   GPU: the matching kernels themselves (BFS levels, DFS suffix, dedup
//        pack/sort/scan/gather and optional enumeration history writes).
//   ENUM_MEM alloc_ms and write_ms are subsets of search_cpu and gpu.
//   Group propagation and inline fold writes are timed with their kernels.
//
// Not counted:
//   graph load including the query-independent data-graph index (DataGraph,
//   the counterpart of the NLF tables gMatch builds while loading), CUDA
//   context creation and the reservation of the device memory pool
//   (gpu_mem.h; INIT_MS reports both), H2D/D2H copies, allocations before
//   the timed region, fixed buffers/workspaces that are preallocated, task
//   pool/idle-queue setup, result extraction, prints, teardown.
//
// The mode also silences stdout so only the final INIT_MS, LOAD_MS, ALGO_MS
// and Result lines are visible.  INIT_MS and LOAD_MS report the context and
// memory-pool setup and the data-graph load and index build, which are
// outside ALGO_MS, so that the excluded cost is never hidden.  The
// output format is the one engine/hybrid and
// engine/gmatch_probe print, minus the `stats` bucket (this engine has no
// frontier-statistics kernel).

#include <chrono>
#include <cstdio>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <string>
#include <unistd.h>

namespace algo_bench {

inline bool enabled = false;
inline double order_ms = 0.0;
inline double frontier_order_ms = 0.0; // included in order_ms
inline double filter_ms = 0.0;     // whole filter stage, host wall clock
inline double filter_gpu_ms = 0.0; // its device part (see below)
inline double cgbuild_ms = 0.0;
inline double search_cpu_ms = 0.0;
inline double cpu_ms = 0.0; // used by engines that time one CPU block directly
inline double gpu_ms = 0.0;
inline double dedup_ms = 0.0;
inline double suffix_ms = 0.0;
inline size_t agg_index_entries = 0;
inline const char *result_suffix = "";
inline std::string matching_order;
inline const char *order_source = "";

// Clears the buckets, so that a process that runs several queries reports
// each one on its own.
inline void reset() {
  order_ms = frontier_order_ms = filter_ms = filter_gpu_ms = cgbuild_ms = 0.0;
  search_cpu_ms = cpu_ms = gpu_ms = dedup_ms = suffix_ms = 0.0;
  agg_index_entries = 0;
  result_suffix = "";
  matching_order.clear();
  order_source = "";
}

// The `total` of the ALGO_MS line.
inline double total_ms() {
  return order_ms + filter_ms + cgbuild_ms + search_cpu_ms + cpu_ms + gpu_ms;
}

using Clock = std::chrono::steady_clock;

inline double since_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline cudaEvent_t ev_start = nullptr;
inline cudaEvent_t ev_stop = nullptr;

inline void init_events() {
  if (ev_start == nullptr) {
    cudaEventCreate(&ev_start);
    cudaEventCreate(&ev_stop);
  }
}

inline void gpu_begin() {
  init_events();
  cudaEventRecord(ev_start);
}

inline double gpu_end() {
  cudaEventRecord(ev_stop);
  cudaEventSynchronize(ev_stop);
  float ms = 0.0f;
  cudaEventElapsedTime(&ms, ev_start, ev_stop);
  gpu_ms += ms;
  return ms;
}

inline int saved_stdout = -1;

inline void begin_quiet() {
  fflush(stdout);
  saved_stdout = dup(STDOUT_FILENO);
  int fd = open("/dev/null", O_WRONLY);
  if (fd >= 0) {
    dup2(fd, STDOUT_FILENO);
    close(fd);
  }
}

inline void end_quiet() {
  fflush(stdout);
  if (saved_stdout >= 0) {
    dup2(saved_stdout, STDOUT_FILENO);
    close(saved_stdout);
    saved_stdout = -1;
  }
}

inline void print(unsigned long long result) {
  const double search_cpu = search_cpu_ms + cpu_ms;
  // The filter is a device stage: its kernels, scan, synchronisation and
  // result readback count as gpu, the query-side preparation as cpu.
  const double cpu =
      order_ms + (filter_ms - filter_gpu_ms) + cgbuild_ms + search_cpu;
  const double gpu = gpu_ms + filter_gpu_ms;
  printf("ALGO_MS total=%.4f cpu=%.4f gpu=%.4f | order=%.4f filter=%.4f "
         "filter_gpu=%.4f cgbuild=%.4f search_cpu=%.4f dedup=%.4f "
         "suffix=%.4f",
         cpu + gpu, cpu, gpu, order_ms, filter_ms, filter_gpu_ms, cgbuild_ms,
         search_cpu, dedup_ms, suffix_ms);
  if (frontier_order_ms > 0.0)
    printf(" frontier_order=%.4f", frontier_order_ms);
  if (agg_index_entries > 0)
    printf(" agg_index_entries=%zu", agg_index_entries);
  printf("\n");
  if (!matching_order.empty())
    printf("MATCHING_ORDER source=%s order=%s\n", order_source,
           matching_order.c_str());
  printf("Result: %llu%s\n", result, result_suffix);
}

} // namespace algo_bench

#endif // ALGO_BENCH_H
