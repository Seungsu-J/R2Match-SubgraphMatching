#ifndef ALGO_BENCH_H
#define ALGO_BENCH_H

// ALGO_MS covers query preparation, filtering, candidate-graph construction,
// and search. CUDA initialization and the data-graph index have separate timers.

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

inline void reset() {
  order_ms = frontier_order_ms = filter_ms = filter_gpu_ms = cgbuild_ms = 0.0;
  search_cpu_ms = cpu_ms = gpu_ms = dedup_ms = suffix_ms = 0.0;
  agg_index_entries = 0;
  result_suffix = "";
  matching_order.clear();
  order_source = "";
}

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
