#include <cstdint>
#include <cstdio>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <cuda_runtime.h>

#include "bench.h"
#include "candidate.h"
#include "dedup.h"
#include "enumeration.h"
#include "gpu_mem.h"
#include "helper.h"

// Frontier deduplication.  See dedup.h for the idea and the key definition.
//
// Pipeline (all on the device, no host round trip except the final count):
//   pack keys -> radix sort (1 pass for <=4 fields, 2 stable passes for <=8)
//   -> run heads -> inclusive scan -> run starts -> representatives + weights
//   -> gather the representative rows.
//
// The sort is exact: the key is the packed candidate indices, not a hash, so no
// two distinct states can be merged.  That is the property the count relies on.

namespace {

// One live position occupies `bits` bits of the key.  The width is chosen at
// runtime from the largest candidate set (15 for a short build, up to 31), so
// the packing stays exact for both candidate types.
__device__ __forceinline__ unsigned long long
pack_fields(const int *row, unsigned mask, int bits) {
  unsigned long long k = 0;
  int shift = 0;
  const unsigned long long fmask =
      (bits >= 64) ? ~0ull : ((1ull << bits) - 1ull);
  unsigned m = mask;
  while (m) {
    const int p = __ffs(m) - 1;
    m &= m - 1;
    k |= ((unsigned long long)(unsigned)row[p] & fmask) << shift;
    shift += bits;
  }
  return k;
}

__global__ void dedup_pack_keys(const int *__restrict__ in, int count, int len,
                                unsigned mask0, unsigned mask1, int bits,
                                unsigned long long *__restrict__ k0,
                                unsigned long long *__restrict__ k1,
                                int *__restrict__ vals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int *row = in + (size_t)i * len;
  k0[i] = pack_fields(row, mask0, bits);
  if (k1)
    k1[i] = pack_fields(row, mask1, bits);
  vals[i] = i; // the sort carries the row index with the key
}

// dst[i] = src[perm[i]]
__global__ void dedup_gather_words(const unsigned long long *__restrict__ src,
                                   const int *__restrict__ perm, int n,
                                   unsigned long long *__restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    dst[i] = src[perm[i]];
}

__global__ void dedup_heads(const unsigned long long *__restrict__ k0, int n,
                            int *__restrict__ head) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  head[i] = (i == 0 || k0[i] != k0[i - 1]) ? 1 : 0;
}

// Two-word order: the array is sorted by the high word, and inside an
// equal-high run by the low word, but the low word is only available in
// *first-pass* order. `first_pos[i]` says where the element at final position i
// sat after the first pass, so the low word of position i is k0[first_pos[i]].
// Comparing two elements then compares (k1[i], k0[first_pos[i]]) against the
// previous one.
__global__ void dedup_heads2(const unsigned long long *__restrict__ k0_first,
                             const unsigned long long *__restrict__ k1,
                             const int *__restrict__ first_pos, int n,
                             int *__restrict__ head) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  if (i == 0) {
    head[0] = 1;
    return;
  }
  bool h = (k1[i] != k1[i - 1]) ||
           (k0_first[first_pos[i]] != k0_first[first_pos[i - 1]]);
  head[i] = h ? 1 : 0;
}

// One thread per element; only run heads write, and each run has exactly one.
// `task_of` is null for the single-word order (where `vals` already holds the
// row ids) and is the first-pass permutation for the two-word order (where
// `vals` holds first-pass positions).
__global__ void
dedup_starts_reps(const int *__restrict__ head, const int *__restrict__ runid,
                  const int *__restrict__ vals, const int *__restrict__ task_of,
                  int n, int *__restrict__ starts, int *__restrict__ reps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n || !head[i])
    return;
  const int r = runid[i] - 1;
  starts[r] = i;
  reps[r] = task_of ? task_of[vals[i]] : vals[i];
}

__global__ void dedup_weights(const int *__restrict__ starts, int runs, int n,
                              unsigned long long *__restrict__ w) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= runs)
    return;
  const int end = (r + 1 < runs) ? starts[r + 1] : n;
  w[r] = (unsigned long long)(end - starts[r]);
}

// Same, but summing the multiplicities of the group: needed when this frontier
// was itself deduplicated, so a representative must stand for the sum of what
// the rows it replaces already stood for.
__global__ void dedup_weights_sum(const int *__restrict__ starts,
                                  const unsigned long long *__restrict__ wscan,
                                  int runs, int n,
                                  unsigned long long *__restrict__ w) {
  int r = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= runs)
    return;
  const int end = (r + 1 < runs) ? starts[r + 1] : n;
  const unsigned long long hi = wscan[end - 1];
  const unsigned long long lo = (starts[r] > 0) ? wscan[starts[r] - 1] : 0ull;
  w[r] = hi - lo;
}

// Multiplicities of the rows in sorted order.  The row id of a sorted position
// is `vals[i]`, or `task_of[vals[i]]` in the two-word order.
__global__ void
dedup_gather_weights(const unsigned long long *__restrict__ in_w,
                     const int *__restrict__ vals,
                     const int *__restrict__ task_of, int n,
                     unsigned long long *__restrict__ out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const int t = task_of ? task_of[vals[i]] : vals[i];
  out[i] = in_w[t];
}

__global__ void dedup_gather_rows(const int *__restrict__ in, int len,
                                  int *__restrict__ out,
                                  const int *__restrict__ reps, int rows) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = rows * len;
  if (i >= total)
    return;
  const int r = i / len;
  const int c = i - r * len;
  out[i] = in[(size_t)reps[r] * len + c];
}

// Probe: 64-bit hash of the key, so it can also report reuse for keys wider
// than the exact packing supports.  Collisions over a few million keys are far
// below the noise of a count.
__global__ void dedup_hash_keys(const int *__restrict__ in, int count, int len,
                                unsigned key_mask, int field_bits,
                                unsigned long long *__restrict__ keys) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const int *row = in + (size_t)i * len;
  unsigned long long h = 1469598103934665603ull;
  unsigned m = key_mask;
  while (m) {
    const int p = __ffs(m) - 1;
    m &= m - 1;
    unsigned ci = (unsigned)row[p] & ((1u << field_bits) - 1u);
    h = (h ^ (unsigned long long)ci) * 1099511628211ull;
    h = (h ^ (unsigned long long)(unsigned)p) * 1099511628211ull;
  }
  keys[i] = h;
}

__global__ void
count_distinct_kernel(const unsigned long long *__restrict__ keys, int n,
                      unsigned long long *__restrict__ out) {
  __shared__ unsigned long long s;
  if (threadIdx.x == 0)
    s = 0;
  __syncthreads();
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned long long c = 0;
  if (i < n && (i == 0 || keys[i] != keys[i - 1]))
    c = 1;
  for (int off = 16; off > 0; off >>= 1)
    c += __shfl_down_sync(0xffffffff, c, off);
  if ((threadIdx.x & 31) == 0)
    atomicAdd(&s, c);
  __syncthreads();
  if (threadIdx.x == 0)
    atomicAdd(out, s);
}

inline int grid_for(int n, int threads) { return (n + threads - 1) / threads; }

} // namespace

bool DedupWorkspace::reserve(int n) {
  if (n <= capacity)
    return true;
  reset();
  bool ok = true;
#define ALLOC(p, bytes)                                                        \
  ok = ok &&                                                                   \
       cudaMallocAsync((void **)&p, (bytes), gpu_mem::stream) == cudaSuccess
  ALLOC(d_vals, (size_t)n * sizeof(int));
  ALLOC(d_vals_b, (size_t)n * sizeof(int));
  ALLOC(d_head, (size_t)n * sizeof(int));
  ALLOC(d_runid, (size_t)n * sizeof(int));
  ALLOC(d_starts, (size_t)n * sizeof(int));
  ALLOC(d_reps, (size_t)n * sizeof(int));
  ALLOC(d_pos, (size_t)n * sizeof(int));
  ALLOC(d_wsorted, (size_t)n * sizeof(unsigned long long));
  ALLOC(d_wscan, (size_t)n * sizeof(unsigned long long));
  ALLOC(d_k0, (size_t)n * sizeof(unsigned long long));
  ALLOC(d_k0_b, (size_t)n * sizeof(unsigned long long));
#undef ALLOC
  if (!ok) {
    reset(); // leave the workspace empty, never half-allocated
    return false;
  }
  capacity = n;
  return true;
}

void DedupWorkspace::reset() {
  if (d_vals)
    cudaFreeAsync(d_vals, gpu_mem::stream);
  if (d_vals_b)
    cudaFreeAsync(d_vals_b, gpu_mem::stream);
  if (d_head)
    cudaFreeAsync(d_head, gpu_mem::stream);
  if (d_runid)
    cudaFreeAsync(d_runid, gpu_mem::stream);
  if (d_starts)
    cudaFreeAsync(d_starts, gpu_mem::stream);
  if (d_reps)
    cudaFreeAsync(d_reps, gpu_mem::stream);
  if (d_pos)
    cudaFreeAsync(d_pos, gpu_mem::stream);
  if (d_wsorted)
    cudaFreeAsync(d_wsorted, gpu_mem::stream);
  if (d_wscan)
    cudaFreeAsync(d_wscan, gpu_mem::stream);
  if (d_k0)
    cudaFreeAsync(d_k0, gpu_mem::stream);
  if (d_k0_b)
    cudaFreeAsync(d_k0_b, gpu_mem::stream);
  if (d_k1)
    cudaFreeAsync(d_k1, gpu_mem::stream);
  if (d_k1_b)
    cudaFreeAsync(d_k1_b, gpu_mem::stream);
  if (d_temp)
    cudaFreeAsync(d_temp, gpu_mem::stream);
  d_vals = d_vals_b = d_head = d_runid = d_starts = d_reps = nullptr;
  d_pos = nullptr;
  d_wsorted = d_wscan = nullptr;
  d_k0 = d_k0_b = d_k1 = d_k1_b = nullptr;
  d_temp = nullptr;
  temp_bytes = 0;
  capacity = 0;
}

int r2match_dedup_apply(const int *d_in, const unsigned long long *d_in_w,
                       int count, int len, unsigned key_mask, int *d_out_rows,
                       unsigned long long *d_out_w, DedupWorkspace &ws,
                       int field_bits, float *elapsed_ms,
                       EnumerationHistory *history, EnumerationFrontier &frontier,
                       const candidate_graph_GPU &cg) {
  *elapsed_ms = 0.0f;
  const int fields = __builtin_popcount(key_mask);
  if (fields == 0 || count < 2)
    return DEDUP_REFUSED;
  if (field_bits < 1)
    field_bits = 15;
  if (field_bits > 31)
    field_bits = 31;

  const auto reserve_t0 = algo_bench::Clock::now();
  const bool reserved = ws.reserve(count);
  if (algo_bench::enabled)
    algo_bench::search_cpu_ms += algo_bench::since_ms(reserve_t0);
  if (!reserved)
    return DEDUP_REFUSED;
  // Fields per 64-bit word, and therefore how many live positions fit.
  const int per_word = 64 / field_bits;
  const int max_fields = 2 * per_word;
  if (fields > max_fields)
    return DEDUP_REFUSED;
  const bool two_words = fields > per_word;

  unsigned mask0 = 0, mask1 = 0;
  {
    int seen = 0;
    unsigned m = key_mask;
    while (m) {
      const int p = __builtin_ctz(m);
      m &= m - 1;
      if (seen < per_word)
        mask0 |= 1u << p;
      else
        mask1 |= 1u << p;
      seen++;
    }
  }

  const auto key_alloc_t0 = algo_bench::Clock::now();
  if (two_words && !ws.d_k1) {
    // Allocate the second key word lazily: most handoffs need only one.  On
    // failure free both, so the next call sees a clean pair.
    //
    // Sized by the capacity, not by this call's count: the pair is kept for
    // the following two-word passes and only reserve() frees it, when the
    // capacity grows.  A later pass with more rows that still fit the capacity
    // would otherwise write past the end of both.
    if (cudaMallocAsync((void **)&ws.d_k1,
                        (size_t)ws.capacity * sizeof(unsigned long long),
                        gpu_mem::stream) != cudaSuccess ||
        cudaMallocAsync((void **)&ws.d_k1_b,
                        (size_t)ws.capacity * sizeof(unsigned long long),
                        gpu_mem::stream) != cudaSuccess) {
      if (ws.d_k1)
        cudaFreeAsync(ws.d_k1, gpu_mem::stream);
      if (ws.d_k1_b)
        cudaFreeAsync(ws.d_k1_b, gpu_mem::stream);
      ws.d_k1 = ws.d_k1_b = nullptr;
      return DEDUP_REFUSED;
    }
  }
  if (!two_words && ws.d_k1) {
    cudaFreeAsync(ws.d_k1, gpu_mem::stream);
    ws.d_k1 = nullptr;
    cudaFreeAsync(ws.d_k1_b, gpu_mem::stream);
    ws.d_k1_b = nullptr;
  }
  if (algo_bench::enabled)
    algo_bench::search_cpu_ms += algo_bench::since_ms(key_alloc_t0);

  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0);

  const int threads = 256;
  const int blocks = grid_for(count, threads);
  if (algo_bench::enabled)
    algo_bench::gpu_begin();
  dedup_pack_keys<<<blocks, threads>>>(
      d_in, count, len, mask0, two_words ? mask1 : 0u, field_bits, ws.d_k0,
      two_words ? ws.d_k1 : nullptr, ws.d_vals);
  cudaCheck(cudaGetLastError());

  // Sort.  DeviceRadixSort::SortPairs is stable, so sorting by the low word
  // and then stably by the high word yields a lexicographic (high, low) order.
  //
  // The second pass carries *first-pass positions*, not row ids: the low word
  // is only available in first-pass order, so the final order must be able to
  // name a position there.  Row ids are recovered through the first-pass
  // permutation when a representative is picked.
  size_t tb = 0;
  cub::DeviceRadixSort::SortPairs(nullptr, tb, ws.d_k0, ws.d_k0_b, ws.d_vals,
                                  ws.d_vals_b, count, 0, 64);
  if (tb > ws.temp_bytes) {
    if (ws.d_temp)
      cudaFreeAsync(ws.d_temp, gpu_mem::stream);
    if (cudaMallocAsync(&ws.d_temp, tb, gpu_mem::stream) != cudaSuccess)
      return DEDUP_REFUSED;
    ws.temp_bytes = tb;
  }
  cub::DeviceRadixSort::SortPairs(ws.d_temp, ws.temp_bytes, ws.d_k0, ws.d_k0_b,
                                  ws.d_vals, ws.d_vals_b, count, 0, 64);
  cudaCheck(cudaGetLastError());
  // ws.d_k0_b: low word in first-pass order; ws.d_vals_b: row id per position.

  int *vals_sorted = ws.d_vals_b; // row ids, single-word case
  const int *task_of = nullptr;   // first-pass permutation, two-word case

  if (two_words) {
    // High word permuted into first-pass order, then stably sorted by it.
    dedup_gather_words<<<blocks, threads>>>(ws.d_k1, ws.d_vals_b, count,
                                            ws.d_k1_b);
    cudaCheck(cudaGetLastError());
    // Values in: positions 0..count-1 (ws.d_vals still holds the identity
    // written by the pack kernel).  Values out: first-pass positions.
    size_t tb2 = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, tb2, ws.d_k1_b, ws.d_k1, ws.d_vals,
                                    ws.d_pos, count, 0, 64);
    if (tb2 > ws.temp_bytes) {
      cudaFreeAsync(ws.d_temp, gpu_mem::stream);
      if (cudaMallocAsync(&ws.d_temp, tb2, gpu_mem::stream) != cudaSuccess)
        return DEDUP_REFUSED;
      ws.temp_bytes = tb2;
    }
    cub::DeviceRadixSort::SortPairs(ws.d_temp, ws.temp_bytes, ws.d_k1_b,
                                    ws.d_k1, ws.d_vals, ws.d_pos, count, 0, 64);
    cudaCheck(cudaGetLastError());
    task_of = ws.d_vals_b;
    vals_sorted = ws.d_pos;
    dedup_heads2<<<blocks, threads>>>(ws.d_k0_b, ws.d_k1, ws.d_pos, count,
                                      ws.d_head);
  } else {
    dedup_heads<<<blocks, threads>>>(ws.d_k0_b, count, ws.d_head);
  }
  cudaCheck(cudaGetLastError());

  size_t scan_tb = 0;
  cub::DeviceScan::InclusiveSum(nullptr, scan_tb, ws.d_head, ws.d_runid, count);
  if (scan_tb > ws.temp_bytes) {
    cudaFreeAsync(ws.d_temp, gpu_mem::stream);
    if (cudaMallocAsync(&ws.d_temp, scan_tb, gpu_mem::stream) != cudaSuccess)
      return DEDUP_REFUSED;
    ws.temp_bytes = scan_tb;
  }
  cub::DeviceScan::InclusiveSum(ws.d_temp, ws.temp_bytes, ws.d_head, ws.d_runid,
                                count);
  cudaCheck(cudaGetLastError());

  dedup_starts_reps<<<blocks, threads>>>(ws.d_head, ws.d_runid, vals_sorted,
                                         task_of, count, ws.d_starts,
                                         ws.d_reps);
  cudaCheck(cudaGetLastError());
  if (algo_bench::enabled)
    algo_bench::dedup_ms += algo_bench::gpu_end();

  int runs = 0;
  cudaCheck(cudaMemcpy(&runs, ws.d_runid + (count - 1), sizeof(int),
                       cudaMemcpyDeviceToHost));
  if (runs < 1)
    return DEDUP_REFUSED;

  if (algo_bench::enabled)
    algo_bench::gpu_begin();
  if (d_in_w) {
    // Sum the group's multiplicities through a prefix sum over the sorted
    // order: one scan instead of a long serial run or contended atomics.
    dedup_gather_weights<<<blocks, threads>>>(d_in_w, vals_sorted, task_of,
                                              count, ws.d_wsorted);
    cudaCheck(cudaGetLastError());
    size_t wsb = 0;
    cub::DeviceScan::InclusiveSum(nullptr, wsb, ws.d_wsorted, ws.d_wscan,
                                  count);
    if (wsb > ws.temp_bytes) {
      cudaFreeAsync(ws.d_temp, gpu_mem::stream);
      if (cudaMallocAsync(&ws.d_temp, wsb, gpu_mem::stream) != cudaSuccess)
        return DEDUP_REFUSED;
      ws.temp_bytes = wsb;
    }
    cub::DeviceScan::InclusiveSum(ws.d_temp, ws.temp_bytes, ws.d_wsorted,
                                  ws.d_wscan, count);
    cudaCheck(cudaGetLastError());
    dedup_weights_sum<<<grid_for(runs, threads), threads>>>(
        ws.d_starts, ws.d_wscan, runs, count, d_out_w);
  } else {
    dedup_weights<<<grid_for(runs, threads), threads>>>(ws.d_starts, runs,
                                                        count, d_out_w);
  }
  cudaCheck(cudaGetLastError());
  dedup_gather_rows<<<grid_for(runs * len, threads), threads>>>(
      d_in, len, d_out_rows, ws.d_reps, runs);
  cudaCheck(cudaGetLastError());
  if (algo_bench::enabled)
    algo_bench::dedup_ms += algo_bench::gpu_end();

  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  cudaEventElapsedTime(elapsed_ms, e0, e1);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  if (history && runs < count &&
      !history->merge(cg, d_in, count, len, key_mask, runs,
                      vals_sorted, task_of, ws.d_starts, d_out_w, frontier))
    return DEDUP_REFUSED;
  return runs;
}

__global__ void fill_ones_kernel(unsigned long long *w, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    w[i] = 1ull;
}

void r2match_dedup_fill_ones(unsigned long long *w, int n) {
  fill_ones_kernel<<<grid_for(n, 256), 256>>>(w, n);
  cudaCheck(cudaGetLastError());
}

unsigned long long r2match_dedup_probe(const int *d_in, int count, int len,
                                      unsigned key_mask, int field_bits,
                                      unsigned long long *d_keys,
                                      unsigned long long *d_scratch,
                                      float *elapsed_ms) {
  *elapsed_ms = 0.0f;
  if (count <= 0)
    return 0;

  unsigned long long *d_sorted = d_scratch;             // count keys
  unsigned long long *d_num_unique = d_scratch + count; // one counter
  cudaMemset(d_num_unique, 0, sizeof(unsigned long long));

  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);
  cudaEventRecord(e0);

  int threads = 256;
  int blocks = grid_for(count, threads);
  dedup_hash_keys<<<blocks, threads>>>(d_in, count, len, key_mask, field_bits,
                                       d_keys);
  cudaCheck(cudaGetLastError());
  cudaCheck(cudaDeviceSynchronize());

  size_t temp_bytes = 0;
  cub::DeviceRadixSort::SortKeys(nullptr, temp_bytes, d_keys, d_sorted, count,
                                 0, 64);
  void *d_temp = nullptr;
  cudaCheck(cudaMallocAsync(&d_temp, temp_bytes, gpu_mem::stream));
  cub::DeviceRadixSort::SortKeys(d_temp, temp_bytes, d_keys, d_sorted, count, 0,
                                 64);
  cudaCheck(cudaGetLastError());
  cudaCheck(cudaDeviceSynchronize());

  count_distinct_kernel<<<blocks, threads>>>(d_sorted, count, d_num_unique);
  cudaCheck(cudaGetLastError());
  cudaCheck(cudaDeviceSynchronize());
  cudaEventRecord(e1);
  cudaEventSynchronize(e1);
  cudaEventElapsedTime(elapsed_ms, e0, e1);
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaFreeAsync(d_temp, gpu_mem::stream);

  unsigned long long unique = 0;
  cudaCheck(cudaMemcpy(&unique, d_num_unique, sizeof(unsigned long long),
                       cudaMemcpyDeviceToHost));
  return unique;
}
