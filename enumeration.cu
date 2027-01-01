#include "enumeration.h"

#include "bench.h"
#include "bfs.h"
#include "candidate.h"
#include "gpu_mem.h"

namespace {

constexpr int threads = 256;

__device__ void save_vertices(candidate_graph_GPU cg, const int *row,
                              unsigned mask, int *out) {
  while (mask) {
    const int pos = __ffs(mask) - 1;
    mask &= mask - 1;
    *out++ = cg.d_get_mapped_v(pos, row[pos]);
  }
}

__global__ void save_merge(candidate_graph_GPU cg, const int *rows, int count,
                           int len, unsigned mask, int width, const int *sorted,
                           const int *first_pass, int runs, const int *starts,
                           const unsigned long long *weights,
                           EnumerationFrontier previous,
                           EnumerationLayer *layer, int *out_starts,
                           int *vertices, int *parents,
                           unsigned long long *out_weights) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i == 0)
    *layer = {previous.layer, mask,        out_starts, vertices,
              parents,        out_weights, nullptr};
  if (i < runs) {
    out_starts[i] = starts[i];
    out_weights[i] = weights[i];
  }
  if (i == runs)
    out_starts[i] = count;
  if (i < count) {
    const int row = first_pass ? first_pass[sorted[i]] : sorted[i];
    if (parents)
      parents[i] = previous.group(row);
    if (mask)
      save_vertices(cg, rows + (size_t)row * len, mask,
                    vertices + (size_t)i * width);
  }
}

__global__ void save_fold_layout(EnumerationLayer *layer, EnumerationLayer desc,
                                 FoldLayout *layout, FoldLayout offsets) {
  *layer = desc;
  *layout = offsets;
}

} // namespace

void EnumerationStats::print() const {
  printf("ENUM_MEM retired_bytes=%zu retained_bytes=%zu "
         "metadata_bytes=%zu choice_bytes=%zu layers=%d fold_layers=%d "
         "parent_links=%zu refused_merges=%d refused_folds=%d "
         "alloc_ms=%.4f write_ms=%.4f\n",
         retired_bytes, retired_bytes + metadata_bytes + choice_bytes,
         metadata_bytes, choice_bytes, layers, fold_layers, parent_links,
         refused_merges, refused_folds, alloc_ms, write_ms);
}

EnumerationHistory::~EnumerationHistory() { release(); }

void EnumerationHistory::release() {
  for (auto *layer : layers_)
    cudaCheck(cudaFreeAsync(layer, gpu_mem::stream));
  layers_.clear();
  saved_mask_ = 0;
}

EnumerationLayer *EnumerationHistory::allocate(size_t bytes) {
  const auto start = algo_bench::Clock::now();
  EnumerationLayer *layer = nullptr;
  const cudaError_t error = cudaMallocAsync(&layer, bytes, gpu_mem::stream);
  const double ms = algo_bench::since_ms(start);
  stats_.alloc_ms += ms;
  if (algo_bench::enabled)
    algo_bench::search_cpu_ms += ms;
  if (error == cudaErrorMemoryAllocation) {
    cudaGetLastError();
    return nullptr;
  }
  cudaCheck(error);
  layers_.push_back(layer);
  return layer;
}

bool EnumerationHistory::merge(const candidate_graph_GPU &gpu, const int *rows,
                               int count, int len, unsigned live_mask,
                               int runs, const int *sorted,
                               const int *first_pass, const int *starts,
                               const unsigned long long *weights,
                               EnumerationFrontier &frontier) {
  // Previously saved positions (including folds) must not be written again
  // from the representative row, which no longer identifies their images.
  const unsigned mask = ((1u << len) - 1) & ~(live_mask | saved_mask_);
  const int width = __builtin_popcount(mask);
  const size_t vertex_count = (size_t)count * width;
  const size_t parent_count = frontier.layer ? count : 0;
  const size_t metadata_bytes = sizeof(EnumerationLayer) +
                                (size_t)runs * sizeof(unsigned long long) +
                                (runs + 1 + parent_count) * sizeof(int);
  EnumerationLayer *layer =
      allocate(metadata_bytes + vertex_count * sizeof(int));
  if (!layer) {
    // The input rows and their history still describe the complete frontier.
    stats_.refused_merges++;
    return false;
  }

  // One allocation per layer. Put the 64-bit weights before the int arrays.
  auto *out_weights = reinterpret_cast<unsigned long long *>(layer + 1);
  auto *out_starts = reinterpret_cast<int *>(out_weights + runs);
  int *vertices = out_starts + runs + 1;
  int *parents = frontier.layer ? vertices + vertex_count : nullptr;
  algo_bench::gpu_begin();
  save_merge<<<ceil_div(count, threads), threads, 0, gpu_mem::stream>>>(
      gpu, rows, count, len, mask, width, sorted, first_pass, runs, starts,
      weights, frontier, layer, out_starts, vertices, parents, out_weights);
  cudaCheck(cudaGetLastError());
  stats_.write_ms += algo_bench::gpu_end();

  frontier = {layer, nullptr};
  saved_mask_ |= mask;
  stats_.retired_bytes += vertex_count * sizeof(int);
  stats_.metadata_bytes += metadata_bytes;
  stats_.parent_links += parent_count;
  stats_.layers++;
  return true;
}

const EnumerationLayer *
EnumerationHistory::begin_fold(const candidate_graph &host,
                               const FoldPlan &plan, int count,
                               EnumerationFrontier previous, FoldOutput &out) {
  FoldLayout offsets{};
  int candidate_offset = 0;
  for (int p = 0; p < plan.start; p++)
    candidate_offset += host.cand_len[p];
  for (int t = 0; t < plan.m; t++) {
    offsets.candidate_offsets[t] = candidate_offset;
    candidate_offset += host.cand_len[plan.start + t];
    offsets.set_offsets[t + 1] =
        offsets.set_offsets[t] + 2 + __builtin_popcount(plan.s_mask[t]);
  }

  const int width = offsets.set_offsets[plan.m];
  const size_t choices = (size_t)count * width;
  const size_t parents = previous.layer ? count : 0;
  const size_t metadata_bytes = sizeof(EnumerationLayer) + sizeof(FoldLayout) +
                                (size_t)count * sizeof(unsigned long long) +
                                parents * sizeof(int);
  EnumerationLayer *layer = allocate(metadata_bytes + choices * sizeof(int));
  if (!layer) {
    stats_.refused_folds++;
    return nullptr;
  }

  out.width = width;
  out.weights = reinterpret_cast<unsigned long long *>(layer + 1);
  auto *layout = reinterpret_cast<FoldLayout *>(out.weights + count);
  out.choices = reinterpret_cast<int *>(layout + 1);
  out.parents = previous.layer ? out.choices + choices : nullptr;
  const unsigned mask = ((1u << plan.m) - 1) << plan.start;
  const EnumerationLayer desc{previous.layer, mask,        nullptr, out.choices,
                              out.parents,    out.weights, layout};
  algo_bench::gpu_begin();
  save_fold_layout<<<1, 1, 0, gpu_mem::stream>>>(layer, desc, layout, offsets);
  cudaCheck(cudaGetLastError());
  stats_.write_ms += algo_bench::gpu_end();

  saved_mask_ |= mask;
  stats_.choice_bytes += choices * sizeof(int);
  stats_.metadata_bytes += metadata_bytes;
  stats_.parent_links += parents;
  stats_.fold_layers++;
  return layer;
}
