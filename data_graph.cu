#include "data_graph.h"
#include "filter.h"
#include "gpu_mem.h"
#include "helper.h"

#include <algorithm>
#include <climits>
#include <cuda_runtime.h>
#include <thread>

namespace {

template <typename T> void upload(T *&dst, const std::vector<T> &src) {
  const size_t bytes = std::max<size_t>(1, src.size()) * sizeof(T);
  cudaCheck(cudaMallocAsync(&dst, bytes, gpu_mem::stream));
  if (!src.empty())
    cudaCheck(cudaMemcpy(dst, src.data(), src.size() * sizeof(T),
                         cudaMemcpyHostToDevice));
}

// Runs fn(begin, end) over the positions [0, n), split into ranges of about
// equal adjacency size (`off` is the adjacency offset of every position).
//
// Small graphs are processed on the calling thread.  Measured, not derived:
// on github (578,006 adjacency entries) threads shorten the build from 31 to
// 23 ms, but the query that follows then runs about 20% slower in every host
// and device bucket (1.23 -> 1.5 ms).  The cause was not identified; keeping
// the calling thread busy instead of joining did not remove it.  From dblp
// (2.1M entries) upwards the query times are the same either way and the
// build is 2-2.7x faster with threads.
template <typename F>
void for_position_ranges(int n, const std::vector<int> &off, F fn) {
  int threads = (int)std::thread::hardware_concurrency();
  threads = std::max(1, std::min(threads, 16));
  if (off[n] < (1 << 20))
    threads = 1;
  if (threads == 1) {
    fn(0, n);
    return;
  }
  std::vector<int> cut(threads + 1, n);
  cut[0] = 0;
  for (int t = 1; t < threads; t++) {
    const int target = (int)((long long)off[n] * t / threads);
    cut[t] = (int)(std::lower_bound(off.begin(), off.begin() + n, target) -
                   off.begin());
  }
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++)
    pool.emplace_back(fn, cut[t], cut[t + 1]);
  for (std::thread &th : pool)
    th.join();
}

} // namespace

DataGraph::DataGraph(const Graph &G) {
  vcount = G.vcount();

  // Dense label ids, ascending by label value.
  std::vector<int> labels;
  labels.reserve(G.label_vertex_mapping_.size());
  for (const auto &kv : G.label_vertex_mapping_)
    labels.push_back(kv.first);
  std::sort(labels.begin(), labels.end());
  label_count = (int)labels.size();
  exact_sig = label_count <= 64;
  for (int i = 0; i < label_count; i++)
    label_id[labels[i]] = i;

  // Positions: vertices by (label, id).
  std::vector<int> vlabel(vcount);
  for (int v = 0; v < vcount; v++)
    vlabel[v] = label_id[G.label(v)];
  bucket_off.assign(label_count + 1, 0);
  for (int v = 0; v < vcount; v++)
    bucket_off[vlabel[v] + 1]++;
  for (int l = 0; l < label_count; l++) {
    max_bucket = std::max(max_bucket, bucket_off[l + 1]);
    bucket_off[l + 1] += bucket_off[l];
  }
  vertex_of.resize(vcount);
  pos_of.resize(vcount);
  {
    std::vector<int> fill(bucket_off.begin(), bucket_off.end() - 1);
    for (int v = 0; v < vcount; v++) {
      const int p = fill[vlabel[v]]++;
      vertex_of[p] = v;
      pos_of[v] = p;
    }
  }

  // Adjacency in positions, sorted, with its run directory and signatures.
  std::vector<int> adj_off(vcount + 1, 0);
  {
    size_t total = 0;
    for (int p = 0; p < vcount; p++) {
      total += G.adj_[vertex_of[p]].size();
      if (total > (size_t)INT_MAX) {
        fprintf(stderr, "DataGraph: adjacency does not fit 32-bit offsets\n");
        exit(1);
      }
      adj_off[p + 1] = (int)total;
    }
  }
  adj.resize(adj_off[vcount]);
  sig.resize(vcount);
  vrun.assign(vcount + 1, 0);

  // Calls emit(label, begin, end) for every run of position p; adj must
  // already hold the sorted neighbours of p.
  auto for_runs = [&](int p, auto emit) {
    const int end = adj_off[p + 1];
    int i = adj_off[p];
    while (i < end) {
      const int l = (int)(std::upper_bound(bucket_off.begin(), bucket_off.end(),
                                           adj[i]) -
                          bucket_off.begin()) -
                    1;
      const int limit = bucket_off[l + 1];
      int j = i + 1;
      while (j < end && adj[j] < limit)
        j++;
      emit(l, i, j);
      i = j;
    }
  };

  for_position_ranges(vcount, adj_off, [&](int begin, int end) {
    for (int p = begin; p < end; p++) {
      const std::vector<int> &nb = G.adj_[vertex_of[p]];
      int *out = adj.data() + adj_off[p];
      for (size_t i = 0; i < nb.size(); i++)
        out[i] = pos_of[nb[i]];
      std::sort(out, out + nb.size());
      int runs = 0;
      VertexSig s = {0ull, 0ull};
      for_runs(p, [&](int l, int i, int j) {
        runs++;
        s.any |= 1ull << (l & 63);
        if (j - i >= 2)
          s.two |= 1ull << (l & 63);
      });
      sig[p] = s;
      vrun[p + 1] = runs;
    }
  });
  for (int p = 0; p < vcount; p++)
    vrun[p + 1] += vrun[p];
  run_label.resize(vrun[vcount]);
  run_start.resize(vrun[vcount] + 1);
  for_position_ranges(vcount, adj_off, [&](int begin, int end) {
    for (int p = begin; p < end; p++) {
      int r = vrun[p];
      for_runs(p, [&](int l, int i, int) {
        run_label[r] = l;
        run_start[r] = i;
        r++;
      });
    }
  });
  run_start[vrun[vcount]] = adj_off[vcount];

  slot.assign(vcount, -1);

  upload(d_sig, sig);
  upload(d_vrun, vrun);
  upload(d_run_start, run_start);
  upload(d_adj, adj);
  upload(d_vertex_of, vertex_of);
  if (!exact_sig)
    upload(d_run_label, run_label);

  // Filter workspace.  A query vertex draws its candidates from one bucket, so
  // QVMAX rows of the largest bucket bound both the bitmap and the output; the
  // workspace never has to grow inside a query.
  const size_t row_words = ((size_t)std::max(1, max_bucket) + 31) / 32;
  bitmap_words = (size_t)QVMAX * row_words;
  out_capacity = (size_t)QVMAX * std::max(1, max_bucket);
  const size_t out_ints = (QVMAX + 1) + out_capacity;
  cudaCheck(cudaMallocAsync(&d_bitmap, bitmap_words * sizeof(unsigned),
                            gpu_mem::stream));
  cudaCheck(cudaMallocAsync(
      &d_block_sum, (bitmap_words / 256 + 1) * sizeof(int), gpu_mem::stream));
  cudaCheck(cudaMallocAsync(&d_changed, QVMAX * sizeof(int), gpu_mem::stream));
  cudaCheck(cudaMallocAsync(&d_out, out_ints * sizeof(int), gpu_mem::stream));
  cudaCheck(cudaMallocHost(&h_out, out_ints * sizeof(int)));
  cudaCheck(
      cudaMallocAsync(&d_ids, out_capacity * sizeof(int), gpu_mem::stream));

  gpu_filter_load();

  printf("Data graph index: %d labels, %zu runs, %zu adjacency entries, "
         "%.1f MB on the device\n",
         label_count, run_label.size(), adj.size(),
         ((vrun.size() + run_start.size() + adj.size() + vertex_of.size() +
           (exact_sig ? 0 : run_label.size()) + bitmap_words + out_ints +
           out_capacity) *
              4.0 +
          sig.size() * 16.0) /
             (1024.0 * 1024.0));
}

DataGraph::~DataGraph() {
  cudaFreeAsync(d_sig, gpu_mem::stream);
  cudaFreeAsync(d_vrun, gpu_mem::stream);
  cudaFreeAsync(d_run_label, gpu_mem::stream);
  cudaFreeAsync(d_run_start, gpu_mem::stream);
  cudaFreeAsync(d_adj, gpu_mem::stream);
  cudaFreeAsync(d_vertex_of, gpu_mem::stream);
  cudaFreeAsync(d_bitmap, gpu_mem::stream);
  cudaFreeAsync(d_block_sum, gpu_mem::stream);
  cudaFreeAsync(d_changed, gpu_mem::stream);
  cudaFreeAsync(d_out, gpu_mem::stream);
  cudaFreeAsync(d_ids, gpu_mem::stream);
  if (h_out)
    cudaFreeHost(h_out);
}
