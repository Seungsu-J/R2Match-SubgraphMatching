#include "bench.h"
#include "candidate.h"
#include "filter.h"
#include "gpu_mem.h"
#include "graph.h"
#include "query_error.h"
#ifdef DFS_AGG_INDEX
#include "suffix.h"
#endif
#include <string>
#include <vector>

__constant__ int const_edge_offset[32 * 32];

#ifdef BITMAP_SET_INTERSECTION
__constant__ int bitmap_offset[32 * 32];
#endif

#ifdef DFS_AGG_INDEX
__constant__ size_t agg_index_offset[QVMAX * QVMAX];

size_t candidate_graph_GPU::prepare_agg_index(const candidate_graph &cg,
                                              const AggPlan &agg, int begin_len,
                                              const int *new_of) {
  int old_of[QVMAX];
  for (int u = 0; u < query_vertex_cnt; ++u)
    old_of[new_of ? new_of[u] : u] = u;

  size_t offsets[QVMAX * QVMAX] = {};
  std::vector<AggIndex> index;
  for (int t = agg.first_tail_offset(begin_len); t < agg.k; ++t) {
    const int u = agg.start + t;
    const int from_u = old_of[u];
    const int *target = cg.cand_pos[from_u];
    const int target_size = cg.cand_len[from_u];
    for (unsigned mask = agg.s_mask[t] | agg.rel_mask[t]; mask; mask &= mask - 1) {
      const int p = __builtin_ctz(mask);
      const int from_p = old_of[p];
      offsets[p * QVMAX + u] = index.size();
      const int *source = cg.cand_pos[from_p];
      int cutoff = 0;
      // Both candidate sets are sorted by data vertex ID. Encode the insertion
      // point in C(u) and whether the source vertex itself is in C(u).
      for (int i = 0; i < cg.cand_len[from_p]; ++i) {
        const int vertex = cg.D.vertex_of[source[i]];
        while (cutoff < target_size && cg.D.vertex_of[target[cutoff]] < vertex)
          ++cutoff;
        const bool exact =
            cutoff < target_size && cg.D.vertex_of[target[cutoff]] == vertex;
        index.push_back(static_cast<AggIndex>((unsigned(cutoff) << 1) | exact));
      }
    }
  }
  if (index.empty())
    return 0;
  const size_t bytes = index.size() * sizeof(AggIndex);
  cudaCheck(cudaMallocAsync(&d_agg_index, bytes, gpu_mem::stream));
  cudaCheck(cudaMemcpy(d_agg_index, index.data(), bytes, cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpyToSymbol(agg_index_offset, offsets, sizeof(offsets)));
  return index.size();
}
#endif

candidate_graph::candidate_graph(Graph &q, Graph &g, DataGraph &d,
                                 bool use_cpu_filter)
    : Q(q), G(g), D(d) {
  tot_cand_cnt = 0;
  query_vertex_cnt = Q.vcount();
  query_edge_cnt = Q.ecount();
  data_vertex_cnt = G.vcount();

  const FilterTiming ft =
      use_cpu_filter ? cpu_filter(Q, G, D) : gpu_filter(Q, D);
  if (algo_bench::enabled) {
    algo_bench::filter_ms = ft.host_ms + ft.device_ms;
    algo_bench::filter_gpu_ms = ft.device_ms;
  } else {
    printf("# Candidate Filtering (%s), time (ms): %.4f (host %.4f, device "
           "%.4f)\n",
           use_cpu_filter ? "cpu" : "gpu", ft.host_ms + ft.device_ms,
           ft.host_ms, ft.device_ms);
  }

  build_candidate_graph();
}

void candidate_graph::build_candidate_graph() {
  const auto t0 = algo_bench::Clock::now();
  cand_set_max_len = 0;
  tot_cand_cnt = 0;

  cand_len.resize(query_vertex_cnt);
  cand_pos.resize(query_vertex_cnt);
  for (int i = 0; i < query_vertex_cnt; i++) {
    cand_len[i] = D.out_offsets()[i + 1] - D.out_offsets()[i];
    cand_pos[i] = D.out_positions() + D.out_offsets()[i];
    tot_cand_cnt += cand_len[i];
    if (cand_len[i] > cand_set_max_len) {
      cand_set_max_len = cand_len[i];
    }
  }

  if (!algo_bench::enabled) {
    for (int i = 0; i < query_vertex_cnt; i++)
      std::cout << "|C(" << i << ")| = " << cand_len[i] << std::endl;
    std::cout << "Total number of candidates: " << tot_cand_cnt << std::endl;
    std::cout << "Maximal size of candidate set: " << cand_set_max_len
              << std::endl;
  }

#ifdef SHORT_CANDIDATE_SET
  if (cand_set_max_len > SHRT_MAX) {
    throw QueryError(
        "a candidate set has " + std::to_string(cand_set_max_len) +
        " vertices, which exceeds the maximum value of a `short` (" +
        std::to_string(SHRT_MAX) +
        "); rebuild with -DWIDE_CANDIDATE=ON (32-bit candidate indices)");
  }
#endif

  // Candidate graph on the host, in index positions.  For a query edge
  // (u1, u2), u1 < u2, and a candidate v of u1, the list is N(v) restricted to
  // C(u2), as candidate indices of u2.  Every candidate of u2 carries u2's
  // label, so only the run of N(v) with that label is walked; it is sorted by
  // position, hence the list comes out sorted by candidate index.  D.slot maps
  // a position to its index in C(u2) while the edge is processed (-1
  // otherwise); only the bucket of u2's label is touched.
  h_cg_offset.reserve(1e6);
  h_cg_array.reserve(1e6);

  for (int u1 = 0; u1 < query_vertex_cnt; u1++) {
    for (int u2 : Q.adj_[u1]) {
      if (u1 >= u2) {
        continue;
      }
      const int tmp = h_cg_offset.size();
      h_edge_offset[u1 * query_vertex_cnt + u2] = tmp;
      h_cg_offset.resize(tmp + cand_len[u1] + 1);
      int *start = h_cg_offset.data() + tmp;

      const int *c2 = cand_pos[u2];
      const int len2 = cand_len[u2];
      for (int i = 0; i < len2; i++)
        D.slot[c2[i]] = i;
      const int l2 = D.dense_label(Q.label(u2));

      int vi = 0;
      for (; vi < cand_len[u1]; vi++) {
        const int p = cand_pos[u1][vi];
        start[vi] = h_cg_array.size();
        const int r = l2 >= 0 ? D.find_run(p, l2) : -1;
        if (r < 0)
          continue;
        const int *nb = D.adj.data() + D.run_start[r];
        const int *nb_end = D.adj.data() + D.run_start[r + 1];
        for (; nb != nb_end; ++nb) {
          const int s = D.slot[*nb];
          if (s >= 0)
            h_cg_array.push_back(s);
        }
      }
      start[vi] = h_cg_array.size();

      for (int i = 0; i < len2; i++)
        D.slot[c2[i]] = -1;
    }
  }

  const double ms = algo_bench::since_ms(t0);
  if (algo_bench::enabled)
    algo_bench::cgbuild_ms = ms;
  else
    printf("# Build Candidate Graph, time (ms): %.4f (host)\n", ms);
}

candidate_graph_GPU::candidate_graph_GPU(const candidate_graph &cg) {
  int V = cg.query_vertex_cnt;
  this->query_vertex_cnt = cg.query_vertex_cnt;
  this->data_vertex_cnt = cg.data_vertex_cnt;

  int *h_cand_offset = (int *)malloc(sizeof(int) * (V + 1));
  h_cand_offset[0] = 0;
  h_cand_offset[V] = cg.tot_cand_cnt;
  for (int i = 1; i < V; i++) {
    h_cand_offset[i] = h_cand_offset[i - 1] + cg.cand_len[i - 1];
  }
  cudaCheck(
      cudaMallocAsync(&d_cand_offset, (V + 1) * sizeof(int), gpu_mem::stream));
  cudaCheck(cudaMemcpy(d_cand_offset, h_cand_offset, (V + 1) * sizeof(int),
                       cudaMemcpyHostToDevice));

  // The vertex ids of the candidates never left the device: the filter keeps
  // them in the DataGraph workspace in exactly this layout.
  cudaCheck(cudaMallocAsync(&d_cand_set,
                            std::max(1, cg.tot_cand_cnt) * sizeof(int),
                            gpu_mem::stream));
  if (cg.tot_cand_cnt > 0)
    cudaCheck(cudaMemcpy(d_cand_set, cg.D.d_ids, cg.tot_cand_cnt * sizeof(int),
                         cudaMemcpyDeviceToDevice));

  for (int i = 0; i < V; i++) {
    h_cand_offset[i] = ceil_div(h_cand_offset[i + 1] - h_cand_offset[i], 32);
  }
  cudaCheck(cudaMallocAsync(&d_cand_len_32, V * sizeof(int), gpu_mem::stream));
  cudaCheck(cudaMemcpy(d_cand_len_32, h_cand_offset, V * sizeof(int),
                       cudaMemcpyHostToDevice));

  free(h_cand_offset);
  printf("Candidate set moved to GPU.\n");

  cudaCheck(cudaMemcpyToSymbol(const_edge_offset, cg.h_edge_offset,
                               cg.query_vertex_cnt * cg.query_vertex_cnt *
                                   sizeof(int)));
  cudaCheck(cudaMallocAsync(
      &d_cg_array, sizeof(CandLen_t) * cg.h_cg_array.size(), gpu_mem::stream));

#ifdef SHORT_CANDIDATE_SET
  cudaCheck(cudaMemcpy(d_cg_array, intVectorToShortVector(cg.h_cg_array).data(),
                       sizeof(short) * cg.h_cg_array.size(),
                       cudaMemcpyHostToDevice));
#else
  cudaCheck(cudaMemcpy(d_cg_array, cg.h_cg_array.data(),
                       sizeof(int) * cg.h_cg_array.size(),
                       cudaMemcpyHostToDevice));
#endif

  cudaCheck(cudaMallocAsync(&d_cg_offset, cg.h_cg_offset.size() * sizeof(int),
                            gpu_mem::stream));
  cudaCheck(cudaMemcpy(d_cg_offset, cg.h_cg_offset.data(),
                       cg.h_cg_offset.size() * sizeof(int),
                       cudaMemcpyHostToDevice));

  std::cout << "Total number of candidate edges in the candidate graph: "
            << cg.h_cg_array.size() << std::endl;

#ifdef BITMAP_SET_INTERSECTION
  std::vector<int> h_bitmap_array;
  std::vector<int> h_bitmap_offset(32 * 32);

  for (int u0 = 0; u0 < cg.query_vertex_cnt; u0++) {
    for (int u1 : cg.Q.adj_[u0]) {
      if (u0 >= u1) {
        continue;
      }
      // for each query edge (u0, u1) where u0 < u1

      int bit_len = ceil_div(cg.cand_len[u1], 32);

      h_bitmap_offset[u0 * cg.query_vertex_cnt + u1] = h_bitmap_array.size();
      h_bitmap_array.resize(h_bitmap_array.size() +
                            bit_len * cg.cand_len[u0]);

      // for each candidate of u0
      for (int vi = 0; vi < cg.cand_len[u0]; vi++) {
        int start_offset =
            h_bitmap_offset[u0 * cg.query_vertex_cnt + u1] + vi * bit_len;

        int this_set_len = 0;
        int *this_set = cg.h_get_candidates(u0, u1, vi, this_set_len);
        for (int i_ = 0; i_ < this_set_len; i_++) {
          int tmp = this_set[i_];
          h_bitmap_array[start_offset + tmp / 32] |= (1 << (tmp % 32));
        }
      }
    }
  }

  cudaCheck(cudaMallocAsync(&bitmap_array, h_bitmap_array.size() * sizeof(int),
                            gpu_mem::stream));
  cudaCheck(cudaMemcpy(bitmap_array, h_bitmap_array.data(),
                       h_bitmap_array.size() * sizeof(int),
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpyToSymbol(bitmap_offset, h_bitmap_offset.data(),
                               32 * 32 * sizeof(int)));
#endif

  int _cand_set_size = cg.tot_cand_cnt * sizeof(int);
  int _cand_offset_size = (V + 1) * sizeof(int);
  int _cg_offset_size = cg.h_cg_offset.size() * sizeof(int);
  int _cg_array_size = cg.h_cg_array.size() * sizeof(CandLen_t);
  int _edge_offset_size = 32 * 32 * sizeof(int);
  int _bitmap_offset_size = 0;
  int _bitmap_array_size = 0;

#ifdef BITMAP_SET_INTERSECTION
  _bitmap_offset_size = 32 * 32 * sizeof(int);
  _bitmap_array_size = h_bitmap_array.size() * sizeof(int);
#endif
  int total_size = _cand_set_size + _cand_offset_size + _cg_offset_size +
                   _cg_array_size + _edge_offset_size + _bitmap_offset_size +
                   _bitmap_array_size;

  printf("+------------------------------+---------------+\n");
  printf("| Memory Allocation Details    | Size (bytes)  |\n");
  printf("+------------------------------+---------------+\n");
  printf("| Candidate Set                | %-13d |\n", _cand_set_size);
  printf("| Candidate Offset             | %-13d |\n", _cand_offset_size);
  printf("| Edge Offset                  | %-13d |\n", _edge_offset_size);
  printf("| Candidate Graph Offset       | %-13d |\n", _cg_offset_size);
  printf("| Candidate Graph Array        | %-13d |\n", _cg_array_size);
  printf("| Bitmap Offset                | %-13d |\n", _bitmap_offset_size);
  printf("| Bitmap Array                 | %-13d |\n", _bitmap_array_size);
  printf("+------------------------------+---------------+\n");
  printf("| Total (bytes)                | %-13d |\n", total_size);
  if (total_size < 1024 * 1024) {
    printf("| Total (KB)                   | %-13.2f |\n", total_size / 1024.0);
  } else {
    printf("| Total (MB)                   | %-13.2f |\n",
           total_size / 1024.0 / 1024.0);
  }
  printf("+------------------------------+---------------+\n");
}


void candidate_graph_GPU::renumber(const candidate_graph &cg,
                                   const std::vector<int> &new_of) {
  const int V = cg.query_vertex_cnt;
  // The tables as the constructor wrote them, moved to the new numbers.
  std::vector<int> off(V + 1), len32(V), edge(V * V, 0);
  off[V] = cg.tot_cand_cnt;
  int at = 0;
  for (int u = 0; u < V; u++) {
    off[new_of[u]] = at;
    len32[new_of[u]] = ceil_div(cg.cand_len[u], 32);
    at += cg.cand_len[u];
  }
  // An entry of a per-edge table is meaningful for a query edge (u1, u2),
  // u1 < u2, only; the others are moved along and never read.
  for (int u1 = 0; u1 < V; u1++) {
    for (int u2 = 0; u2 < V; u2++)
      edge[new_of[u1] * V + new_of[u2]] = cg.h_edge_offset[u1 * V + u2];
  }
  cudaCheck(cudaMemcpy(d_cand_offset, off.data(), (V + 1) * sizeof(int),
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(d_cand_len_32, len32.data(), V * sizeof(int),
                       cudaMemcpyHostToDevice));
  cudaCheck(
      cudaMemcpyToSymbol(const_edge_offset, edge.data(), V * V * sizeof(int)));
#ifdef BITMAP_SET_INTERSECTION
  // Same walk as the constructor: the rows of edge (u0, u1) follow those of
  // the edges before it.
  std::vector<int> bmp(32 * 32, 0);
  int rows = 0;
  for (int u0 = 0; u0 < V; u0++) {
    for (int u1 : cg.Q.adj_[u0]) {
      if (u0 >= u1)
        continue;
      bmp[new_of[u0] * V + new_of[u1]] = rows;
      rows += ceil_div(cg.cand_len[u1], 32) * cg.cand_len[u0];
    }
  }
  cudaCheck(
      cudaMemcpyToSymbol(bitmap_offset, bmp.data(), 32 * 32 * sizeof(int)));
#endif
}
