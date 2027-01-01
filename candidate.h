#ifndef CANDIDATE_H
#define CANDIDATE_H

#include "data_graph.h"
#include "gpu_mem.h"
#include "graph.h"
#include "helper.h"
#include "params.h"
#include <queue>

#ifdef DFS_AGG_INDEX
#include <type_traits>
using AggIndex = std::make_unsigned_t<CandLen_t>;
struct AggPlan;
extern __constant__ size_t agg_index_offset[QVMAX * QVMAX];
#endif

extern __constant__ int const_edge_offset[32 * 32];

#ifdef BITMAP_SET_INTERSECTION
extern __constant__ int bitmap_offset[32 * 32];
#endif

class candidate_graph {
public:
  Graph &Q, &G;
  DataGraph &D;

  // Candidate sets, as the filter leaves them in the DataGraph workspace.
  // cand_pos[u] points at the cand_len[u] candidates of query vertex u as
  // positions of the index, ascending (which is ascending vertex id).  Their
  // vertex ids are on the device only (D.d_ids, same order).
  std::vector<int> cand_len;
  std::vector<const int *> cand_pos;

  int tot_cand_cnt;
  int cand_set_max_len;

  int query_vertex_cnt;
  int query_edge_cnt;
  int data_vertex_cnt;

  int h_edge_offset[32 * 32];
  std::vector<int> h_cg_array;
  std::vector<int> h_cg_offset;

  // Filters the candidates (on the device, or with the host reference filter
  // when use_cpu_filter is set) and builds the candidate graph.
  candidate_graph(Graph &q, Graph &g, DataGraph &d, bool use_cpu_filter);

  void build_candidate_graph();

  ~candidate_graph() {}

  int *h_get_candidates(int u1, int u2, int i, int &len) const {
    int *start =
        (int *)h_cg_offset.data() + h_edge_offset[u1 * query_vertex_cnt + u2];
    len = start[i + 1] - start[i];
    return (int *)h_cg_array.data() + start[i];
  }
};

class candidate_graph_GPU {
public:
  int *d_cand_set;
  int *d_cand_offset;
  int *d_cand_len_32;

  int query_vertex_cnt;
  int data_vertex_cnt;

  int *d_cg_offset;
  CandLen_t *d_cg_array;

#ifdef BITMAP_SET_INTERSECTION
  int *bitmap_array;
#endif
#ifdef DFS_AGG_INDEX
  AggIndex *d_agg_index = nullptr;

  // One row per (mapped position, pendant) pair needed by the suffix tail.
  size_t prepare_agg_index(const candidate_graph &cg, const AggPlan &agg,
                           int begin_len, const int *new_of);

  __device__ __forceinline__ unsigned agg_index(int p, int u, CandLen_t ci) const {
    return d_agg_index[agg_index_offset[p * QVMAX + u] + ci];
  }
#endif

public:
  candidate_graph_GPU(const candidate_graph &cg);

  // Renumbers the query vertices on the device: vertex u of `cg`, the host
  // graph this object was built from, becomes new_of[u].  Only the tables
  // indexed by query vertex are rewritten; the candidate sets and the
  // candidate lists stay where they are.  That is enough exactly when the
  // renumbering keeps the order of the two endpoints of every query edge,
  // because a list is stored for the direction (smaller, larger) only; the
  // caller has to guarantee it.  After the call the candidate-set offsets are
  // no longer ascending, so the size of a set must not be taken from two
  // consecutive offsets (the BFS level kernel does that for position 0): the
  // renumbered graph is for the DFS suffix.  Can be called once.
  //
  // (This class is a kernel argument, so it cannot hold the host tables
  // itself; they are derived from `cg` again.)
  void renumber(const candidate_graph &cg, const std::vector<int> &new_of);

  __device__ __forceinline__ CandLen_t *
  d_get_candidates(char u1, char u2, CandLen_t i, CandLen_t &len) const {
    int *start = d_cg_offset + const_edge_offset[u1 * query_vertex_cnt + u2];
    len = start[i + 1] - start[i];
    return d_cg_array + start[i];
  }

  __device__ __forceinline__ int
  d_get_candidates_offset(char u1, char u2, CandLen_t i, CandLen_t &len) const {
    int *start = d_cg_offset + const_edge_offset[u1 * query_vertex_cnt + u2];
    len = start[i + 1] - start[i];
    return start[i];
  }

  __device__ __forceinline__ int d_get_mapped_v(char u, CandLen_t i) const {
    int *cand_u = d_cand_set + d_cand_offset[u];
    return cand_u[i];
  }

#ifdef BITMAP_SET_INTERSECTION
  __device__ __forceinline__ bool
  d_check_existence(char u1, char u2, CandLen_t i, CandLen_t j) const {
    int bit_len = d_cand_len_32[u2];
    int *start =
        bitmap_array + bitmap_offset[u1 * query_vertex_cnt + u2] + i * bit_len;
    return start[j / 32] & (1u << (j % 32));
  }
#endif

  void deallocate() {
    cudaCheck(cudaFreeAsync(d_cand_set, gpu_mem::stream));
    cudaCheck(cudaFreeAsync(d_cand_offset, gpu_mem::stream));
    cudaCheck(cudaFreeAsync(d_cand_len_32, gpu_mem::stream));
    cudaCheck(cudaFreeAsync(d_cg_offset, gpu_mem::stream));
    cudaCheck(cudaFreeAsync(d_cg_array, gpu_mem::stream));
#ifdef BITMAP_SET_INTERSECTION
    cudaCheck(cudaFreeAsync(bitmap_array, gpu_mem::stream));
#endif
#ifdef DFS_AGG_INDEX
    if (d_agg_index)
      cudaCheck(cudaFreeAsync(d_agg_index, gpu_mem::stream));
#endif
  }
};

#endif
