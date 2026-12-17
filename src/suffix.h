#ifndef ER_SUFFIX_H
#define ER_SUFFIX_H

#include "candidate.h"
#include "graph.h"
#include <algorithm>

// The tail contains pendants with pairwise distinct labels and anchors before
// the tail. For each pendant, restrict its anchor list by symmetry and subtract
// same-label collisions. Multiply the independent counts.
#define AGG_MAX 8
struct AggPlan {
  int k = 0;                  // aggregated positions; 0: the tail is enumerated
  int start = -1;             // first aggregated position, n - k
  int a[AGG_MAX];             // anchor of position start + t
  unsigned s_mask[AGG_MAX];   // positions sharing its label
  unsigned rel_mask[AGG_MAX]; // positions ordered against it
  AggPlan() {
    for (int t = 0; t < AGG_MAX; t++) {
      a[t] = -1;
      s_mask[t] = 0;
      rel_mask[t] = 0;
    }
  }

  int first_tail_offset(int begin_len) const {
    return std::clamp(begin_len + 1 - start, 0, k);
  }
};

// Evaluate the tail after enumerating the preceding position. If begin_len
// overlaps the planned tail, enumerate enough of it to supply that position.
int er_dfs_blocks_per_sm(int nv, int begin_len, int agg_k, bool symmetric,
                           bool use_index = true);

ull er_launch_suffix_dfs(const candidate_graph_GPU &cg, const Graph_GPU &Q,
                           const int *d_begin_partials, int count,
                           int begin_len, unsigned label_mask,
                           unsigned backward_mask, bool sort_prefix = false,
                           int sample_stride = 1,
                           const AggPlan &agg = AggPlan(),
                           const unsigned long long *d_weights = nullptr,
                           bool use_index = true);

ull er_launch_suffix_dfs_sym(const candidate_graph_GPU &cg,
                               const Graph_GPU &Q, const int *d_begin_partials,
                               int count, int begin_len, unsigned label_mask,
                               unsigned backward_mask,
                               const unsigned int *d_partial_order,
                               bool sort_prefix = false, int sample_stride = 1,
                               const AggPlan &agg = AggPlan(),
                               const unsigned long long *d_weights = nullptr,
                               bool use_index = true);

#endif
