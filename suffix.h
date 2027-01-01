#ifndef R2MATCH_SUFFIX_H
#define R2MATCH_SUFFIX_H

#include "candidate.h"
#include "graph.h"
#include "enumeration.h"
#include <algorithm>

// Aggregated tail of the matching order: the last k positions, counted in
// closed form instead of being enumerated.
//
// Every position of the tail is a pendant of the query: it has exactly one
// query neighbour, its anchor, which lies before the tail.  All candidates in
// the anchor's list therefore satisfy the pendant's query edges, and the number
// of ways to map the pendant is that list's length, minus the injectivity
// collisions with mapped vertices that carry its label (s_mask), cut to the
// list prefix the symmetry restriction allows (rel_mask; the list is sorted by
// data vertex).
//
// The pendants of one tail carry pairwise different labels.  Two of them can
// then never take the same data vertex and no automorphism relates them, so
// their counts are independent and a partial extends in (product of the
// per-pendant counts) ways.  k = 1 is the aggregated last position.
//
// AGG_MAX is the longest tail the suffix kernels are compiled for; the
// per-position lists in suffix_dfs.cu (AGG_REST, AGG_LENGTHS) follow it.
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

// Count all matches of the remaining query vertices (positions begin_len..n-1,
// vertex-at-a-time) starting from `count` partials stored as a flat array.
// The tail described by `agg` is aggregated.  The aggregate is evaluated when
// the position in front of the tail has been validated, so that position has
// to belong to the suffix: with begin_len >= agg.start the first
// begin_len + 1 - agg.start tail positions are enumerated like any other and
// only the rest is aggregated.
int r2match_dfs_blocks_per_sm(int nv, int begin_len, int agg_k, bool symmetric,
                           bool use_index = true);

ull r2match_launch_suffix_dfs(const candidate_graph_GPU &cg, const Graph_GPU &Q,
                           const int *d_begin_partials, int count,
                           int begin_len, unsigned label_mask,
                           unsigned backward_mask, bool sort_prefix = false,
                           int sample_stride = 1,
                           const AggPlan &agg = AggPlan(),
                           const unsigned long long *d_weights = nullptr,
                           bool use_index = true,
                           EnumerationFrontier history = {});

ull r2match_launch_suffix_dfs_sym(const candidate_graph_GPU &cg,
                               const Graph_GPU &Q, const int *d_begin_partials,
                               int count, int begin_len, unsigned label_mask,
                               unsigned backward_mask,
                               const unsigned int *d_partial_order,
                               bool sort_prefix = false, int sample_stride = 1,
                               const AggPlan &agg = AggPlan(),
                               const unsigned long long *d_weights = nullptr,
                               bool use_index = true,
                               EnumerationFrontier history = {});

#endif
