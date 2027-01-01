#ifndef R2MATCH_BFS_H
#define R2MATCH_BFS_H

#include "candidate.h"
#include "enumeration.h"

// The BFS prefix extends every partial by one query vertex per level
// (vertex-at-a-time).  Query vertices are renumbered by the matching order, so
// the current partial length equals the position being matched.

#define R2MATCH_MAXV 16

struct LevelMeta {
  int u;   // position being matched
  int nbu; // number of mapped backward neighbours of u
  int bu[R2MATCH_MAXV];
};

// Expand the `count` partials of `d_in` (rows of `len` candidate indices, with
// optional 64-bit multiplicities `d_in_w`) by position meta.u.  A non-last
// level appends rows to `d_out` (and their multiplicities to `d_out_w`) and
// counts them in `d_out_count`, which can exceed `cap` when the level does not
// fit; the last level only accumulates the weighted match count in `d_match`.
void r2match_launch_level(const candidate_graph_GPU &cg, const LevelMeta &meta,
                       const int *d_in, const unsigned long long *d_in_w,
                       int count, int len, int *d_out,
                       unsigned long long *d_out_w, int *d_out_count,
                       int out_len, int cap, int blocks, int last,
                       unsigned long long *d_match,
                       const unsigned int *partial_order = nullptr,
                       EnumerationFrontier history = {},
                       int *d_out_groups = nullptr);

// Aggregation in the BFS.  A position whose query vertex is a pendant (one
// neighbour, its anchor, mapped earlier) and whose image no later position
// observes -- no later position carries its label and no symmetry relation
// leads from it to a later one -- does not have to be enumerated: the number
// of ways to map it below a partial is the length of the anchor's candidate
// list, cut to the prefix the symmetry restriction allows (rel_mask) and
// minus the collisions with mapped vertices of its label (s_mask).  That is
// the closed form the DFS suffix uses for its tail (suffix.h); here it is
// applied to the rows of the frontier.
//
// A FoldPlan describes a run of such positions, start .. start + m - 1.  The
// anchors and the mask positions all lie in front of the run.
struct FoldPlan {
  int m;
  int start;
  int a[R2MATCH_MAXV];             // anchor of position start + t
  unsigned s_mask[R2MATCH_MAXV];   // earlier positions sharing its label
  unsigned rel_mask[R2MATCH_MAXV]; // earlier positions ordered against it
};

// Folds the run into the multiplicities: every partial of `d_in` (rows of
// `len` == plan.start candidate indices) has its multiplicity multiplied by
// the number of ways to map the run.  With last == 0 the partials that still
// have a completion are appended to `d_out` as rows of len + m indices (the
// run's columns hold index 0; nothing reads them) with the new multiplicity
// in `d_out_w`; the output never has more rows than the input.  With
// last == 1 the run ends the order and the multiplicities are added to
// `d_match`.
void r2match_launch_fold(const candidate_graph_GPU &cg, const FoldPlan &plan,
                      const int *d_in, const unsigned long long *d_in_w,
                      int count, int len, int *d_out,
                      unsigned long long *d_out_w, int *d_out_count, int cap,
                      int blocks, int last, unsigned long long *d_match,
                      EnumerationFrontier history = {}, FoldOutput folded = {});

// The last enumerated level, fused with the run behind it: expands the
// partials by position meta.u == plan.start - 1 like a last level, and adds
// (multiplicity) x (ways to map the run below the extended partial) to
// `d_match` for every extension.  Nothing is materialised.  One warp per
// partial, one lane per candidate.  (One thread per partial was tried for
// large frontiers, where the lists are short: fastest on half of them, but up
// to 3x slower than this kernel on skewed ones and slower in total.)
void r2match_launch_front(const candidate_graph_GPU &cg, const LevelMeta &meta,
                       const FoldPlan &plan, const int *d_in,
                       const unsigned long long *d_in_w, int count, int len,
                       int blocks, unsigned long long *d_match,
                       const unsigned int *partial_order = nullptr,
                       EnumerationFrontier history = {});

#endif
