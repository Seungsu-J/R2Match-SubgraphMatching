#ifndef ER_BFS_H
#define ER_BFS_H

#include "candidate.h"

// Query vertex IDs are matching-order positions.

#define ER_MAXV 16

struct LevelMeta {
  int u;   // position being matched
  int nbu; // number of mapped backward neighbours of u
  int bu[ER_MAXV];
};

// A nonfinal level writes rows up to cap, but d_out_count can exceed cap.
// The final level only accumulates the weighted count.
void er_launch_level(const candidate_graph_GPU &cg, const LevelMeta &meta,
                       const int *d_in, const unsigned long long *d_in_w,
                       int count, int len, int *d_out,
                       unsigned long long *d_out_w, int *d_out_count,
                       int out_len, int cap, int blocks, int last,
                       unsigned long long *d_match,
                       const unsigned int *partial_order = nullptr);

// A foldable pendant has an already mapped anchor and no later same-label or
// symmetry dependencies. The anchors and both masks precede the entire run.
struct FoldPlan {
  int m;
  int start;
  int a[ER_MAXV];             // anchor of position start + t
  unsigned s_mask[ER_MAXV];   // earlier positions sharing its label
  unsigned rel_mask[ER_MAXV]; // earlier positions ordered against it
};

// Multiply each input weight by the run's count. A nonfinal fold emits only
// surviving rows and uses zero placeholders for the unread pendant columns.
void er_launch_fold(const candidate_graph_GPU &cg, const FoldPlan &plan,
                      const int *d_in, const unsigned long long *d_in_w,
                      int count, int len, int *d_out,
                      unsigned long long *d_out_w, int *d_out_count, int cap,
                      int blocks, int last, unsigned long long *d_match);

// Enumerate the position before the fold and add its weighted count directly.
// The expanded frontier is never written.
void er_launch_front(const candidate_graph_GPU &cg, const LevelMeta &meta,
                       const FoldPlan &plan, const int *d_in,
                       const unsigned long long *d_in_w, int count, int len,
                       int blocks, unsigned long long *d_match,
                       const unsigned int *partial_order = nullptr);

#endif
