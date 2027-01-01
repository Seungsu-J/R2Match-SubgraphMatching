#ifndef R2MATCH_DEDUP_H
#define R2MATCH_DEDUP_H

// Frontier deduplication (ported from FSSM-DST's frontier dedup).
//
// Two prefix partials that agree on every *live* mapped position have the same
// remaining search, so one of them can stand for the whole group if its count
// is scaled by the group size.  A mapped position is live when an unmapped
// position can still observe it:
//
//   Adj  : an edge connects it to an unmapped position (the search probes it),
//   Lab  : an unmapped position carries the same label (injectivity forbids
//          reusing its data vertex),
//   Sym  : the automorphism restriction orders an unmapped position against it.
//
// Any other mapped position is dead: no completion below can depend on it,
// which is why different histories with the same live images are the same
// subproblem.
//
// The key packs the *candidate index* of each live position, 15 bits each.  The
// candidate set of a query position is capped at SHRT_MAX by
// SHORT_CANDIDATE_SET, and it is fixed, so equal indices mean equal data
// vertices.  Four live positions fit in one 64-bit word and eight in two, which
// is wider than a data-vertex-id packing (22-24 bits each) could reach.
//
// Refused when more than eight positions are live: with a wider key the search
// is essentially the whole mapping and no two partials collapse anyway.

// Field width is chosen at runtime (see r2match_dedup_apply), so a wide-key
// build with int candidate indices still packs exactly.
#define DEDUP_MAX_FIELDS 8
#define DEDUP_REFUSED (-1)

class EnumerationHistory;
class candidate_graph_GPU;
struct EnumerationFrontier;

// Persistent device scratch.  Grown on demand; `reset()` frees everything.
struct DedupWorkspace {
  int capacity = 0;
  int *d_vals = nullptr;   // sorted task ids
  int *d_vals_b = nullptr; // sort ping-pong
  int *d_head = nullptr;   // run-head flags
  int *d_runid = nullptr;  // inclusive scan of head
  int *d_starts = nullptr; // per run: position in the sorted order
  int *d_reps = nullptr;   // per run: representative row index
  int *d_pos = nullptr;    // two-word order: first-pass position
  unsigned long long *d_wsorted = nullptr; // multiplicities in sorted order
  unsigned long long *d_wscan = nullptr;   // inclusive scan of d_wsorted
  unsigned long long *d_k0 = nullptr;
  unsigned long long *d_k0_b = nullptr;
  unsigned long long *d_k1 = nullptr;
  unsigned long long *d_k1_b = nullptr;
  void *d_temp = nullptr;
  size_t temp_bytes = 0;

  bool reserve(int n);
  void reset();
};

// Collapse the `count` rows of `d_in` (each `len` candidate indices) by the key
// over `key_mask` positions, writing the representative rows to `d_out_rows`
// and their multiplicities to `d_out_w`.  Returns the number of distinct keys
// (U), or DEDUP_REFUSED when the key is too wide for an exact 64/128-bit
// packing.  When U == count nothing collapsed and the outputs must be ignored.
// `d_in_w` is the multiplicity of every input row (nullptr: all 1).  The output
// multiplicity of a representative is the *sum* over its group, so repeated
// levels compose.  Weights are 64-bit: after a few levels the frontier can
// stand for more than 2^32 raw partials (dblp Q_65 reaches 4.6e10), and a
// 32-bit prefix sum silently wraps.
int r2match_dedup_apply(const int *d_in, const unsigned long long *d_in_w,
                       int count, int len, unsigned key_mask, int *d_out_rows,
                       unsigned long long *d_out_w, DedupWorkspace &ws,
                       int field_bits, float *elapsed_ms,
                       EnumerationHistory *history, EnumerationFrontier &frontier,
                       const candidate_graph_GPU &cg);

// Debug helper: set every weight to 1, so the weighted DFS path can be run on
// an undeduplicated frontier (its count must then equal the unweighted one).
void r2match_dedup_fill_ones(unsigned long long *w, int n);

// Fills `keys` with a 64-bit hash of the dedup key of every partial, sorts
// them, and returns the number of distinct keys.  Probe only: it reports reuse
// for keys wider than the exact packing supports.
unsigned long long r2match_dedup_probe(const int *d_in, int count, int len,
                                      unsigned key_mask, int field_bits,
                                      unsigned long long *d_keys,
                                      unsigned long long *d_scratch,
                                      float *elapsed_ms);

#endif
