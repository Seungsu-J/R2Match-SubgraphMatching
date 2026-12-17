#ifndef ER_DEDUP_H
#define ER_DEDUP_H

// Two partials with the same live images have the same valid completions.
// The packed key covers mapped positions needed by later adjacency, injectivity,
// or symmetry constraints.

#define DEDUP_MAX_FIELDS 8
#define DEDUP_REFUSED (-1)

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

// Write one representative and the sum of input weights for each packed key.
// Null d_in_w means unit weights. Ignore outputs when the return value equals
// count. DEDUP_REFUSED means the pass could not produce an exact merge.
int er_dedup_apply(const int *d_in, const unsigned long long *d_in_w,
                       int count, int len, unsigned key_mask, int *d_out_rows,
                       unsigned long long *d_out_w, DedupWorkspace &ws,
                       int field_bits, float *elapsed_ms);

void er_dedup_fill_ones(unsigned long long *w, int n);

// Count distinct hashes for diagnostics, including keys too wide to merge exactly.
unsigned long long er_dedup_probe(const int *d_in, int count, int len,
                                      unsigned key_mask, int field_bits,
                                      unsigned long long *d_keys,
                                      unsigned long long *d_scratch,
                                      float *elapsed_ms);

#endif
