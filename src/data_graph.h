#ifndef ER_DATA_GRAPH_H
#define ER_DATA_GRAPH_H

#include "graph.h"
#include "params.h"
#include <unordered_map>
#include <vector>

// Vertices are ordered by (label, id). Each label occupies one contiguous bucket.
// Adjacency stores positions in that order, grouped into runs by neighbor label.
// A run's length gives the neighbor-label frequency. The any/two signatures are
// exact for up to 64 labels and only reject candidates when labels alias.
class DataGraph {
public:
  struct VertexSig {
    unsigned long long any;
    unsigned long long two;
  };

  int vcount = 0;
  int label_count = 0;
  bool exact_sig = false; // label_count <= 64
  int max_bucket = 0;

  std::unordered_map<int, int> label_id; // label value -> dense id
  std::vector<int> bucket_off;           // label_count + 1, in positions
  std::vector<int> vertex_of;            // position -> vertex id
  std::vector<int> pos_of;               // vertex id -> position
  std::vector<VertexSig> sig;            // |V|
  std::vector<int> vrun;                 // |V| + 1
  std::vector<int> run_label;            // R
  std::vector<int> run_start;            // R + 1
  std::vector<int> adj;                  // 2|E|, positions
  // Scratch for the candidate-graph construction: position -> index in the
  // candidate set being probed, -1 elsewhere.  Always restored to -1.
  std::vector<int> slot;

  VertexSig *d_sig = nullptr;
  int *d_vrun = nullptr;
  int *d_run_label = nullptr; // only uploaded when !exact_sig
  int *d_run_start = nullptr;
  int *d_adj = nullptr;
  int *d_vertex_of = nullptr;

  // Fixed filter workspace (allocated here, reused by every query).
  unsigned *d_bitmap = nullptr; // candidate rows, one bit per bucket vertex
  int *d_block_sum = nullptr;   // per-block popcounts for the compaction
  int *d_changed = nullptr;     // QVMAX: last step that shrank each row
  size_t bitmap_words = 0;

  // d_out and its pinned host mirror hold QVMAX + 1 offsets followed by sorted
  // candidate positions. The search kernels read the corresponding IDs from d_ids.
  int *d_out = nullptr;
  int *h_out = nullptr;
  int *d_ids = nullptr;
  size_t out_capacity = 0; // candidates

  const int *out_offsets() const { return h_out; }
  const int *out_positions() const { return h_out + (QVMAX + 1); }
  int *d_out_positions() const { return d_out + (QVMAX + 1); }

  explicit DataGraph(const Graph &G);
  ~DataGraph();
  DataGraph(const DataGraph &) = delete;
  DataGraph &operator=(const DataGraph &) = delete;

  // Dense id of a label value, or -1 when no data vertex carries it.
  int dense_label(int label) const {
    auto it = label_id.find(label);
    return it == label_id.end() ? -1 : it->second;
  }

  // Run of position p holding its neighbours with dense label l, or -1.
  int find_run(int p, int l) const {
    if (exact_sig) {
      const unsigned long long any = sig[p].any;
      if (!((any >> l) & 1ull))
        return -1;
      return vrun[p] + __builtin_popcountll(any & ((1ull << l) - 1ull));
    }
    int lo = vrun[p], hi = vrun[p + 1];
    while (lo < hi) {
      int mid = (lo + hi) >> 1;
      if (run_label[mid] < l)
        lo = mid + 1;
      else
        hi = mid;
    }
    return (lo < vrun[p + 1] && run_label[lo] == l) ? lo : -1;
  }
};

#endif
