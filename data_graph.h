#ifndef R2MATCH_DATA_GRAPH_H
#define R2MATCH_DATA_GRAPH_H

#include "graph.h"
#include "params.h"
#include <unordered_map>
#include <vector>

// Query-independent index of the data graph, built once at load time and
// mirrored on the device.  It replaces the per-vertex label-frequency hash
// maps (Graph::nlf_) that the CPU filter probes.
//
// Positions.  The vertices are renumbered by (label, id); the rank of a vertex
// in that order is its *position*.  The vertices of one label are then one
// contiguous range of positions (its bucket), in ascending id order, so
//   - a query vertex draws its candidates from one position range, and a
//     candidate bitmap only needs one bit per vertex of that range;
//   - ascending positions inside a bucket are ascending vertex ids.
// Everything below is indexed by position, and the adjacency holds positions.
//
// Runs.  The adjacency of a vertex is sorted by position, which makes it
// sorted by (label of the neighbour, neighbour id), and is cut into runs of
// equal label:
//
//   adj[run_start[r] .. run_start[r + 1])   neighbours with label run_label[r]
//   vrun[p] .. vrun[p + 1]                   the runs of position p, by label
//
// The neighbours of a vertex with a given label are one contiguous, id-sorted
// range, and the number of them (the NLF entry) is the length of a run.
//
// Signatures.  sig[p].any has bit (l mod 64) set when p has a neighbour with
// dense label l, sig[p].two when it has at least two.  With at most 64 labels
// (`exact_sig`) the bits are exact, so
//   - "at least 1" and "at least 2" neighbours labelled l are answered by the
//     signature alone;
//   - the run for label l is vrun[p] + popcount(any & ((1 << l) - 1)), no
//     search.
// With more labels the signatures are a necessary condition only and the run
// is found by binary search over run_label.
//
// Labels are remapped to dense ids 0..label_count-1 (ascending label value).
class DataGraph {
public:
  struct VertexSig {
    unsigned long long any;
    unsigned long long two;
  };

  int vcount = 0;
  int label_count = 0;
  bool exact_sig = false; // label_count <= 64
  int max_bucket = 0;     // size of the largest bucket

  // ---- host ----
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

  // ---- device ----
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

  // Filter result, left here by gpu_filter / cpu_filter.  The candidates of
  // all query vertices are concatenated in query-vertex order, ascending
  // inside a query vertex:
  //   d_out / h_out   QVMAX + 1 candidate-set offsets, then the candidates as
  //                   positions; h_out is the pinned host mirror, which is
  //                   what the candidate-graph construction reads
  //   d_ids           the same candidates as data vertex ids; they are only
  //                   needed by the search kernels, so they stay on the device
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
