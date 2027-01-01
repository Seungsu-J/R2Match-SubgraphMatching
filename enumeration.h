#ifndef R2MATCH_ENUMERATION_H
#define R2MATCH_ENUMERATION_H

#include "params.h"
#include <cstddef>
#include <vector>

class candidate_graph;
class candidate_graph_GPU;
struct FoldPlan;

struct EnumerationStats {
  size_t retired_bytes = 0;
  size_t choice_bytes = 0;
  size_t metadata_bytes = 0;
  size_t parent_links = 0;
  int layers = 0;
  int fold_layers = 0;
  int refused_merges = 0;
  int refused_folds = 0;
  double alloc_ms = 0.0;
  double write_ms = 0.0;

  void print() const;
};

// A folded position's entry is a slice of d_cg_array (begin and length),
// followed by offsets of excluded entries within that slice (-1 if absent).
// candidate_offsets selects the position's ID table within d_cand_set.
struct FoldLayout {
  int set_offsets[QVMAX + 1];
  int candidate_offsets[QVMAX];
};

// A merge group owns entries [starts[g], starts[g + 1]), each with data IDs
// in mask order. A fold group has just entry g and its choices use fold's
// layout instead of the ID columns. In either case an entry extends its
// own parent group when there is a previous layer.
struct EnumerationLayer {
  const EnumerationLayer *previous;
  unsigned mask;
  const int *starts;
  const int *vertices;
  const int *parents;
  const unsigned long long *weights;
  const FoldLayout *fold;
};

struct EnumerationFrontier {
  const EnumerationLayer *layer = nullptr;
  const int *groups = nullptr; // null: the row index is the group index

  __device__ int group(int row) const { return groups ? groups[row] : row; }
};

struct FoldOutput {
  int *choices = nullptr;
  int *parents = nullptr;
  unsigned long long *weights = nullptr;
  int *groups = nullptr;
  int width = 0;
};

// Owns immutable merge layers while their frontier can still be consumed.
// BFS shares them across rows, and the entire terminal launch shares them
// across DFS tasks. Release them on the search stream after consumption.
class EnumerationHistory {
public:
  ~EnumerationHistory();
  EnumerationHistory() = default;
  EnumerationHistory(const EnumerationHistory &) = delete;
  EnumerationHistory &operator=(const EnumerationHistory &) = delete;

  bool merge(const candidate_graph_GPU &gpu, const int *rows, int count,
             int len, unsigned live_mask, int runs,
             const int *sorted, const int *first_pass, const int *starts,
             const unsigned long long *weights, EnumerationFrontier &frontier);
  const EnumerationLayer *begin_fold(const candidate_graph &host,
                                     const FoldPlan &plan, int count,
                                     EnumerationFrontier previous,
                                     FoldOutput &output);
  void release();
  const EnumerationStats &stats() const { return stats_; }

private:
  EnumerationLayer *allocate(size_t bytes);

  std::vector<EnumerationLayer *> layers_;
  unsigned saved_mask_ = 0;
  EnumerationStats stats_;
};

#endif
