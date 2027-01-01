#ifndef R2MATCH_FRONTIER_ORDER_H
#define R2MATCH_FRONTIER_ORDER_H

#include <vector>

class candidate_graph;

struct FrontierOrder {
  // Positions in the candidate graph's numbering. Empty retains the input.
  std::vector<int> positions;
  bool evaluated = false;
};

FrontierOrder choose_frontier_order(const candidate_graph &cg, int bfs_cap,
                                    int dfs_threshold, int agg_cap,
                                    int agg_max_share, bool symmetric);

#endif
