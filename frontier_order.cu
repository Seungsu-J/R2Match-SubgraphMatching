#include "frontier_order.h"

#include "candidate.h"
#include "params.h"
#include "suffix.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {
constexpr int kBuckets = 12;
constexpr size_t kMaxCandidateEdges = 400000;
constexpr double kMinWork = 1.0e8;
constexpr double kRequiredGain = 1.3;
constexpr double kBfsCost = 10.0;

using Mask = unsigned;
using Weights = std::array<double, kBuckets>;
using Neighbors = std::array<Mask, QVMAX>;
using Matrix = std::array<std::array<float, kBuckets>, kBuckets>;

int first(Mask mask) { return __builtin_ctz(mask); }
Mask bit(int vertex) { return 1u << vertex; }

struct Estimate {
  double cost;
  double dfs_walks;
  int handoff;
};

class Planner {
public:
  Planner(const candidate_graph &cg, int cap, int threshold, int agg_cap,
          int agg_max_share, bool symmetric)
      : count_(cg.query_vertex_cnt), all_(bit(count_) - 1), cap_(cap),
        threshold_(threshold), agg_cap_(agg_cap), symmetric_(symmetric) {
    for (int u = 0; u < count_; ++u) {
      for (int v : cg.Q.adj_[u])
        adj_[u] |= bit(v);
      for (int v : cg.Q.label_vertex_mapping_.at(cg.Q.label(u)))
        if (v != u)
          same_label_[u] |= bit(v);
      if (__builtin_popcount(adj_[u]) == 1 &&
          __builtin_popcount(same_label_[u]) <= agg_max_share)
        pendants_ |= bit(u);
    }
    sketch(cg);
  }

  std::vector<int> choose() {
    std::vector<int> baseline;
    for (int u = 0; u < count_; ++u)
      baseline.push_back(u);
    const auto base = score(baseline);
    if (base.cost < kMinWork)
      return {};

    Estimate best = base;
    std::vector<int> order;
    std::vector<std::vector<int>> tails(1);
    for (bool largest : {false, true}) {
      auto tail = make_tail(largest);
      if (std::find(tails.begin(), tails.end(), tail) == tails.end())
        tails.push_back(std::move(tail));
    }
    for (const auto &tail : tails) {
      Mask core = all_;
      for (int u : tail)
        core &= ~bit(u);
      for (Mask roots = core; roots; roots &= roots - 1) {
        for (double frontier_weight : {0.5, 2.0}) {
          auto candidate = grow(first(roots), core, tail, frontier_weight);
          move_last_pendant(candidate);
          const auto estimate = score(candidate);
          // Keep an earlier handoff only for a large predicted reduction.
          // Handoff prediction and the per-block work estimate are approximate.
          if (estimate.handoff < base.handoff &&
              estimate.cost * 2.0 >= base.cost)
            continue;
          if (estimate.dfs_walks > base.dfs_walks &&
              estimate.cost * 2.0 >= base.cost)
            continue;
          if (estimate.cost < best.cost) {
            best = estimate;
            order = std::move(candidate);
          }
        }
      }
    }
    return best.cost * kRequiredGain < base.cost ? order : std::vector<int>{};
  }

private:
  int count_;
  Mask all_;
  int cap_;
  int threshold_;
  int agg_cap_;
  bool symmetric_;
  Mask pendants_ = 0;
  Neighbors adj_{};
  Neighbors same_label_{};
  std::array<Weights, QVMAX> sizes_{};
  std::array<std::array<Matrix, QVMAX>, QVMAX> pairs_{};
  std::array<std::array<int, QVMAX>, QVMAX> distances_{};
  std::array<std::array<double, QVMAX>, QVMAX> log_edges_{};
  std::array<double, QVMAX> log_sizes_{};
  std::array<std::array<int, AGG_MAX + 1>, QVMAX> occupancy_{};
  std::unordered_map<uint32_t, double> counts_;
  std::unordered_map<Mask, Neighbors> boundary_trees_;

  void sketch(const candidate_graph &cg) {
    std::array<std::vector<int>, QVMAX> max_degree;
    std::array<std::vector<unsigned char>, QVMAX> groups;
    for (int u = 0; u < count_; ++u)
      max_degree[u].resize(cg.cand_len[u]);
    for (int u = 0; u < count_; ++u) {
      for (Mask higher = adj_[u] & ~(bit(u + 1) - 1); higher; higher &= higher - 1) {
        const int v = first(higher);
        const int *offset = cg.h_cg_offset.data() + cg.h_edge_offset[u * count_ + v];
        std::vector<int> reverse_degree(cg.cand_len[v]);
        for (int i = 0; i < cg.cand_len[u]; ++i) {
          max_degree[u][i] = std::max(max_degree[u][i], offset[i + 1] - offset[i]);
          for (int k = offset[i]; k < offset[i + 1]; ++k)
            ++reverse_degree[cg.h_cg_array[k]];
        }
        for (int j = 0; j < cg.cand_len[v]; ++j)
          max_degree[v][j] = std::max(max_degree[v][j], reverse_degree[j]);
      }
    }
    for (int u = 0; u < count_; ++u) {
      log_sizes_[u] = std::log(std::max(1, cg.cand_len[u]));
      groups[u].reserve(cg.cand_len[u]);
      for (int degree : max_degree[u]) {
        const int group = degree > 0 ? 31 - __builtin_clz(static_cast<unsigned>(degree)) : 0;
        const int bucket = std::min(group, kBuckets - 1);
        groups[u].push_back(bucket);
        ++sizes_[u][bucket];
      }
    }
    for (int u = 0; u < count_; ++u) {
      for (Mask higher = adj_[u] & ~(bit(u + 1) - 1); higher; higher &= higher - 1) {
        const int v = first(higher);
        const int *offset = cg.h_cg_offset.data() + cg.h_edge_offset[u * count_ + v];
        log_edges_[u][v] = log_edges_[v][u] =
            std::log(std::max(1, offset[cg.cand_len[u]] - offset[0]));
        auto &forward = pairs_[u][v];
        auto &reverse = pairs_[v][u];
        for (int i = 0; i < cg.cand_len[u]; ++i) {
          const int a = groups[u][i];
          for (int k = offset[i]; k < offset[i + 1]; ++k)
            ++forward[a][groups[v][cg.h_cg_array[k]]];
        }
        for (int a = 0; a < kBuckets; ++a) {
          for (int b = 0; b < kBuckets; ++b) {
            reverse[b][a] = forward[a][b] / std::max(1.0, sizes_[v][b]);
            forward[a][b] /= std::max(1.0, sizes_[u][a]);
          }
        }
      }
    }
    for (int u = 0; u < count_; ++u)
      project_paths(u, u, -1, 0);
  }

  // Sum path multiplicities through eliminated positions and cap the result
  // by the number of distinct candidates in each destination bucket.
  void project_paths(int source, int u, int parent, int distance) {
    Mask children = adj_[u];
    if (parent >= 0)
      children &= ~bit(parent);
    for (; children; children &= children - 1) {
      const int v = first(children);
      distances_[source][v] = distance + 1;
      if (source != u) {
        const auto &left = pairs_[source][u];
        const auto &right = pairs_[u][v];
        auto &dest = pairs_[source][v];
        for (int i = 0; i < kBuckets; ++i) {
          for (int j = 0; j < kBuckets; ++j) {
            if (left[i][j] == 0)
              continue;
            for (int k = 0; k < kBuckets; ++k)
              dest[i][k] += left[i][j] * right[j][k];
          }
          for (int k = 0; k < kBuckets; ++k)
            dest[i][k] = std::min(dest[i][k], static_cast<float>(sizes_[v][k]));
        }
      }
      project_paths(source, v, u, distance + 1);
    }
  }

  Mask live(Mask mapped) const {
    Mask keep = 0;
    for (Mask todo = mapped; todo; todo &= todo - 1) {
      const int u = first(todo);
      if ((adj_[u] | same_label_[u]) & (all_ ^ mapped))
        keep |= bit(u);
    }
    return keep;
  }

  // Connect projected boundary vertices by a tree of shortest query paths.
  // The real projection can have multiway correlations this cannot capture.
  const Neighbors &boundary_tree(Mask boundary) {
    auto [it, inserted] = boundary_trees_.try_emplace(boundary);
    auto &tree = it->second;
    if (!inserted)
      return tree;
    Mask inside = bit(first(boundary));
    while (inside != boundary) {
      int best = count_;
      int from = -1, to = -1;
      for (Mask a = inside; a; a &= a - 1) {
        const int u = first(a);
        for (Mask b = boundary ^ inside; b; b &= b - 1) {
          const int v = first(b);
          if (distances_[u][v] < best) {
            best = distances_[u][v];
            from = u;
            to = v;
          }
        }
      }
      tree[from] |= bit(to);
      tree[to] |= bit(from);
      inside |= bit(to);
    }
    return tree;
  }

  Weights messages(int u, int parent, const Neighbors &tree) const {
    Weights ways;
    ways.fill(1.0);
    Mask children = tree[u];
    if (parent >= 0)
      children &= ~bit(parent);
    for (; children; children &= children - 1) {
      const int v = first(children);
      const auto below = messages(v, u, tree);
      for (int i = 0; i < kBuckets; ++i) {
        double sum = 0;
        const auto &row = pairs_[u][v][i];
        for (int j = 0; j < kBuckets; ++j)
          sum += row[j] * below[j];
        ways[i] *= sum;
      }
    }
    return ways;
  }

  double estimate_count(Mask boundary, Mask future) {
    if (!boundary)
      return 1.0;
    const uint32_t key = (boundary << QVMAX) | future;
    auto [it, inserted] = counts_.try_emplace(key, 0.0);
    if (!inserted)
      return it->second;
    Neighbors tree = boundary_tree(boundary);
    for (Mask todo = future; todo; todo &= todo - 1) {
      const int u = first(todo);
      tree[u] = adj_[u] & (boundary | future);
      for (Mask peers = tree[u] & boundary; peers; peers &= peers - 1)
        tree[first(peers)] |= bit(u);
    }
    const int root = first(boundary);
    const auto weights = messages(root, -1, tree);
    for (int i = 0; i < kBuckets; ++i)
      it->second += sizes_[root][i] * weights[i];
    return it->second;
  }

  double key_size(Mask mapped) const {
    const Mask boundary = live(mapped);
    double size = 0;
    for (Mask todo = boundary; todo; todo &= todo - 1) {
      const int u = first(todo);
      size += log_sizes_[u];
      for (Mask peers = adj_[u] & boundary & ~(bit(u + 1) - 1);
           peers; peers &= peers - 1) {
        const int v = first(peers);
        size += std::min(0.0, log_edges_[u][v] - log_sizes_[u] - log_sizes_[v]);
      }
    }
    return size;
  }

  std::vector<int> make_tail(bool largest) const {
    std::vector<int> tail;
    Mask eligible = pendants_;
    while (eligible && int(tail.size()) < agg_cap_) {
      int best = first(eligible);
      double fanout = largest ? -std::numeric_limits<double>::infinity()
                              : std::numeric_limits<double>::infinity();
      for (Mask todo = eligible; todo; todo &= todo - 1) {
        const int u = first(todo);
        const int anchor = first(adj_[u]);
        const double degree = log_edges_[u][anchor] - log_sizes_[anchor];
        if ((largest && degree > fanout) || (!largest && degree < fanout)) {
          best = u;
          fanout = degree;
        }
      }
      tail.push_back(best);
      eligible &= ~(bit(best) | same_label_[best]);
    }
    std::sort(tail.begin(), tail.end(), [this](int u, int v) {
      const int a = __builtin_popcount(same_label_[u]);
      const int b = __builtin_popcount(same_label_[v]);
      return a != b ? a > b : u < v;
    });
    return tail;
  }

  std::vector<int> grow(int root, Mask core, const std::vector<int> &tail,
                        double frontier_weight) const {
    std::vector<int> order{root};
    order.reserve(count_);
    Mask mapped = bit(root);
    while (mapped != core) {
      double cost = std::numeric_limits<double>::infinity();
      int best = -1;
      for (Mask todo = core ^ mapped; todo; todo &= todo - 1) {
        const int u = first(todo);
        if (!(adj_[u] & mapped))
          continue;
        const int parent = first(adj_[u] & mapped);
        const double next = frontier_weight * key_size(mapped | bit(u)) +
                            log_edges_[parent][u] - log_sizes_[parent];
        if (next < cost) {
          best = u;
          cost = next;
        }
      }
      order.push_back(best);
      mapped |= bit(best);
    }
    order.insert(order.end(), tail.begin(), tail.end());
    return order;
  }

  void move_last_pendant(std::vector<int> &order) const {
    // The engine prefers a pendant that needs fewer injectivity corrections.
    // Removing a leaf leaves the rest of a connected tree order connected.
    const int last = order.back();
    int share = pendants_ & bit(last) ? __builtin_popcount(same_label_[last])
                                     : count_;
    int chosen = count_ - 1;
    for (int i = count_ - 2; i >= 0 && share > 0; --i) {
      const int u = order[i];
      const int other = __builtin_popcount(same_label_[u]);
      if ((pendants_ & bit(u)) && other < share) {
        share = other;
        chosen = i;
      }
    }
    std::rotate(order.begin() + chosen, order.begin() + chosen + 1, order.end());
  }

  Estimate score(const std::vector<int> &order) {
    Mask mapped = 0;
    double roots = 0, scale = 1, bfs = 0;
    int depth = 0;
    for (; depth < count_; ++depth) {
      const int u = order[depth];
      const Mask next = mapped | bit(u);
      const bool fold = depth > 0 && (pendants_ & bit(u)) &&
                        !(same_label_[u] & (all_ ^ next));
      double raw = roots;
      if (depth == 0)
        for (double size : sizes_[u])
          raw += size;
      else if (!fold)
        raw = scale * estimate_count(live(mapped), bit(u));
      if (depth && !fold && (raw > cap_ || roots >= threshold_))
        break;
      bfs += raw;
      const double projected = estimate_count(live(next), 0);
      roots = std::min(projected, raw);
      scale = roots / std::max(1.0, projected);
      mapped = next;
    }
    if (depth == count_)
      return {bfs * kBfsCost, 0, depth};

    Mask leaves = 0, represented_labels = 0;
    for (int i = count_ - 1; i >= depth && __builtin_popcount(leaves) < agg_cap_; --i) {
      const Mask current = bit(order[i]);
      if ((pendants_ & current) && !(represented_labels & current)) {
        leaves |= current;
        represented_labels |= current | same_label_[order[i]];
      }
    }
    // A suffix needs an enumerated position on which to accumulate the tail.
    if (leaves == (all_ ^ mapped))
      leaves &= ~bit(order[depth]);
    const int k = __builtin_popcount(leaves);
    Mask future = 0;
    double dfs = 0;
    for (int i = depth; i < count_; ++i) {
      const Mask current = bit(order[i]);
      if (leaves & current)
        continue;
      future |= current;
      dfs += scale * estimate_count(live(mapped), future);
    }
    int &blocks = occupancy_[depth][k];
    if (!blocks)
      // Model the full engine in every ablation. Runtime search switches
      // choose the kernel only after this common order has been selected.
      blocks = std::max(1, r2match_dfs_blocks_per_sm(count_, depth, k, symmetric_,
                                                 /*use_index=*/true));
    return {bfs * kBfsCost + dfs / blocks, dfs, depth};
  }
};
} // namespace

FrontierOrder choose_frontier_order(const candidate_graph &cg, int bfs_cap,
                                    int dfs_threshold, int agg_cap,
                                    int agg_max_share, bool symmetric) {
  if (cg.query_vertex_cnt < 3 || cg.query_edge_cnt != cg.query_vertex_cnt - 1 ||
      cg.h_cg_array.size() > kMaxCandidateEdges ||
      std::find(cg.cand_len.begin(), cg.cand_len.end(), 0) != cg.cand_len.end())
    return {};
  return {Planner(cg, bfs_cap, dfs_threshold, agg_cap, agg_max_share, symmetric)
              .choose(),
          true};
}
