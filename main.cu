#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "bench.h"
#include "bfs.h"
#include "candidate.h"
#include "data_graph.h"
#include "dedup.h"
#include "enumeration.h"
#include "filter.h"
#include "frontier_order.h"
#include "gpu_mem.h"
#include "graph.h"
#include "helper.h"
#include "query_error.h"
#include "suffix.h"

// R2Match, final engine.
//
// Pipeline: candidate filtering and candidate-graph construction, a
// level-synchronous vertex-at-a-time BFS prefix whose frontier is deduplicated
// after every level, and a work-stealing DFS suffix.  Pendants of the query
// are counted in closed form instead of being enumerated, by whichever of the
// two reaches them: the BFS folds a pendant that no later position observes
// into the multiplicities of its frontier and finishes the query with a fold
// or a fused front kernel when only such pendants are left ("Aggregation in
// the BFS" in run_query()); the suffix counts the tail of its order, the
// last position when it is a pendant and the positions in front of it for
// further pendants with pairwise different labels (--agg-levels, auto by
// default: the tail is as long as the pendants that are still unmapped where
// the engine hands off).  The matching order is the only plan: every level
// maps exactly one query vertex.
//
// The edge-at-a-time operator and the adaptive V/E switch of engine/hybrid are
// not part of this engine.
//
// -q names one query file or a directory of them.  The data graph is loaded
// and indexed once per process; run_query() runs one query against it, and a
// directory is a loop over its query files.

// Options that existed in engine/hybrid for the V/E switch.  They are rejected
// rather than ignored, so that an old command line cannot silently run a
// different configuration from the one it names.
static const char *const kRemovedOptions[] = {
    "--adaptive",       "--groups",       "--max-e",       "--mid-threshold",
    "--task-threshold", "--extra-budget", "--static-stats"};

namespace {

// What the command line configures for a query.  A batch runs every query with
// the same options.
struct Options {
  bool bench = true;
  bool materialize = true;
  int cap = 4000000;
  int blocks = 1024;
  int dfs_threshold = 1000000;
  int dfs_min_pos = 0;
  bool sort_prefix = false;
  bool no_symmetry = false;
  int dfs_sample = 0;
  bool dedup_probe = false;
  bool dedup_on = true;
  bool weight_test = false;
  bool dedup_levels = true;
  int dedup_min = 256;
  bool use_cpu_filter = false;
  bool check_filter = false;
  std::string order; // --order; empty: generated
  bool frontier_order = true;
  bool plan_order = false;
  bool no_agg = false;
  bool no_binary_reuse = false;
  int agg_max_share = 32;
  // --agg-levels: length of the aggregated tail.  The default is auto: a
  // tail of up to agg_cap positions that never changes the order the BFS
  // runs in (see the plan section of run_query()).  --agg-levels K fixes the
  // length (agg_levels) and clears agg_auto.
  int agg_levels = 2;
  bool agg_auto = true;
  // --agg-cap: with --agg-levels auto, the longest tail.
  int agg_cap = AGG_MAX;
  // --agg-min-rows: with --agg-levels auto, the smallest frontier that is
  // handed to the suffix in front of a 2-tail.
  int agg_min_rows = 256;
  // --agg-min-rows-long: that floor in front of a tail of three or more.  It
  // is lower because the BFS would run one more level and dedup pass per
  // tail position, all of which one suffix launch replaces.
  int agg_min_rows_long = 32;
  // --agg-min-tail (experiments): with --agg-levels auto, the shortest tail
  // the handoff in front of the tail applies to.
  int agg_min_tail = 2;
  // --agg-deep-rows (experiments): with --agg-levels auto, the smallest
  // frontier that is handed to the suffix two or more positions in front of
  // the tail when no dedup pass in between could merge rows; 0: never.
  int agg_deep_rows = 0;
  // Aggregation in the BFS (see the plan section of run_query()); on by
  // default.  --no-agg-bfs keeps the closed form in the suffix only, which
  // is the engine of 2026-11-12 before it.
  bool agg_bfs = true;
  // --no-agg-fold (experiments): only fold the run that ends the order, not
  // the pendants in the middle of it.
  bool agg_fold_mid = true;
  // --agg-front: who runs the last enumerated position when everything
  // behind it is folded.  fused: the BFS front kernel.  suffix: the DFS
  // suffix.  level: an ordinary level and dedup pass, then the fold.  auto:
  // fused below --agg-front-rows frontier rows, suffix from there on.  The
  // fused kernel has no launch to set up and is never the slower one on a
  // small frontier; on a large one its lanes idle on short lists (one warp
  // per partial) and the work-stealing suffix is 1.4-2x faster.  65536 is
  // where the two crossed on the measured panels.
  enum Front { FRONT_AUTO, FRONT_FUSED, FRONT_SUFFIX, FRONT_LEVEL };
  Front agg_front = FRONT_AUTO;
  int agg_front_rows = 65536;
  // --handoff-at P (experiments): the engine hands off to the suffix exactly
  // at position P and nowhere else, whatever the handoff rules say; P >= n
  // keeps the whole plan in the BFS.  A level that overflows still falls back
  // to the suffix.  -1: the rules decide.
  int handoff_at = -1;
  // --agg-work: (frontier rows) x (largest candidate set of the tail) above
  // which the engine hands off to the suffix in front of the last position.
  double agg_work = 5.0e7;
  bool bfs_only = false;
};

// File names in the order a person reads them: a run of digits compares as a
// number, so Q_2.in comes before Q_10.in.
bool natural_less(const std::string &a, const std::string &b) {
  auto digit = [](char c) { return std::isdigit((unsigned char)c) != 0; };
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (digit(a[i]) && digit(b[j])) {
      while (i < a.size() && a[i] == '0')
        i++;
      while (j < b.size() && b[j] == '0')
        j++;
      size_t ie = i, je = j;
      while (ie < a.size() && digit(a[ie]))
        ie++;
      while (je < b.size() && digit(b[je]))
        je++;
      if (ie - i != je - j)
        return ie - i < je - j;
      const int c = a.compare(i, ie - i, b, j, je - j);
      if (c != 0)
        return c < 0;
      i = ie;
      j = je;
    } else {
      if (a[i] != b[j])
        return a[i] < b[j];
      i++;
      j++;
    }
  }
  if (a.size() - i != b.size() - j)
    return a.size() - i < b.size() - j;
  return a < b; // same numbers, different zero padding
}

// The query files -q names.  A regular file is one query.  A directory is a
// batch: its *.in files (not those of subdirectories), in natural order.
bool collect_queries(const std::string &arg, std::vector<std::string> &queries,
                     bool &batch) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path path(arg);
  if (fs::is_regular_file(path, ec)) {
    batch = false;
    queries.push_back(arg);
    return true;
  }
  if (!fs::is_directory(path, ec)) {
    fprintf(stderr, "-q %s: not a query file or a directory of them\n",
            arg.c_str());
    return false;
  }
  batch = true;
  for (const fs::directory_entry &entry : fs::directory_iterator(path, ec)) {
    if (entry.is_regular_file(ec) && entry.path().extension() == ".in")
      queries.push_back(entry.path().string());
  }
  if (ec) {
    fprintf(stderr, "-q %s: %s\n", arg.c_str(), ec.message().c_str());
    return false;
  }
  if (queries.empty()) {
    fprintf(stderr, "-q %s: the directory has no *.in query file\n",
            arg.c_str());
    return false;
  }
  std::sort(queries.begin(), queries.end(), natural_less);
  return true;
}

std::string order_argument(const std::vector<int> &order) {
  std::ostringstream text;
  for (size_t i = 0; i < order.size(); ++i) {
    if (i)
      text << ',';
    text << order[i];
  }
  return text.str();
}

template <class Print> void say(bool bench, Print &&print) {
  if (bench)
    algo_bench::end_quiet();
  print();
  fflush(stdout);
  if (bench)
    algo_bench::begin_quiet();
}

// What was set up before the timers started, and whether the reservation
// covered the run: grown=1 means an allocation went to the driver.
void print_init_ms() {
  const gpu_mem::Usage mem = gpu_mem::usage();
  printf("INIT_MS context=%.1f pool=%.1f | pool_mb=%zu peak_mb=%.1f grown=%d "
         "peak_bytes=%zu (not part of ALGO_MS)\n",
         gpu_mem::context_ms, gpu_mem::pool_ms, gpu_mem::reserved_bytes >> 20,
         mem.used_high / (1024.0 * 1024.0), mem.grown ? 1 : 0, mem.used_high);
}

} // namespace

// Runs one query against the loaded data graph and prints its diagnostics,
// TOTAL_MS and Result lines.  Returns 0 and the count in `result_out`, or the
// exit status of the failure: 1 for a query that cannot be run, 3 for a
// --check-filter mismatch.  Throws QueryError for a query the build rejects.
// Either way the query's device memory has been released on return.
static int run_query(const Options &opt, const std::string &query_path,
                     Graph &G, DataGraph &DG, unsigned long long &result_out,
                     double preplan_ms = 0.0) {
  const auto query_t0 = algo_bench::Clock::now();
  // The options, under the names the driver below uses.
  const bool bench = opt.bench;
  const int cap = opt.cap;
  const int blocks = opt.blocks;
  const int dfs_threshold = opt.dfs_threshold;
  const int dfs_min_pos = opt.dfs_min_pos;
  const bool sort_prefix = opt.sort_prefix;
  const bool no_symmetry = opt.no_symmetry;
  const int dfs_sample = opt.dfs_sample;
  const bool dedup_probe = opt.dedup_probe;
  const bool dedup_on = opt.dedup_on;
  const bool weight_test = opt.weight_test;
  const bool dedup_levels = opt.dedup_levels;
  const int dedup_min = opt.dedup_min;
  const bool use_cpu_filter = opt.use_cpu_filter;
  const bool check_filter = opt.check_filter;

  Graph original_query(query_path);
  if (original_query.vcount() < 1 || original_query.vcount() > QVMAX) {
    fprintf(stderr, "query has %d vertices, the engine takes 1 to %d\n",
            original_query.vcount(), QVMAX);
    return 1;
  }
  {
    // No matching order of a disconnected query is connected, and the host
    // filter walks the query in BFS order from one vertex.
    std::vector<int> reached;
    original_query.generate_bfs_order(reached);
    if ((int)reached.size() != original_query.vcount()) {
      fprintf(stderr, "query graph is not connected\n");
      return 1;
    }
  }
  const auto order_t0 = algo_bench::Clock::now();
  std::vector<int> order;
  if (!opt.order.empty()) {
    std::stringstream ss(opt.order);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (!tok.empty())
        order.push_back(atoi(tok.c_str()));
    }
  } else {
    original_query.generate_matching_order(order);
  }
  int n = original_query.vcount();
  if ((int)order.size() != n) {
    fprintf(stderr, "bad order length\n");
    return 1;
  }

  // -- Aggregation of the tail --------------------------------------------
  // If the vertex at the last position has exactly one neighbour, then every
  // candidate of that neighbour's list satisfies all of its query-edge
  // constraints, so a partial's extension count is that list's length (minus
  // injectivity collisions with mapped vertices sharing its label, and minus
  // the symmetry restriction's prefix bound if the query has automorphisms).
  // Aggregation only pays off in the DFS suffix, and it changes the matching
  // order, so it is enabled only when a suffix threshold is configured
  // (--dfs-threshold > 0).  A query whose frontier never reaches the threshold
  // simply runs its plan to completion in BFS.
  bool agg_disabled = opt.no_agg || dfs_threshold <= 0;
  // A last position is aggregatable when its vertex is a pendant: then the
  // number of extensions of a partial is one candidate-list length.  Positions
  // that share its label can collide with a candidate and are corrected
  // individually, so any number of shared-label positions is fine.
  const int AGG_MAX_SHARE = opt.agg_max_share;
  auto agg_score = [&](int v) -> int {
    int neighbor = -1;
    for (int u : original_query.adj_[v]) {
      if (u == v || u == neighbor)
        continue;
      if (neighbor != -1)
        return -1;
      neighbor = u;
    }
    if (neighbor == -1)
      return -1;

    const auto &same_label =
        original_query.label_vertex_mapping_.at(original_query.label(v));
    const int share = static_cast<int>(same_label.size()) - 1;
    return share <= AGG_MAX_SHARE ? share : -1;
  };
  auto order_connected = [&](const std::vector<int> &ord) -> bool {
    for (int p = 1; p < (int)ord.size(); p++) {
      bool ok = false;
      for (int q = 0; q < p; q++) {
        if (original_query.is_adjacent(ord[q], ord[p])) {
          ok = true;
          break;
        }
      }
      if (!ok)
        return false;
    }
    return true;
  };
  // The frontier policy uses the same seed even when search disables
  // aggregation. Only the enabled search prepares and evaluates the tail.
  const bool plan_frontier = opt.frontier_order && opt.order.empty() &&
                             dfs_threshold > 0 && opt.agg_auto && opt.agg_bfs &&
                             opt.agg_fold_mid && dedup_levels &&
                             opt.handoff_at < 0 && dfs_min_pos == 0;
  auto moved = [](const std::vector<int> &ord, int from, int to) {
    auto result = ord;
    std::rotate(result.begin() + from, result.begin() + from + 1,
                result.begin() + to + 1);
    return result;
  };
  int chosen_pos = -1;
  if (n >= 3 && (!agg_disabled || plan_frontier)) {
    // Prefer a pendant with fewer injectivity corrections at the end.
    const int current_score = agg_score(order[n - 1]);
    int chosen_score = current_score >= 0 ? current_score : n;
    if (current_score >= 0)
      chosen_pos = n - 1;
    for (int pos = n - 2; pos >= 0 && chosen_score > 0; --pos) {
      const int score = agg_score(order[pos]);
      if (score >= 0 && score < chosen_score &&
          order_connected(moved(order, pos, n - 1))) {
        chosen_pos = pos;
        chosen_score = score;
      }
    }
    if (chosen_pos >= 0 && chosen_pos != n - 1) {
      printf("AGG_REORDER last=%d share=%d\n", order[chosen_pos], chosen_score);
      order = moved(order, chosen_pos, n - 1);
    }
  }

  std::unique_ptr<Graph> Q_holder(new Graph(query_path, order));
  std::vector<uint32_t> partial_order;
  int alpha = 1;
  if (!no_symmetry)
    alpha = Q_holder->restriction_generation(partial_order);
  // --agg-levels K extends this from the last position to the last K: K
  // pendants with pairwise different labels, whose counts are independent of
  // one another (see AggPlan in suffix.h).  A query that has fewer such
  // pendants gets the longest tail it supports.
  //
  // --agg-levels auto decides at run time which of those pendants are worth
  // moving.  Moving one changes the order of the BFS levels, and that is
  // only repaid when the suffix runs: in the BFS a pendant is cheap wherever
  // it stands, because the dedup pass after its level drops it from the key.
  // So the BFS keeps the order of the single aggregated position.  The tail
  // pendants that do not already end that order are deferred: when the
  // engine hands off to the suffix, the ones that are still unmapped are
  // moved to the tail, and the ones the BFS has mapped stay where they are.
  // The tail length is therefore decided by the handoff position.  A stage
  // is the plan for one such set: stages[j] moves the j + 1 deferred
  // pendants that stand latest in the order.
  struct TailStage {
    int pos = -1;           // earliest position (in `order`) it moves
    std::vector<int> order; // the order with those pendants in the tail
    std::unique_ptr<Graph> Q;
    std::vector<uint32_t> po; // its restriction
    AggPlan agg;
    std::vector<int> new_of; // position in `order` -> position in this order
    // Positions below pos from which its restriction leads to a later one.
    unsigned observes = 0;
    unsigned label_mask = 0;
    unsigned backward_mask = 0;
    bool valid = false;
  };
  AggPlan agg;
  std::vector<TailStage> stages;
  const int agg_levels = std::min(
      std::max(opt.agg_auto ? opt.agg_cap : opt.agg_levels, 1), AGG_MAX);
  // The plan, in positions, for the order Qx was built with.  A tail position
  // must have its single neighbour in front of the tail; the tail is cut at
  // the first one (from the back) that does not.
  auto tail_plan = [&](const Graph &Qx, const std::vector<uint32_t> &po,
                       int tail) -> AggPlan {
    AggPlan plan;
    int valid = 0;
    int anchor[AGG_MAX];
    for (int t = 0; t < tail; t++) {
      const int u = n - 1 - t;
      int nb = 0, a = -1;
      for (int p = 0; p < n; p++) {
        if (p != u && Qx.is_adjacent(p, u)) {
          nb++;
          a = p;
        }
      }
      if (nb != 1 || a >= n - tail)
        break;
      anchor[t] = a;
      valid++;
    }
    // A tail position is counted from the images of the positions in front
    // of the tail.  Its masks cannot name another tail position (the labels
    // differ, and a relation joins two vertices of one label), but the count
    // depends on it, so a tail where one does is cut instead.
    while (valid > 0) {
      plan = AggPlan();
      plan.k = valid;
      plan.start = n - valid;
      bool closed = true;
      for (int t = 0; t < valid; t++) {
        const int u = plan.start + t;
        plan.a[t] = anchor[n - 1 - u];
        for (int p = 0; p < u; p++) {
          if (Qx.label(p) == Qx.label(u))
            plan.s_mask[t] |= (1u << p);
          // Symmetry restriction: p -> u means data(u) must be smaller than
          // data(p), i.e. a prefix bound on u's list.
          if (p < (int)po.size() && (po[p] >> u) & 1u)
            plan.rel_mask[t] |= (1u << p);
        }
        if (((plan.s_mask[t] | plan.rel_mask[t]) >> plan.start) != 0)
          closed = false;
      }
      if (closed)
        return plan;
      valid--;
    }
    return AggPlan();
  };
  // Positions (in `order`, descending) of the deferred tail pendants, and the
  // order with the whole tail moved.
  std::vector<int> deferred;
  std::vector<int> full;
  int base_tail = 0;
  if (!agg_disabled && n >= 3) {
    bool reordered = false;
    int tail = chosen_pos >= 0 ? 1 : 0;
    // The positions in front of it, back to front.  Each takes the pendant
    // with the fewest label-sharing positions whose label is not in the tail
    // yet; among equals, the one that is already latest in the order.  The
    // moves are made on `full`.
    full = order;
    while (tail > 0 && tail < agg_levels && n >= tail + 3) {
      const int slot = n - 1 - tail;
      int best_pos = -1;
      int best_score = 1 << 20;
      for (int pos = slot; pos >= 0; pos--) {
        const int v = full[pos];
        const int sc = agg_score(v);
        if (sc < 0 || sc >= best_score)
          continue;
        bool label_in_tail = false;
        for (int q = slot + 1; q < n; q++) {
          if (original_query.label(full[q]) == original_query.label(v))
            label_in_tail = true;
        }
        if (label_in_tail || !order_connected(moved(full, pos, slot)))
          continue;
        best_pos = pos;
        best_score = sc;
        if (sc == 0)
          break;
      }
      if (best_pos < 0)
        break;
      if (best_pos != slot) {
        if (!opt.agg_auto)
          printf("AGG_REORDER pos=%d vertex=%d share=%d\n", slot,
                 full[best_pos], best_score);
        full = moved(full, best_pos, slot);
      }
      tail++;
    }
    base_tail = tail;
    if (!opt.agg_auto) {
      // The static tail: the search runs on the order with the tail moved.
      if (full != order) {
        order = full;
        reordered = true;
      }
    } else {
      // Not now: the BFS keeps its order, see above.  The tail vertices that
      // already end it are aggregated from the start; the others are
      // deferred.
      std::vector<char> in_tail(n, 0);
      for (int i = n - tail; i < n; i++)
        in_tail[full[i]] = 1;
      base_tail = 0;
      while (base_tail < tail && in_tail[order[n - 1 - base_tail]])
        base_tail++;
      for (int pos = n - 1 - base_tail; pos >= 0; pos--) {
        if (in_tail[order[pos]])
          deferred.push_back(pos);
      }
    }
    if (reordered) {
      partial_order.clear();
      Q_holder.reset(new Graph(query_path, order));
      if (!no_symmetry)
        alpha = Q_holder->restriction_generation(partial_order);
    }
    agg = tail_plan(*Q_holder, partial_order, base_tail);
  }
  // The deferred tails.  stages[j] is the plan for a handoff while the j + 1
  // latest deferred pendants are unmapped: the query renumbered for the
  // order that ends with those pendants and with the tail `order` already
  // ends with, its restriction and its tail.  Positions below stages[j].pos
  // are the same vertices in both orders.
  for (size_t j = 0; j < deferred.size(); j++) {
    TailStage st;
    st.pos = deferred[j];
    std::vector<char> take(n, 0); // by position in `order`
    for (int i = n - base_tail; i < n; i++)
      take[i] = 1;
    for (size_t t = 0; t <= j; t++)
      take[deferred[t]] = 1;
    std::vector<int> pos_of(n); // vertex -> position in `order`
    for (int i = 0; i < n; i++)
      pos_of[order[i]] = i;
    // The vertices that stay, in their order, then the tail in the order it
    // has in `full`.
    for (int i = 0; i < n; i++) {
      if (!take[i])
        st.order.push_back(order[i]);
    }
    for (int i = 0; i < n; i++) {
      if (take[pos_of[full[i]]])
        st.order.push_back(full[i]);
    }
    st.new_of.resize(n);
    for (int i = 0; i < n; i++)
      st.new_of[pos_of[st.order[i]]] = i;
    st.Q.reset(new Graph(original_query, st.order));
    int stage_alpha = 1;
    if (!no_symmetry)
      stage_alpha = st.Q->restriction_generation(st.po);
    const int stage_tail = base_tail + (int)j + 1;
    st.agg = tail_plan(*st.Q, st.po, stage_tail);
    // The device candidate graph is renumbered in place, which needs every
    // query edge to keep the order of its endpoints (true for a pendant that
    // moves away from its anchor; checked because the count depends on it).
    bool keeps_edges = true;
    for (int i = 0; i < n; i++) {
      for (int k = i + 1; k < n; k++) {
        if (Q_holder->is_adjacent(i, k) && st.new_of[i] > st.new_of[k])
          keeps_edges = false;
      }
    }
    // The BFS levels in front of the pendants apply the restriction of
    // `order` and the suffix applies that of the stage, so the two have to
    // agree on the positions both can see.  They do by construction (a
    // relation points from a smaller position to a larger one, and the
    // positions below st.pos are processed identically), which is checked as
    // well.
    bool same_restriction = true;
    const uint32_t below = (1u << st.pos) - 1u;
    for (int i = 0;
         i < st.pos && i < (int)partial_order.size() && i < (int)st.po.size();
         i++) {
      if ((partial_order[i] & below) != (st.po[i] & below))
        same_restriction = false;
    }
    st.valid = st.agg.k == stage_tail && stage_alpha == alpha && keeps_edges &&
               same_restriction && order_connected(st.order);
    for (int i = 0; i < st.pos && i < (int)st.po.size(); i++) {
      if ((st.po[i] >> (i + 1)) != 0)
        st.observes |= 1u << i;
    }
    st.Q->generate_label_mask(st.label_mask);
    st.Q->generate_backward_mask(st.backward_mask);
    stages.push_back(std::move(st));
  }
  // The stage a handoff at position `at` takes: the one that moves every
  // deferred pendant that is unmapped there, or the longest usable one short
  // of it (the pendants it leaves out are then enumerated where they stand).
  // -1: the tail of `order`.  A stage whose restriction observes a position
  // the BFS has folded (folded_mask; such a position holds no image) cannot
  // be taken.
  unsigned folded_mask = 0;
  auto stage_for = [&](int at) -> int {
    int best = -1;
    for (int j = 0; j < (int)stages.size(); j++) {
      if (stages[j].pos >= at && stages[j].valid &&
          (stages[j].observes & folded_mask) == 0)
        best = j;
    }
    return best;
  };
  if (opt.agg_auto) {
    int first = -1;
    for (int j = (int)stages.size() - 1; j >= 0; j--) {
      if (stages[j].valid)
        first = j;
    }
    printf("AGG_AUTO %s pos=%d\n",
           first >= 0   ? "lazy"
           : agg.k >= 2 ? "static"
                        : "single",
           first >= 0 ? stages[first].pos : -1);
    printf("AGG_STAGES cap=%d static=%d stages=%zu", agg_levels, agg.k,
           stages.size());
    for (const TailStage &st : stages)
      printf(" [pos=%d k=%d valid=%d]", st.pos, st.agg.k, st.valid ? 1 : 0);
    printf("\n");
  }
  // The last position, in the format of the single-position aggregate.
  if (agg.k > 0) {
    printf("AGG_LAST u=%d a=%d mask=%x rel=%x\n", n - 1, agg.a[agg.k - 1],
           agg.s_mask[agg.k - 1], agg.rel_mask[agg.k - 1]);
  } else {
    printf("AGG_LAST u=-1 a=-1 mask=0 rel=0\n");
  }
  printf("AGG_TAIL k=%d", agg.k);
  for (int t = 0; t < agg.k; t++) {
    printf(" [u=%d a=%d mask=%x rel=%x]", agg.start + t, agg.a[t],
           agg.s_mask[t], agg.rel_mask[t]);
  }
  printf("\n");

  Graph &Q = *Q_holder;
  unsigned label_mask = 0;
  Q.generate_label_mask(label_mask);
  unsigned backward_mask = 0;
  Q.generate_backward_mask(backward_mask);
  if (bench)
    algo_bench::order_ms = preplan_ms + algo_bench::since_ms(order_t0);
  // In plan-only mode an explicit order here came from the planner's
  // recursive pass, which applies the usual aggregate-tail preparation.
  const char *order_source = preplan_ms > 0.0 ? "selected" : "unsupported";
  const auto print_plan = [&] {
    printf("MATCHING_ORDER source=%s order=%s\n", order_source,
           order_argument(order).c_str());
  };
  const bool evaluate_frontier = plan_frontier && Q.ecount() == n - 1;
  if (opt.plan_order && (!evaluate_frontier || n < 3) && !check_filter) {
    print_plan();
    return 0;
  }
  // renumbered: position i == vertex i
  candidate_graph CG(Q, G, DG, use_cpu_filter);
  if (evaluate_frontier) {
    const auto planner_t0 = algo_bench::Clock::now();
    auto [chosen, evaluated] = choose_frontier_order(
        CG, cap, dfs_threshold, opt.agg_cap, opt.agg_max_share, alpha > 1);
    const double planner_ms = algo_bench::since_ms(planner_t0);
    order_source = evaluated ? "retained" : "unsupported";
    if (!chosen.empty()) {
      for (int &position : chosen)
        position = order[position];
      Options planned = opt;
      planned.order = order_argument(chosen);
      printf("FRONTIER_ORDER order=%s model_ms=%.4f\n", planned.order.c_str(),
             planner_ms);
      // The first preparation supplied statistics and will be superseded.
      // Charge it in full, including the filter and candidate-graph build.
      const double planning_ms = algo_bench::since_ms(query_t0);
      if (bench)
        algo_bench::frontier_order_ms = planning_ms;
      return run_query(planned, query_path, G, DG, result_out, planning_ms);
    }
    printf("FRONTIER_ORDER retained=1 model_ms=%.4f\n", planner_ms);
    if (bench) {
      algo_bench::frontier_order_ms = planner_ms;
      algo_bench::order_ms += planner_ms;
    }
  }
  if (check_filter) {
    const bool same = filter_result_matches_host(Q, G, DG);
    fprintf(stderr, "FILTER_CHECK %s\n", same ? "identical" : "MISMATCH");
    if (!same)
      return 3;
  }
  if (opt.plan_order) {
    print_plan();
    return 0;
  }
  if (bench && opt.frontier_order && (opt.order.empty() || preplan_ms > 0.0)) {
    algo_bench::matching_order = order_argument(order);
    algo_bench::order_source = order_source;
  }
  candidate_graph_GPU CG_GPU(CG);
  EnumerationHistory history;
  EnumerationFrontier cur_history;
  auto *retain = opt.materialize ? &history : nullptr;
  Graph_GPU G_GPU(G, false);
  Graph_GPU Q_GPU(Q, true);
  printf("MASKS label=%x backward=%x\n", label_mask, backward_mask);
  bool symmetric = alpha > 1;
  unsigned int *d_partial_order = nullptr;
  if (symmetric) {
    cudaCheck(cudaMallocAsync(&d_partial_order,
                              sizeof(unsigned int) * partial_order.size(),
                              gpu_mem::stream));
    cudaCheck(cudaMemcpy(d_partial_order, partial_order.data(),
                         sizeof(unsigned int) * partial_order.size(),
                         cudaMemcpyHostToDevice));
  }
  // What the suffix launch reads.  Taking a deferred tail repoints these at
  // the objects of its stage (`taken`), which are created then.
  const Graph_GPU *suffix_Q = &Q_GPU;
  const unsigned int *suffix_order = d_partial_order;
  std::unique_ptr<Graph_GPU> Q2_GPU;
  unsigned int *d_partial_order2 = nullptr;
  const TailStage *taken = nullptr;
  bool tail_switched = false;
  printf("NOSYM %d\n", no_symmetry ? 1 : 0);
  printf("SYMMETRY alpha=%d\n", alpha);

  // Bits per live position in a dedup key: enough for the largest candidate
  // index the graph needs.  A short build always gives 15; a wide build gives
  // 16-24 and the key then holds 4-2 fields per 64-bit word.
  int dedup_field_bits = 1;
  while ((1 << dedup_field_bits) <= CG.cand_set_max_len &&
         dedup_field_bits < 31)
    dedup_field_bits++;
  const int dedup_max_fields = 2 * (64 / dedup_field_bits);

  // Dedup key at a boundary:: positions 0..b-1 are mapped, b..n-1 are not.
  // A mapped position is live when an unmapped position can still observe it:
  // through an edge (the search probes its image), through a shared label
  // (injectivity forbids reusing its image), or through the automorphism
  // restriction (data(unmapped) must be ordered against its image).  Every
  // other mapped position is dead: no completion below can depend on it.
  auto live_mask = [&](const Graph &Qx, const std::vector<uint32_t> &po, int b,
                       bool adj_only) -> unsigned {
    unsigned m = 0;
    for (int i = 0; i < b; i++) {
      bool need = false;
      for (int j = b; j < n && !need; j++) {
        if (Qx.is_adjacent(i, j))
          need = true;
        if (adj_only)
          continue;
        if (Qx.label(i) == Qx.label(j))
          need = true;
        if (symmetric && i < (int)po.size() && ((po[i] >> j) & 1u))
          need = true;
      }
      if (need)
        m |= 1u << i;
    }
    return m;
  };
  // While a deferred tail can still be taken (b <= its stage's pos), the
  // suffix below a row may run under that stage's numbering.  The mapped
  // positions are the same vertices in all of them and so are the edges and
  // labels they are observed through, but the restriction is generated along
  // the order and its reduced form can differ, so a position is kept when
  // any of them observes it.
  auto dedup_mask = [&](int b, bool adj_only) -> unsigned {
    if (tail_switched)
      return live_mask(*taken->Q, taken->po, b, adj_only);
    unsigned m = live_mask(Q, partial_order, b, adj_only);
    for (const TailStage &st : stages) {
      if (st.valid && b <= st.pos)
        m |= live_mask(*st.Q, st.po, b, adj_only);
    }
    return m;
  };

  // -- Aggregation in the BFS ----------------------------------------------
  // The closed form of the tail does not need the suffix.  A position is
  // foldable when its vertex is a pendant whose image no later position
  // observes: no later position has its label (injectivity) and the
  // restriction leads from it to no later position.  Its anchor and the
  // positions its count depends on (same label: fold_s, ordered against it:
  // fold_r) are then all in front of it, so the number of ways to map it is
  // known per partial without enumerating it, and nothing behind it reads
  // its image.  The BFS uses that in three places:
  //   - a foldable position in the middle of the order is not expanded: its
  //     count is multiplied into the multiplicities of the frontier (FOLD);
  //   - when every position left is foldable, the same kernel adds the
  //     products up and the query is done (FOLD final=1);
  //   - when one position is left in front of such a run, it is enumerated
  //     and the run is folded per candidate without materialising the level
  //     (FRONT), by the BFS front kernel or by the suffix (--agg-front).
  // The multiplicities are those of the per-level dedup, so this needs it.
  const bool bfs_agg = opt.agg_bfs && !agg_disabled && dedup_levels && n >= 3;
  std::vector<char> foldable(n, 0);
  std::vector<int> fold_a(n, -1);
  std::vector<unsigned> fold_s(n, 0), fold_r(n, 0);
  if (bfs_agg) {
    for (int i = 1; i < n; i++) {
      int nb = 0, a = -1;
      for (int p = 0; p < n; p++) {
        if (p != i && Q.is_adjacent(p, i)) {
          nb++;
          a = p;
        }
      }
      if (nb != 1 || a > i)
        continue;
      bool observed = false;
      for (int j = i + 1; j < n; j++) {
        if (Q.label(j) == Q.label(i))
          observed = true;
      }
      if (i < (int)partial_order.size() && (partial_order[i] >> (i + 1)) != 0)
        observed = true;
      int share = 0;
      for (int p = 0; p < i; p++) {
        if (Q.label(p) == Q.label(i)) {
          fold_s[i] |= 1u << p;
          share++;
        }
        if (p < (int)partial_order.size() && ((partial_order[p] >> i) & 1u))
          fold_r[i] |= 1u << p;
      }
      if (observed || share > AGG_MAX_SHARE)
        continue;
      foldable[i] = 1;
      fold_a[i] = a;
    }
  }
  // First position of the foldable run that ends the order (n: none).
  int end_run = n;
  while (end_run > 1 && foldable[end_run - 1])
    end_run--;
  // The plan of the run from..from + m - 1.
  auto fold_plan = [&](int from, int m) {
    FoldPlan fp;
    memset(&fp, 0, sizeof(fp));
    fp.m = m;
    fp.start = from;
    for (int t = 0; t < m; t++) {
      fp.a[t] = fold_a[from + t];
      fp.s_mask[t] = fold_s[from + t];
      fp.rel_mask[t] = fold_r[from + t];
    }
    return fp;
  };
  if (bfs_agg) {
    printf("AGG_BFS foldable=");
    for (int i = 0; i < n; i++)
      printf("%d", foldable[i] ? 1 : 0);
    printf(" end_run=%d\n", end_run);
  }

  int *d_buf[2] = {nullptr, nullptr};
  int *d_count = nullptr;
  unsigned long long *d_match = nullptr;
  int len = 0;

  // Backward neighbours of a position; false when it has none, i.e. the order
  // is not connected.
  auto level_meta = [&](int pos, LevelMeta &lm) -> bool {
    memset(&lm, 0, sizeof(lm));
    lm.u = pos;
    for (int p = 0; p < pos; p++) {
      if (Q.is_adjacent(p, pos))
        lm.bu[lm.nbu++] = p;
    }
    return pos == 0 || lm.nbu > 0;
  };

  printf("PLAN n=%d order=", n);
  for (int v : order)
    printf("%d,", v);
  printf("\n");

  size_t buf_bytes = (size_t)cap * n * sizeof(int);
  cudaCheck(cudaMallocAsync(&d_buf[0], buf_bytes, gpu_mem::stream));
  cudaCheck(cudaMallocAsync(&d_buf[1], buf_bytes, gpu_mem::stream));
  cudaCheck(cudaMallocAsync(&d_count, sizeof(int), gpu_mem::stream));
  cudaCheck(
      cudaMallocAsync(&d_match, sizeof(unsigned long long), gpu_mem::stream));
  cudaCheck(cudaMemset(d_match, 0, sizeof(unsigned long long)));
  unsigned long long *d_dedup_keys = nullptr;
  unsigned long long *d_dedup_scratch = nullptr;
  // Two representative buffers, ping-ponged: a dedup pass must never read and
  // write the same rows, and consecutive levels both dedup (the input of one
  // pass is the output of the previous one).
  int *d_dedup_rows[2] = {nullptr, nullptr};
  unsigned long long *d_dedup_w[2] = {nullptr, nullptr};
  int dedup_slot = 0;
  unsigned long long *d_wbuf[2] = {nullptr, nullptr};
  size_t dedup_rows_cap = 0;
  DedupWorkspace dedup_ws;
  if (dedup_probe) {
    cudaCheck(cudaMallocAsync(&d_dedup_keys,
                              (size_t)cap * sizeof(unsigned long long),
                              gpu_mem::stream));
    cudaCheck(cudaMallocAsync(&d_dedup_scratch,
                              ((size_t)cap + 1) * sizeof(unsigned long long),
                              gpu_mem::stream));
  }

  // Frontier dedup at the BFS->DFS handoff.  Partials that agree on every
  // live position have identical remaining searches, so one representative
  // plus a multiplicity replaces the whole group.  Applied only where the DFS
  // suffix consumes the frontier: that is where the saved work is, and the
  // sort is only worth its cost when the consumer is large.
  // Output buffers for a dedup pass (representatives + multiplicities),
  // grown on demand and reused by the per-level pass and the handoff pass.
  auto ensure_dedup_out = [&](int rows, int row_len) {
    const size_t need = (size_t)rows * std::max(1, row_len);
    if (need > dedup_rows_cap) {
      for (int s = 0; s < 2; s++) {
        if (d_dedup_rows[s])
          cudaCheck(cudaFreeAsync(d_dedup_rows[s], gpu_mem::stream));
        if (d_dedup_w[s])
          cudaCheck(cudaFreeAsync(d_dedup_w[s], gpu_mem::stream));
        cudaCheck(cudaMallocAsync(&d_dedup_rows[s], need * sizeof(int),
                                  gpu_mem::stream));
        cudaCheck(cudaMallocAsync(&d_dedup_w[s],
                                  (size_t)rows * sizeof(unsigned long long),
                                  gpu_mem::stream));
      }
      dedup_rows_cap = need;
    }
  };

  // Frontier dedup at the BFS->DFS handoff.  Partials that agree on every
  // live position have identical remaining searches, so one representative
  // plus a multiplicity replaces the whole group.  Skipped when the frontier
  // already carries multiplicities (per-level dedup did the work).
  auto prepare_suffix = [&](const int *partials, const unsigned long long *in_w,
                            int n_in, int at, int &n_used,
                            const int *&out_partials,
                            const unsigned long long *&out_weights) {
    n_used = n_in;
    out_partials = partials;
    out_weights = in_w;
    if (!dedup_on || dfs_sample > 0 || n_in < 2 || in_w != nullptr)
      return;
    const int slot = dedup_slot ^ 1;
    if (weight_test) {
      const auto alloc_t0 = algo_bench::Clock::now();
      ensure_dedup_out(n_in, 1);
      if (bench)
        algo_bench::search_cpu_ms += algo_bench::since_ms(alloc_t0);
      r2match_dedup_fill_ones(d_dedup_w[slot], n_in);
      out_weights = d_dedup_w[slot];
      printf("WEIGHT_TEST pos=%d n=%d\n", at, n_in);
      return;
    }
    const unsigned km = dedup_mask(at, false);
    const int width = __builtin_popcount(km);
    const auto alloc_t0 = algo_bench::Clock::now();
    ensure_dedup_out(n_in, at);
    if (bench)
      algo_bench::search_cpu_ms += algo_bench::since_ms(alloc_t0);
    float dms = 0.0f;
    const int u = (width <= dedup_max_fields)
                      ? r2match_dedup_apply(partials, nullptr, n_in, at, km,
                                         d_dedup_rows[slot], d_dedup_w[slot],
                                         dedup_ws, dedup_field_bits, &dms,
                                         retain, cur_history, CG_GPU)
                      : DEDUP_REFUSED;
    printf("DEDUP_HANDOFF pos=%d n=%d width=%d U=%d R=%.2f ms=%.3f\n", at, n_in,
           width, u, u > 0 ? (double)n_in / (double)u : 1.0, dms);
    if (u == DEDUP_REFUSED || u >= n_in)
      return;
    dedup_slot = slot;
    n_used = u;
    out_partials = d_dedup_rows[slot];
    out_weights = d_dedup_w[slot];
  };

  // Per-level dedup: everything the BFS has produced so far is regrouped, so
  // the next level enumerates each source set once instead of once per copy.
  auto dedup_level = [&](int at, int in_count, const int *in_rows,
                         const unsigned long long *in_w, int &next_count,
                         const int *&next_rows,
                         const unsigned long long *&next_w) {
    next_count = in_count;
    next_rows = in_rows;
    next_w = in_w;
    if (!dedup_levels || in_count < dedup_min)
      return;
    const unsigned km = dedup_mask(at, false);
    const int width = __builtin_popcount(km);
    const auto alloc_t0 = algo_bench::Clock::now();
    ensure_dedup_out(in_count, at);
    if (bench)
      algo_bench::search_cpu_ms += algo_bench::since_ms(alloc_t0);
    float dms = 0.0f;
    const int slot = dedup_slot ^ 1;
    const int u = (width <= dedup_max_fields)
                      ? r2match_dedup_apply(in_rows, in_w, in_count, at, km,
                                         d_dedup_rows[slot], d_dedup_w[slot],
                                         dedup_ws, dedup_field_bits, &dms,
                                         retain, cur_history, CG_GPU)
                      : DEDUP_REFUSED;
    printf("DEDUP_LEVEL pos=%d n=%d width=%d U=%d R=%.2f ms=%.3f\n", at,
           in_count, width, u, u > 0 ? (double)in_count / (double)u : 1.0, dms);
    if (opt.bfs_only) {
      int w_rows = (u == DEDUP_REFUSED || u >= in_count) ? in_count : u;
      const unsigned long long *w_ptr =
          (u == DEDUP_REFUSED || u >= in_count) ? in_w : d_dedup_w[slot];
      unsigned long long w_total = (unsigned long long)w_rows;
      if (w_ptr) {
        std::vector<unsigned long long> h_w(w_rows);
        cudaCheck(cudaMemcpy(h_w.data(), w_ptr,
                             (size_t)w_rows * sizeof(unsigned long long),
                             cudaMemcpyDeviceToHost));
        w_total = 0;
        for (unsigned long long x : h_w)
          w_total += x;
      }
      printf("DEDUP_WEIGHT pos=%d n=%d U=%d W=%llu\n", at, in_count, w_rows,
             w_total);
    }
    if (u == DEDUP_REFUSED || u >= in_count)
      return;
    dedup_slot = slot;
    next_count = u;
    next_rows = d_dedup_rows[slot];
    next_w = d_dedup_w[slot];
  };

  if (dedup_levels) {
    cudaCheck(cudaMallocAsync(
        &d_wbuf[0], (size_t)cap * sizeof(unsigned long long), gpu_mem::stream));
    cudaCheck(cudaMallocAsync(
        &d_wbuf[1], (size_t)cap * sizeof(unsigned long long), gpu_mem::stream));
  }

  int count = 1;
  int pos = 0;
  int level = 0;
  double total_ms = 0.0;
  bool truncated = false;
  unsigned long long result = 0;
  cudaEvent_t e0, e1;
  cudaEventCreate(&e0);
  cudaEventCreate(&e1);

  // Everything the query holds on the device.  The process may go on to
  // another query, so every way out of the search gives it back.
  auto release = [&]() {
    history.release();
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFreeAsync(d_buf[0], gpu_mem::stream);
    cudaFreeAsync(d_buf[1], gpu_mem::stream);
    cudaFreeAsync(d_count, gpu_mem::stream);
    cudaFreeAsync(d_match, gpu_mem::stream);
    if (d_partial_order)
      cudaFreeAsync(d_partial_order, gpu_mem::stream);
    if (d_partial_order2)
      cudaFreeAsync(d_partial_order2, gpu_mem::stream);
    if (Q2_GPU)
      Q2_GPU->deallocate();
    if (d_dedup_keys)
      cudaFreeAsync(d_dedup_keys, gpu_mem::stream);
    if (d_dedup_scratch)
      cudaFreeAsync(d_dedup_scratch, gpu_mem::stream);
    if (d_wbuf[0])
      cudaFreeAsync(d_wbuf[0], gpu_mem::stream);
    if (d_wbuf[1])
      cudaFreeAsync(d_wbuf[1], gpu_mem::stream);
    for (int s = 0; s < 2; s++) {
      if (d_dedup_rows[s])
        cudaFreeAsync(d_dedup_rows[s], gpu_mem::stream);
      if (d_dedup_w[s])
        cudaFreeAsync(d_dedup_w[s], gpu_mem::stream);
    }
    dedup_ws.reset();
    CG_GPU.deallocate();
    G_GPU.deallocate();
    Q_GPU.deallocate();
  };

  // The frontier the next level reads.  Normally a level buffer; after a
  // per-level dedup it is the representative buffer, so the two have to be
  // tracked separately from the buffer alternation.
  const int *cur_rows = d_buf[0];
  const unsigned long long *cur_w = nullptr;

  // Largest candidate set among the aggregated positions (handoff estimate).
  int agg_cand_max = 0;
  for (int t = 0; t < agg.k; t++)
    agg_cand_max = std::max(agg_cand_max, CG.cand_len[agg.start + t]);

  // Takes the deferred tail for a suffix that starts at position `at`: the
  // stage of that position (at <= its pos, so its pendants are unmapped and
  // the rows of the frontier are rows of its order as well).  No BFS level
  // may run afterwards.
  auto take_deferred_tail = [&](int at) {
    const TailStage &st = stages[stage_for(at)];
    // The stage's query tables on the device, copied like those of `order`.
    Q2_GPU.reset(new Graph_GPU(*st.Q, true));
    if (symmetric) {
      cudaCheck(cudaMallocAsync(&d_partial_order2,
                                sizeof(unsigned int) * st.po.size(),
                                gpu_mem::stream));
      cudaCheck(cudaMemcpy(d_partial_order2, st.po.data(),
                           sizeof(unsigned int) * st.po.size(),
                           cudaMemcpyHostToDevice));
    }
    const auto t0 = algo_bench::Clock::now();
    CG_GPU.renumber(CG, st.new_of);
    suffix_Q = Q2_GPU.get();
    suffix_order = d_partial_order2;
    label_mask = st.label_mask;
    backward_mask = st.backward_mask;
    agg = st.agg;
    taken = &st;
    tail_switched = true;
    if (bench)
      algo_bench::search_cpu_ms += algo_bench::since_ms(t0);
    printf("AGG_SWITCH pos=%d order=", at);
    for (int v : st.order)
      printf("%d,", v);
    printf("\nAGG_TAIL k=%d", agg.k);
    for (int t = 0; t < agg.k; t++) {
      printf(" [u=%d a=%d mask=%x rel=%x]", agg.start + t, agg.a[t],
             agg.s_mask[t], agg.rel_mask[t]);
    }
    printf("\n");
  };

#ifdef DFS_AGG_INDEX
  auto prepare_agg_index = [&](int at) {
    if (opt.no_binary_reuse || agg.k == 0)
      return;
    const auto t0 = algo_bench::Clock::now();
    const size_t entries = CG_GPU.prepare_agg_index(
        CG, agg, at, taken ? taken->new_of.data() : nullptr);
    if (bench) {
      algo_bench::search_cpu_ms += algo_bench::since_ms(t0);
      algo_bench::agg_index_entries = entries;
    }
  };
#endif

  while (pos < n && count > 0) {
    // Per-level dedup keeps the frontier small, so the size threshold alone
    // would never hand off -- which is the point: the BFS can now run the
    // whole plan, and its last level costs one candidate enumeration per
    // representative, not per raw partial.
    //
    // The suffix still earns its keep when the *last* level would enumerate
    // a lot (it counts that level in closed form through the aggregated
    // position).  Estimate that work as (frontier * candidate list of the
    // aggregated position) and hand off only when it is large; a small
    // estimate means the BFS finishes cheaper than a suffix launch.  With a
    // longer tail the same test applies from the position in front of the
    // tail on, with the largest candidate set of the tail.
    const bool forced_handoff =
        dedup_levels && dfs_threshold > 0 && agg.k > 0 && pos > 0 &&
        pos >= agg.start - 1 &&
        (double)count * (double)agg_cand_max > opt.agg_work;
    // A deferred tail is open while one of its pendants is unmapped; the
    // stage of this position is taken whenever the engine hands off here.
    const int stage_here = tail_switched ? -1 : stage_for(pos);
    const bool lazy_open = stage_here >= 0;
    // The tail a handoff at this position aggregates, and the number of
    // positions the suffix enumerates in front of it.
    const int k_here = lazy_open ? stages[stage_here].agg.k : agg.k;
    const int rest_here = n - pos - k_here;
    // --agg-levels auto, at the position in front of a tail of two or more
    // (the only unmapped position that is not in the tail): hand off.  The
    // suffix enumerates this one level and counts the tail behind it in
    // closed form; the BFS would materialise the level, sort it for the
    // dedup pass and do the same again for the next ones.  Measured for a
    // 2-tail, the suffix is never the slower of the two once the frontier is
    // large enough to pay for a launch (--agg-min-rows), whatever the
    // estimate above says; an estimate of the level's size from mean list
    // lengths was tried instead and missed the skewed frontiers, where the
    // gain is largest.  In front of a longer tail the BFS has more levels
    // left to run and the launch is repaid from a smaller frontier
    // (--agg-min-rows-long).  Deferred pendants further from the tail are
    // only taken when the engine hands off anyway.
    const bool auto_tail =
        opt.agg_auto && dedup_levels && k_here >= opt.agg_min_tail;
    const int front_floor =
        k_here >= 3 ? opt.agg_min_rows_long : opt.agg_min_rows;
    const bool tail_handoff =
        auto_tail && rest_here == 1 && count >= front_floor;
    if (auto_tail && rest_here == 1 && pos > 0 &&
        !(opt.agg_bfs && !agg_disabled && dedup_levels && n >= 3))
      printf("AGG_FRONT pos=%d rows=%d handoff=%d k=%d\n", pos, count,
             tail_handoff ? 1 : 0, k_here);
    // Experiment, off by default (--agg-deep-rows): further in front of the
    // tail (two or more positions left to enumerate), hand off when no dedup
    // pass between here and the tail could merge anything.  The frontier is
    // distinct on its key, and a level followed by a pass whose key keeps every
    // position of the previous key plus the new one produces distinct rows
    // again.  If that holds at every boundary up to the tail, the BFS would
    // only materialise and sort those levels; the suffix enumerates them
    // without either.  The boundaries are those of the order the suffix would
    // run on.  --agg-deep-rows is the smallest frontier this is done for (a
    // suffix that starts from few rows keeps few warps busy); 0 turns the
    // rule off.
    bool deep_handoff = false;
    if (auto_tail && opt.agg_deep_rows > 0 && rest_here >= 2 && pos > 0 &&
        count >= opt.agg_deep_rows) {
      const Graph &Qs = lazy_open ? *stages[stage_here].Q : Q;
      const std::vector<uint32_t> &po_s =
          lazy_open ? stages[stage_here].po : partial_order;
      bool merges = false;
      for (int b = pos + 1; b <= n - k_here - 1 && !merges; b++) {
        const unsigned before =
            live_mask(Qs, po_s, b - 1, false) | (1u << (b - 1));
        if (before & ~live_mask(Qs, po_s, b, false))
          merges = true;
      }
      deep_handoff = !merges;
      printf("AGG_DEEP pos=%d rows=%d rest=%d k=%d handoff=%d\n", pos, count,
             rest_here, k_here, deep_handoff ? 1 : 0);
    }
    bool handoff = count >= dfs_threshold || forced_handoff || tail_handoff ||
                   deep_handoff;
    // With the aggregation in the BFS, the tail no longer needs the suffix,
    // so the three rules above that hand off for its sake do not apply.  A
    // foldable position is folded whatever the frontier size (that costs one
    // pass over the rows), and at the front, the last position that has to
    // be enumerated, --agg-front decides.
    const bool at_front =
        bfs_agg && pos > 0 && end_run < n && pos + 1 == end_run;
    const bool fold_here = bfs_agg && pos > 0 && foldable[pos] &&
                           (pos >= end_run || opt.agg_fold_mid);
    Options::Front front = Options::FRONT_LEVEL;
    if (at_front) {
      front = opt.agg_front;
      if (front == Options::FRONT_AUTO)
        front = count >= opt.agg_front_rows ? Options::FRONT_SUFFIX
                                            : Options::FRONT_FUSED;
      if (front == Options::FRONT_SUFFIX &&
          (dfs_threshold <= 0 || pos < dfs_min_pos))
        front = Options::FRONT_FUSED;
      printf("AGG_FRONT pos=%d rows=%d handoff=%d k=%d front=%s\n", pos, count,
             front == Options::FRONT_SUFFIX ? 1 : 0, n - end_run,
             front == Options::FRONT_SUFFIX  ? "suffix"
             : front == Options::FRONT_FUSED ? "fused"
                                             : "level");
    }
    if (bfs_agg) {
      handoff = at_front ? front == Options::FRONT_SUFFIX
                         : !fold_here && count >= dfs_threshold;
    }
    if (opt.handoff_at >= 0)
      handoff = pos == opt.handoff_at;
    if (dfs_threshold > 0 && pos >= dfs_min_pos && pos > 0 && handoff) {
      if (lazy_open)
        take_deferred_tail(pos);
      int dfs_count = count;
      int dfs_stride = 1;
      if (dfs_sample > 0 && dfs_count > dfs_sample) {
        dfs_stride = dfs_count / dfs_sample;
        dfs_count = (count + dfs_stride - 1) / dfs_stride;
      }
      printf("DFS_SAMPLE total=%d sample=%d stride=%d\n", count, dfs_count,
             dfs_stride);
      int used = 0;
      const int *hp = nullptr;
      const unsigned long long *hw = nullptr;
      prepare_suffix(cur_rows, cur_w, dfs_count, pos, used, hp, hw);
      if (opt.bfs_only) {
        unsigned long long w_total = (unsigned long long)used;
        if (hw) {
          std::vector<unsigned long long> h_w(used);
          cudaCheck(cudaMemcpy(h_w.data(), hw,
                               (size_t)used * sizeof(unsigned long long),
                               cudaMemcpyDeviceToHost));
          w_total = 0;
          for (unsigned long long x : h_w)
            w_total += x;
        }
        printf("HANDOFF_WEIGHT pos=%d count=%d weight=%llu\n", pos, used,
               w_total);
      }
#ifdef DFS_AGG_INDEX
      prepare_agg_index(pos);
#endif
      cudaEventRecord(e0);
      if (opt.bfs_only) {
        result = 0;
      } else {
        result = symmetric
                     ? r2match_launch_suffix_dfs_sym(CG_GPU, *suffix_Q, hp, used,
                                                  pos, label_mask, backward_mask,
                                                  suffix_order, sort_prefix,
                                                  dfs_stride, agg, hw,
                                                  !opt.no_binary_reuse, cur_history)
                     : r2match_launch_suffix_dfs(CG_GPU, *suffix_Q, hp, used, pos,
                                              label_mask, backward_mask,
                                              sort_prefix, dfs_stride, agg, hw,
                                              !opt.no_binary_reuse, cur_history);
      }
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, e0, e1);
      total_ms += ms;
      printf("DFS_SUFFIX pos=%d count=%d result=%llu ms=%.4f\n", pos, used,
             result, ms);
      count = 0;
      break;
    }
    FoldPlan fp{};
    FoldOutput folded;
    const EnumerationLayer *fold_layer = nullptr;
    if (fold_here) {
      // The run of foldable positions that starts here goes into the
      // multiplicities; when it ends the order, into the result.
      int m = 0;
      while (pos + m < n && foldable[pos + m] &&
             (pos + m >= end_run || opt.agg_fold_mid))
        m++;
      fp = fold_plan(pos, m);
      if (retain && pos + m < n) {
        fold_layer = history.begin_fold(CG, fp, count, cur_history, folded);
        if (fold_layer) {
          // Use the same spare column as an ordinary BFS level.
          folded.groups = d_buf[(level + 1) % 2] + (size_t)cap * (pos + m);
        } else {
          // If the choices cannot be saved, extend this position normally.
          fp.m = 0;
        }
      }
    }
    if (fp.m > 0) {
      const int m = fp.m;
      const bool final_fold = pos + m == n;
      cudaCheck(cudaMemset(d_count, 0, sizeof(int)));
      cudaEventRecord(e0);
      r2match_launch_fold(CG_GPU, fp, cur_rows, cur_w, count, len,
                       d_buf[(level + 1) % 2], d_wbuf[(level + 1) % 2], d_count,
                       cap, blocks, final_fold ? 1 : 0, d_match, cur_history,
                       folded);
      cudaCheck(cudaGetLastError());
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float fms = 0.0f;
      cudaEventElapsedTime(&fms, e0, e1);
      total_ms += fms;
      if (bench)
        algo_bench::gpu_ms += fms;
      if (final_fold) {
        cudaCheck(cudaMemcpy(&result, d_match, sizeof(unsigned long long),
                             cudaMemcpyDeviceToHost));
        printf("FOLD pos=%d m=%d in=%d out=0 final=1 ms=%.4f\n", pos, m, count,
               fms);
        pos = n;
        break;
      }
      int out_count = 0;
      cudaCheck(
          cudaMemcpy(&out_count, d_count, sizeof(int), cudaMemcpyDeviceToHost));
      printf("FOLD pos=%d m=%d in=%d out=%d final=0 ms=%.4f\n", pos, m, count,
             out_count, fms);
      for (int t = 0; t < m; t++)
        folded_mask |= 1u << (pos + t);
      if (fold_layer)
        cur_history = {fold_layer, folded.groups};
      int next_count = out_count;
      const int *next_rows = d_buf[(level + 1) % 2];
      const unsigned long long *next_w = d_wbuf[(level + 1) % 2];
      // A fold leaves the rows distinct; a dedup pass behind it merges
      // something only when the run's anchors went dead.  That is worth a
      // sort when more levels follow, not when the next position is the
      // front, which reads every row once (measured: the pass merged nothing
      // and cost as much as the front step, gowalla query_8/Q_17).
      const bool front_next = end_run < n && pos + m + 1 == end_run;
      if (!front_next)
        dedup_level(pos + m, out_count, d_buf[(level + 1) % 2],
                    d_wbuf[(level + 1) % 2], next_count, next_rows, next_w);
      count = next_count;
      cur_rows = next_rows;
      cur_w = next_w;
      len = pos + m;
      pos += m;
      level++;
      continue;
    }
    LevelMeta lm;
    if (!level_meta(pos, lm)) {
      fprintf(stderr, "position %d has no backward neighbour\n", pos);
      release();
      return 1;
    }
    if (at_front && front == Options::FRONT_FUSED) {
      // The last enumerated position and the run behind it in one kernel.
      const FoldPlan fp = fold_plan(end_run, n - end_run);
      cudaEventRecord(e0);
      r2match_launch_front(CG_GPU, lm, fp, cur_rows, cur_w, count, len, blocks,
                        d_match, symmetric ? d_partial_order : nullptr,
                        cur_history);
      cudaCheck(cudaGetLastError());
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float fms = 0.0f;
      cudaEventElapsedTime(&fms, e0, e1);
      total_ms += fms;
      if (bench)
        algo_bench::gpu_ms += fms;
      cudaCheck(cudaMemcpy(&result, d_match, sizeof(unsigned long long),
                           cudaMemcpyDeviceToHost));
      printf("FRONT pos=%d rows=%d k=%d ms=%.4f\n", pos, count, n - end_run,
             fms);
      pos = n;
      break;
    }
    bool last = (pos + 1 == n);
    int out_len = len + 1;
    // Nonterminal rows occupy at most n-1 columns of the cap*n buffer.
    // Its spare column carries the source group through BFS extensions.
    int *out_groups = !last && cur_history.layer
                          ? d_buf[(level + 1) % 2] + (size_t)cap * out_len
                          : nullptr;
    cudaCheck(cudaMemset(d_count, 0, sizeof(int)));
    cudaEventRecord(e0);
    r2match_launch_level(
        CG_GPU, lm, cur_rows, cur_w, count, len, d_buf[(level + 1) % 2],
        dedup_levels ? d_wbuf[(level + 1) % 2] : nullptr, d_count, out_len, cap,
        blocks, last ? 1 : 0, d_match, symmetric ? d_partial_order : nullptr,
        cur_history, out_groups);
    cudaCheck(cudaGetLastError());
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    total_ms += ms;
    if (bench)
      algo_bench::gpu_ms += ms;
    int out_count = 0;
    cudaCheck(
        cudaMemcpy(&out_count, d_count, sizeof(int), cudaMemcpyDeviceToHost));
    if (out_count > cap) {
      // The level did not fit.  With the DFS suffix available, discard the
      // truncated level and run the suffix from the last complete level
      // instead; the DFS will produce the extra level itself.  This keeps
      // the result correct for arbitrarily large levels.
      if (dfs_threshold > 0 && !last && count > 0) {
        int dfs_count = count;
        int dfs_stride = 1;
        if (dfs_sample > 0 && dfs_count > dfs_sample) {
          dfs_stride = dfs_count / dfs_sample;
          dfs_count = (count + dfs_stride - 1) / dfs_stride;
        }
        printf("DFS_SAMPLE total=%d sample=%d stride=%d\n", count, dfs_count,
               dfs_stride);
        // The suffix starts at this position, with its level undone.
        if (lazy_open)
          take_deferred_tail(len);
        int used = 0;
        const int *hp = nullptr;
        const unsigned long long *hw = nullptr;
        prepare_suffix(cur_rows, cur_w, dfs_count, len, used, hp, hw);
        if (opt.bfs_only) {
          unsigned long long w_total = (unsigned long long)used;
          if (hw) {
            std::vector<unsigned long long> h_w(used);
            cudaCheck(cudaMemcpy(h_w.data(), hw,
                                 (size_t)used * sizeof(unsigned long long),
                                 cudaMemcpyDeviceToHost));
            w_total = 0;
            for (unsigned long long x : h_w)
              w_total += x;
          }
          printf("HANDOFF_WEIGHT pos=%d count=%d weight=%llu\n", len, used,
                 w_total);
        }
#ifdef DFS_AGG_INDEX
        prepare_agg_index(len);
#endif
        cudaEventRecord(e0);
        if (opt.bfs_only) {
          result = 0;
        } else {
          result = symmetric
                       ? r2match_launch_suffix_dfs_sym(
                             CG_GPU, *suffix_Q, hp, used, len, label_mask,
                             backward_mask, suffix_order, sort_prefix, dfs_stride,
                             agg, hw, !opt.no_binary_reuse, cur_history)
                       : r2match_launch_suffix_dfs(CG_GPU, *suffix_Q, hp, used, len,
                                                label_mask, backward_mask,
                                                sort_prefix, dfs_stride, agg, hw,
                                                !opt.no_binary_reuse, cur_history);
        }
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float fms = 0.0f;
        cudaEventElapsedTime(&fms, e0, e1);
        total_ms += fms;
        printf("DFS_OVERFLOW pos=%d count=%d result=%llu ms=%.4f\n", len, used,
               result, fms);
        count = 0;
        break;
      }
      truncated = true;
      out_count = cap;
    }
    if (last) {
      unsigned long long matches = 0;
      cudaCheck(cudaMemcpy(&matches, d_match, sizeof(unsigned long long),
                           cudaMemcpyDeviceToHost));
      result = matches;
    }
    printf("LEVEL %d pos=%d len=%d out_len=%d in=%d out=%d ms=%.4f\n", level,
           pos, len, out_len, count, out_count, ms);
    if (dedup_probe && out_count > 1) {
      unsigned km = dedup_mask(out_len, false);
      unsigned ka = dedup_mask(out_len, true);
      float pms = 0.0f;
      unsigned long long u = r2match_dedup_probe(
          d_buf[(level + 1) % 2], out_count, out_len, km, dedup_field_bits,
          d_dedup_keys, d_dedup_scratch, &pms);
      float ams = 0.0f;
      unsigned long long ua = r2match_dedup_probe(
          d_buf[(level + 1) % 2], out_count, out_len, ka, dedup_field_bits,
          d_dedup_keys, d_dedup_scratch, &ams);
      printf("DEDUP pos=%d n=%d width=%d mask=%x U=%llu R=%.3f ms=%.3f "
             "| adj_width=%d adjU=%llu adjR=%.3f\n",
             out_len, out_count, __builtin_popcount(km), km, u,
             u > 0 ? (double)out_count / (double)u : 1.0, pms,
             __builtin_popcount(ka), ua,
             ua > 0 ? (double)out_count / (double)ua : 1.0);
    }
    // The overflow fallback above needs the original groups. Once we keep
    // a level, even a truncated probe must follow the new row-to-group map.
    cur_history.groups = out_groups;
    if (!last && !truncated) {
      int next_count = out_count;
      const int *next_rows = d_buf[(level + 1) % 2];
      const unsigned long long *next_w = d_wbuf[(level + 1) % 2];
      dedup_level(out_len, out_count, d_buf[(level + 1) % 2],
                  d_wbuf[(level + 1) % 2], next_count, next_rows, next_w);
      count = next_count;
      cur_rows = next_rows;
      cur_w = next_w;
    } else {
      count = out_count;
      cur_rows = d_buf[(level + 1) % 2];
      cur_w = dedup_levels ? d_wbuf[(level + 1) % 2] : nullptr;
    }
    len = out_len;
    pos += 1;
    level++;
  }

  if (symmetric)
    result *= (unsigned long long)alpha;
  if (retain)
    total_ms += history.stats().alloc_ms + history.stats().write_ms;
  printf("TOTAL_MS %.4f\n", total_ms);
  const char *result_suffix = (dfs_sample > 0 || opt.bfs_only) ? " (PROBE)"
                              : truncated                    ? " (TRUNCATED)"
                                                             : "";
  if (dfs_sample > 0)
    printf("PROBE 1\n");
  printf("Result: %llu%s\n", result, result_suffix);
  if (bench)
    algo_bench::result_suffix = result_suffix;

  release();
  if (retain)
    say(bench, [&] { history.stats().print(); });
  result_out = result;
  return 0;
}

// run_query, with a query the build rejects reported as a failure.
static int run_checked(const Options &opt, const std::string &query_path,
                       Graph &G, DataGraph &DG, unsigned long long &result) {
  try {
    return run_query(opt, query_path, G, DG, result);
  } catch (const QueryError &e) {
    fprintf(stderr, "%s: %s\n", query_path.c_str(), e.what());
    return 1;
  }
}

int main(int argc, char **argv) {
  InputParser parser(argc, argv);
  if (argc == 2 && strcmp(argv[1], "--build-info") == 0) {
#ifdef DFS_AGG_INDEX
    constexpr int dfs_agg_index = 1;
#else
    constexpr int dfs_agg_index = 0;
#endif
    printf("R2MATCH_BUILD dfs_agg_index=%d candidate_bits=%zu online_ablation_order=1\n", dfs_agg_index,
           sizeof(CandLen_t) * 8);
    return 0;
  }
  if (!parser.check_cmd_option_exists("-q") ||
      !parser.check_cmd_option_exists("-d")) {
    printf("usage: %s -d data.graph -q query.graph|query_dir [--order a,b,c] "
           "[--order-strategy default|frontier] [--plan-order] "
           "[--cap N] [--materialize|--count-only]\n"
           "       [--blocks N] [--dfs-threshold N] [--dfs-min-pos P] "
           "[--no-agg] [--no-binary-reuse]\n"
           "       [--agg-max-share N] [--agg-levels K|auto] [--agg-cap K] "
           "[--no-agg-bfs]\n"
           "       [--agg-front auto|fused|suffix|level] [--no-dedup]\n"
           "       [--no-dedup-levels] [--no-sym]\n"
           "       [--cpu-filter] [--check-filter] [--pool-mb N] "
           "[--bench|--no-bench]\n"
           "Compressed prefix histories are retained by default until the "
           "terminal search finishes. Pass --count-only to disable them.\n"
           "Benchmark output is enabled by default. Pass --no-bench for "
           "detailed diagnostics.\n"
           "The order strategy defaults to frontier. Pass --order-strategy "
           "default for the structural heuristic.\n"
           "With a directory, every *.in file in it is run against the data "
           "graph,\nwhich is loaded once.\n",
           argv[0]);
    return 1;
  }
  for (const char *opt : kRemovedOptions) {
    if (parser.check_cmd_option_exists(opt)) {
      fprintf(stderr,
              "%s is not supported: this engine has no V/E switch (every "
              "level is vertex-at-a-time).  Drop the option, or use "
              "engine/hybrid for the V/E ablations.\n",
              opt);
      return 2;
    }
  }
  std::string data_path = parser.get_cmd_option("-d");
  std::string query_arg = parser.get_cmd_option("-q");
  Options opt;
  opt.materialize = !parser.check_cmd_option_exists("--count-only");
  if (!opt.materialize && parser.check_cmd_option_exists("--materialize")) {
    fprintf(stderr, "--materialize and --count-only are mutually exclusive\n");
    return 2;
  }
  opt.plan_order = parser.check_cmd_option_exists("--plan-order");
  if (opt.plan_order || parser.check_cmd_option_exists("--no-bench"))
    opt.bench = false;
  const bool bench = opt.bench;
  // Device memory reserved up front (see gpu_mem.h).  The default covers the
  // level, dedup and index buffers of the evaluated configuration; a run that
  // needs more still works, its pool grows through the driver when it does.
  size_t pool_mb = 4096;
  if (parser.check_cmd_option_exists("--pool-mb")) {
    pool_mb = (size_t)atoll(parser.get_cmd_option("--pool-mb").c_str());
  }
  // Defaults: 4M-row level buffers and a DFS suffix from a 1M-row frontier,
  // with the aggregated tail chosen per query (--agg-levels auto).  The
  // result tables of 2026-11-11 were measured with the last position only,
  // which is --agg-levels 1 now.
  if (parser.check_cmd_option_exists("--cap")) {
    opt.cap = atoi(parser.get_cmd_option("--cap").c_str());
  }
  if (parser.check_cmd_option_exists("--blocks")) {
    opt.blocks = atoi(parser.get_cmd_option("--blocks").c_str());
  }
  if (parser.check_cmd_option_exists("--dfs-threshold")) {
    opt.dfs_threshold = atoi(parser.get_cmd_option("--dfs-threshold").c_str());
  }
  opt.sort_prefix = parser.check_cmd_option_exists("--sort-prefix");
  // Ablation knob.  --no-sym removes the automorphism restriction (counts are
  // still the full number of injective mappings, so the result must equal the
  // alpha-multiplied restricted count).
  opt.no_symmetry = parser.check_cmd_option_exists("--no-sym");
  if (parser.check_cmd_option_exists("--dfs-sample")) {
    opt.dfs_sample = atoi(parser.get_cmd_option("--dfs-sample").c_str());
  }
  if (parser.check_cmd_option_exists("--dfs-min-pos")) {
    opt.dfs_min_pos = atoi(parser.get_cmd_option("--dfs-min-pos").c_str());
  }
  opt.dedup_probe = parser.check_cmd_option_exists("--dedup-probe");
  // Frontier dedup at the BFS->DFS handoff is on by default; --no-dedup is
  // the ablation switch.
  opt.dedup_on = !parser.check_cmd_option_exists("--no-dedup");
  // Debug: run the weighted DFS path with every weight 1 on the undeduplicated
  // frontier.  The count must equal --no-dedup exactly.
  opt.weight_test = parser.check_cmd_option_exists("--weight-test");
  // Frontier dedup after *every* level, not only at the handoff: each source
  // set of the BFS is expanded once instead of once per copy, which is the
  // same reuse a memoising DFS would get, without rewriting the DFS.  On by
  // default; --no-dedup-levels keeps the handoff-only engine (round-8
  // ablation).
  // --no-dedup switches dedup off entirely (round-7 behaviour);
  // --no-dedup-levels keeps only the handoff pass (round-8 behaviour).
  opt.dedup_levels =
      opt.dedup_on && !parser.check_cmd_option_exists("--no-dedup-levels");
  // A dedup pass costs ~0.07 ms of fixed overhead plus the sort, so it is only
  // worth running on a frontier big enough to pay it back downstream.
  if (parser.check_cmd_option_exists("--dedup-min")) {
    opt.dedup_min = atoi(parser.get_cmd_option("--dedup-min").c_str());
  }
  if (opt.dfs_sample > 0)
    opt.dedup_levels = false; // sampling and weights do not mix

  // --cpu-filter: use the host reference filter instead of the device one.
  // Both produce the same candidate sets; the flag exists for A/B checks.
  opt.use_cpu_filter = parser.check_cmd_option_exists("--cpu-filter");
  // --check-filter: also run the host filter and compare the candidate sets
  // vertex by vertex; exit code 3 when they differ.
  opt.check_filter = parser.check_cmd_option_exists("--check-filter");
  if (parser.check_cmd_option_exists("--order")) {
    opt.order = parser.get_cmd_option("--order");
  }
  if (parser.check_cmd_option_exists("--order-strategy")) {
    const std::string strategy = parser.get_cmd_option("--order-strategy");
    if (strategy != "default" && strategy != "frontier") {
      fprintf(stderr, "--order-strategy takes default or frontier\n");
      return 2;
    }
    opt.frontier_order = strategy == "frontier";
  }
  if (opt.plan_order && (!opt.frontier_order || !opt.order.empty() ||
                         parser.check_cmd_option_exists("--bench"))) {
    fprintf(stderr, "--plan-order requires the frontier strategy and "
                    "cannot be combined with --order or --bench\n");
    return 2;
  }
  opt.no_agg = parser.check_cmd_option_exists("--no-agg");
  opt.no_binary_reuse = parser.check_cmd_option_exists("--no-binary-reuse");
  if (parser.check_cmd_option_exists("--agg-max-share")) {
    opt.agg_max_share = atoi(parser.get_cmd_option("--agg-max-share").c_str());
  }
  // Length of the aggregated tail.  auto is the default; 1 is the last
  // position only (the configuration of the 2026-11-11 result tables) and K
  // the static K-tail, which moves its pendants before the BFS starts.
  if (parser.check_cmd_option_exists("--agg-levels")) {
    const std::string levels = parser.get_cmd_option("--agg-levels");
    if (levels == "auto") {
      opt.agg_auto = true;
    } else {
      opt.agg_auto = false;
      opt.agg_levels = atoi(levels.c_str());
      if (opt.agg_levels < 1 || opt.agg_levels > AGG_MAX) {
        fprintf(stderr, "--agg-levels takes 1 to %d, or auto\n", AGG_MAX);
        return 2;
      }
    }
  }
  // With --agg-levels auto: the longest tail.
  if (parser.check_cmd_option_exists("--agg-cap")) {
    opt.agg_cap = atoi(parser.get_cmd_option("--agg-cap").c_str());
    if (opt.agg_cap < 1 || opt.agg_cap > AGG_MAX) {
      fprintf(stderr, "--agg-cap takes 1 to %d\n", AGG_MAX);
      return 2;
    }
  }
  if (parser.check_cmd_option_exists("--agg-min-rows-long")) {
    opt.agg_min_rows_long =
        atoi(parser.get_cmd_option("--agg-min-rows-long").c_str());
  }
  if (parser.check_cmd_option_exists("--agg-min-tail")) {
    opt.agg_min_tail = atoi(parser.get_cmd_option("--agg-min-tail").c_str());
  }
  if (parser.check_cmd_option_exists("--agg-deep-rows")) {
    opt.agg_deep_rows = atoi(parser.get_cmd_option("--agg-deep-rows").c_str());
  }
  // Aggregation in the BFS and who runs the last enumerated position.
  opt.agg_bfs = !parser.check_cmd_option_exists("--no-agg-bfs");
  opt.agg_fold_mid = !parser.check_cmd_option_exists("--no-agg-fold");
  if (parser.check_cmd_option_exists("--agg-front")) {
    const std::string f = parser.get_cmd_option("--agg-front");
    if (f == "auto")
      opt.agg_front = Options::FRONT_AUTO;
    else if (f == "fused")
      opt.agg_front = Options::FRONT_FUSED;
    else if (f == "suffix")
      opt.agg_front = Options::FRONT_SUFFIX;
    else if (f == "level")
      opt.agg_front = Options::FRONT_LEVEL;
    else {
      fprintf(stderr, "--agg-front takes auto, fused, suffix or level\n");
      return 2;
    }
  }
  if (parser.check_cmd_option_exists("--agg-front-rows")) {
    opt.agg_front_rows =
        atoi(parser.get_cmd_option("--agg-front-rows").c_str());
  }
  // Experiments: hand off to the suffix exactly at this position.
  if (parser.check_cmd_option_exists("--handoff-at")) {
    opt.handoff_at = atoi(parser.get_cmd_option("--handoff-at").c_str());
  }
  if (parser.check_cmd_option_exists("--agg-work")) {
    opt.agg_work = atof(parser.get_cmd_option("--agg-work").c_str());
  }
  if (parser.check_cmd_option_exists("--agg-min-rows")) {
    opt.agg_min_rows = atoi(parser.get_cmd_option("--agg-min-rows").c_str());
  }
  opt.bfs_only = parser.check_cmd_option_exists("--bfs-only");

  std::vector<std::string> queries;
  bool batch = false;
  if (!collect_queries(query_arg, queries, batch))
    return 1;
  if (batch && parser.check_cmd_option_exists("--order")) {
    fprintf(stderr, "--order names the vertices of one query; it cannot be "
                    "combined with a query directory\n");
    return 2;
  }

  // Create the context and reserve the memory pool before any timer starts:
  // neither is part of the load time, of TOTAL_MS or of ALGO_MS.
  gpu_mem::init(pool_mb << 20);
  if (bench) {
    // Create the timing events before the algorithm starts; they are not part
    // of ALGO_MS either.
    algo_bench::enabled = true;
    algo_bench::init_events();
    algo_bench::begin_quiet();
  }

  // The data graph's NLF hash maps are only read by the host filter.
  const auto load_t0 = algo_bench::Clock::now();
  Graph G(data_path, opt.use_cpu_filter || opt.check_filter);
  const double graph_load_ms = algo_bench::since_ms(load_t0);
  // Query-independent index of the data graph.  It is part of the graph load
  // (not of ALGO_MS), so its cost is always reported next to it.
  const auto index_t0 = algo_bench::Clock::now();
  DataGraph DG(G);
  const double index_ms = algo_bench::since_ms(index_t0);
  printf("# Data graph load, time (ms): %.1f; index, time (ms): %.1f\n",
         graph_load_ms, index_ms);

  if (!batch) {
    unsigned long long result = 0;
    const int status = run_checked(opt, queries[0], G, DG, result);
    if (status != 0)
      return status;
    if (bench)
      algo_bench::end_quiet();
    print_init_ms();
    if (bench) {
      printf("LOAD_MS graph=%.1f index=%.1f (not part of ALGO_MS)\n",
             graph_load_ms, index_ms);
      algo_bench::print(result);
    }
    return 0;
  }

  // A batch.  Every query is announced by a QUERY line and followed by its
  // output; a query that fails is reported and the batch goes on.  --bench
  // keeps the diagnostics of the queries quiet, so the batch's own lines are
  // printed around it.
  if (bench) {
    say(bench, [&] {
      printf("LOAD_MS graph=%.1f index=%.1f (not part of ALGO_MS)\n",
             graph_load_ms, index_ms);
    });
  }
  int ok = 0;
  int failed = 0;
  bool filter_mismatch = false;
  double algo_ms = 0.0;
  // A query must return all of its device memory: what stays allocated would
  // add up over the batch.
  size_t held = gpu_mem::used_bytes();
  for (const std::string &query_path : queries) {
    say(bench, [&] { printf("QUERY %s\n", query_path.c_str()); });
    algo_bench::reset();
    unsigned long long result = 0;
    const int status = run_checked(opt, query_path, G, DG, result);
    if (status == 0) {
      ok++;
      if (bench) {
        algo_ms += algo_bench::total_ms();
        say(bench, [&] { algo_bench::print(result); });
      }
    } else {
      failed++;
      filter_mismatch = filter_mismatch || status == 3;
      fprintf(stderr, "QUERY_FAILED %s status=%d\n", query_path.c_str(),
              status);
      say(bench, [&] { printf("QUERY_FAILED status=%d\n", status); });
    }
    cudaCheck(cudaDeviceSynchronize());
    const size_t now = gpu_mem::used_bytes();
    if (now != held) {
      fprintf(stderr,
              "gpu_mem: %s left %lld bytes of device memory "
              "allocated\n",
              query_path.c_str(), (long long)now - (long long)held);
      held = now;
    }
  }
  if (bench)
    algo_bench::end_quiet();
  printf("BATCH queries=%zu ok=%d failed=%d", queries.size(), ok, failed);
  if (bench)
    printf(" algo_ms=%.4f", algo_ms);
  printf("\n");
  print_init_ms();
  return filter_mismatch ? 3 : failed > 0 ? 1 : 0;
}
