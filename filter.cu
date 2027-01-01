#include "filter.h"
#include "helper.h"
#include "query_error.h"

#include <chrono>
#include <cstring>
#include <cuda_runtime.h>
#include <string>

// GPU candidate filter.
//
// The design follows FSSM-64mem's filter (one bitmap row per query vertex,
// written by a filter kernel and compacted with a popcount scan) and changes
// what dominated its cost:
//
//   * FSSM visits every data vertex and rebuilds its neighbour-label histogram
//     by walking the adjacency (a label gather per neighbour).  Here only the
//     vertices carrying a query label are visited, and with at most 64 labels
//     the test is two 64-bit signature compares per vertex; only a required
//     count of three or more reads the run directory.  The adjacency is never
//     touched.
//   * A row has one bit per vertex of the query vertex's label bucket (the
//     index numbers the vertices by label), not one per data vertex, so the
//     bitmap, the refinement sweeps and the compaction are all smaller by
//     roughly the number of labels.
//   * The refinement only reads the run of the adjacency that holds the query
//     neighbour's label, and stops at the first supporting neighbour.
//   * All rows are compacted together, and the compaction also yields the
//     candidate-set offsets.
//
// One warp owns one bitmap word in every kernel: its 32 lanes test the 32
// vertices of the word and the word is written once from the ballot.  So there
// are no atomics, the bitmap needs no clearing, and an empty word costs the
// refinement a single read.
//
// Stages (all on the default stream; the host waits once, in the readback of
// the candidate-set offsets):
//   nlf_kernel     one warp per (distinct query label, bucket word)
//   refine_kernel  one launch per step, one warp per word of that row
//   count_kernel   popcount per block of words (skipped for a single block)
//   write_kernel   ranks the words and emits the candidates in ascending order

namespace {

#define FQ_MAXV QVMAX
#define FQ_MAXREQ (QVMAX * QVMAX)

// Passed to the kernels by value (about 3 KB; the argument limit is 4 KB).
struct FilterQuery {
  int n;       // query vertices
  int exact;   // the signatures are exact (at most 64 labels)
  int ngroups; // distinct labels of the feasible query vertices
  int group_wbase[FQ_MAXV + 1]; // prefix sums of the group row lengths (words)
  int group_begin[FQ_MAXV];     // first position of the group's bucket
  int group_len[FQ_MAXV];       // vertices in the group's bucket
  int group_uoff[FQ_MAXV + 1];  // group -> range in group_u
  int group_u[FQ_MAXV];         // query vertices by group
  // Row of query vertex u: bitmap words [row_off[u], row_off[u + 1]), bit b of
  // the row is position row_begin[u] + b.  An infeasible vertex has no words.
  int row_off[FQ_MAXV + 1];
  int row_begin[FQ_MAXV];
  // Signature bits every candidate of u must have.
  unsigned long long need_any[FQ_MAXV];
  unsigned long long need_two[FQ_MAXV];
  // NLF entries the signatures do not decide: all of them when the signatures
  // are not exact, those with a count of three or more otherwise.
  int req_off[FQ_MAXV + 1];
  int req_label[FQ_MAXREQ];
  int req_count[FQ_MAXREQ];
};

struct RefineStep {
  int step;  // 1-based index of this step; the NLF stage counts as step 0
  int prev;  // step of the previous refinement of u, -1 if this is the first
  int u;
  int row;   // first bitmap word of row u
  int words; // length of row u
  int begin; // position of bit 0 of row u
  int kill;  // some query neighbour of u has no row: u keeps no candidate
  int nnb;
  int nb_u[FQ_MAXV];     // query neighbours of u
  int nb_label[FQ_MAXV]; // their dense labels
  int nb_row[FQ_MAXV];   // first bitmap word of their rows
  int nb_begin[FQ_MAXV]; // position of bit 0 of their rows
};

__device__ __forceinline__ int find_run(const int *__restrict__ run_label,
                                        int lo, int hi, int label) {
  const int end = hi;
  while (lo < hi) {
    const int mid = (lo + hi) >> 1;
    if (run_label[mid] < label)
      lo = mid + 1;
    else
      hi = mid;
  }
  return (lo < end && run_label[lo] == label) ? lo : -1;
}

// Run of position p with neighbours labelled `label`, or -1.  `any` is the
// signature of p.  run_label is only read when the signatures are not exact.
__device__ __forceinline__ int
lookup_run(int exact, unsigned long long any, const int *__restrict__ vrun,
           const int *__restrict__ run_label, int p, int label) {
  if (exact) {
    if (!((any >> label) & 1ull))
      return -1;
    return vrun[p] + __popcll(any & ((1ull << label) - 1ull));
  }
  return find_run(run_label, vrun[p], vrun[p + 1], label);
}

__global__ void nlf_kernel(const FilterQuery fq,
                           const DataGraph::VertexSig *__restrict__ sig,
                           const int *__restrict__ vrun,
                           const int *__restrict__ run_label,
                           const int *__restrict__ run_start,
                           unsigned *__restrict__ bitmap,
                           int *__restrict__ changed) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < FQ_MAXV)
    changed[tid] = 0;
  const int lane = tid & 31;
  const int w = tid >> 5;
  if (w >= fq.group_wbase[fq.ngroups])
    return;
  int g = 0;
  while (w >= fq.group_wbase[g + 1])
    g++;
  const int word = w - fq.group_wbase[g];
  const int idx = word * 32 + lane;
  const bool valid = idx < fq.group_len[g];
  const int p = fq.group_begin[g] + idx;
  DataGraph::VertexSig s = {0ull, 0ull};
  if (valid)
    s = sig[p];
  for (int k = fq.group_uoff[g]; k < fq.group_uoff[g + 1]; k++) {
    const int u = fq.group_u[k];
    bool ok = valid && (s.any & fq.need_any[u]) == fq.need_any[u] &&
              (s.two & fq.need_two[u]) == fq.need_two[u];
    for (int j = fq.req_off[u]; ok && j < fq.req_off[u + 1]; j++) {
      const int r =
          lookup_run(fq.exact, s.any, vrun, run_label, p, fq.req_label[j]);
      ok = r >= 0 && (run_start[r + 1] - run_start[r]) >= fq.req_count[j];
    }
    const unsigned m = __ballot_sync(0xffffffffu, ok);
    if (lane == 0)
      bitmap[fq.row_off[u] + word] = m;
  }
}

// One refinement step for query vertex st.u: drop every candidate that has no
// neighbour among the candidates of some query neighbour of u.  The step
// writes row u and only reads the rows of u's neighbours, so the candidates of
// u are independent of one another and the parallel step is identical to the
// sequential one.
//
// changed[x] is the last step that removed a candidate of x.  If no neighbour
// of u lost a candidate since u was last refined, every candidate of u still
// has the support it was kept for, and the step is skipped.
__global__ void refine_kernel(const RefineStep st, int exact,
                              const DataGraph::VertexSig *__restrict__ sig,
                              const int *__restrict__ vrun,
                              const int *__restrict__ run_label,
                              const int *__restrict__ run_start,
                              const int *__restrict__ adj, unsigned *bitmap,
                              int *changed) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = tid & 31;
  const int w = tid >> 5;
  if (w >= st.words)
    return;
  if (st.prev >= 0) {
    bool stale = false;
    for (int k = 0; k < st.nnb; k++)
      stale |= changed[st.nb_u[k]] > st.prev;
    if (!stale)
      return;
  }
  const unsigned word = bitmap[st.row + w];
  if (word == 0)
    return;
  bool ok = ((word >> lane) & 1u) && !st.kill;
  if (ok) {
    const int p = st.begin + w * 32 + lane;
    const unsigned long long any = sig[p].any;
    for (int k = 0; ok && k < st.nnb; k++) {
      const int r = lookup_run(exact, any, vrun, run_label, p, st.nb_label[k]);
      bool found = false;
      if (r >= 0) {
        const unsigned *row = bitmap + st.nb_row[k];
        const int base = st.nb_begin[k];
        const int e = run_start[r + 1];
        for (int q = run_start[r]; q < e; q++) {
          const int b = adj[q] - base;
          if ((row[b >> 5] >> (b & 31)) & 1u) {
            found = true;
            break;
          }
        }
      }
      ok = found;
    }
  }
  const unsigned m = __ballot_sync(0xffffffffu, ok);
  if (lane == 0 && m != word) {
    bitmap[st.row + w] = m;
    changed[st.u] = st.step;
  }
}

// block_sum[b] = number of candidates in the words of block b.
__global__ void count_kernel(const unsigned *__restrict__ bitmap, int cells,
                             int *__restrict__ block_sum) {
  __shared__ int total;
  if (threadIdx.x == 0)
    total = 0;
  __syncthreads();
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  int c = i < cells ? __popc(bitmap[i]) : 0;
  for (int off = 16; off > 0; off >>= 1)
    c += __shfl_down_sync(0xffffffffu, c, off);
  if ((threadIdx.x & 31) == 0 && c)
    atomicAdd(&total, c);
  __syncthreads();
  if (threadIdx.x == 0)
    block_sum[blockIdx.x] = total;
}

// One thread per bitmap word: rank the word among all words (block sums of
// the blocks before, then a scan inside the block), emit its candidates as
// positions and as vertex ids, and record where every row starts.  A
// single-block launch does not read block_sum.
__global__ void write_kernel(const FilterQuery fq,
                             const unsigned *__restrict__ bitmap,
                             const int *__restrict__ block_sum,
                             const int *__restrict__ vertex_of,
                             int *__restrict__ offsets,
                             int *__restrict__ out_pos,
                             int *__restrict__ out_id) {
  __shared__ int warp_total[32];
  __shared__ int block_base;
  const int cells = fq.row_off[fq.n];
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  unsigned w = i < cells ? bitmap[i] : 0u;
  const int c = __popc(w);
  int incl = c;
  for (int off = 1; off < 32; off <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, off);
    if (lane >= off)
      incl += t;
  }
  if (lane == 31)
    warp_total[warp] = incl;
  int before = 0;
  for (int j = threadIdx.x; j < (int)blockIdx.x; j += blockDim.x)
    before += block_sum[j];
  for (int off = 16; off > 0; off >>= 1)
    before += __shfl_down_sync(0xffffffffu, before, off);
  if (threadIdx.x == 0)
    block_base = 0;
  __syncthreads();
  if (lane == 0 && before)
    atomicAdd(&block_base, before);
  __syncthreads();
  if (i >= cells)
    return;
  int rank = block_base + incl - c;
  for (int j = 0; j < warp; j++)
    rank += warp_total[j];

  int u = 0;
  while (i >= fq.row_off[u + 1])
    u++;
  // The first word of row u also starts the empty rows right before it; the
  // last word ends row u and the empty rows after it.
  if (i == fq.row_off[u])
    for (int e = u; e >= 0 && fq.row_off[e] == i; e--)
      offsets[e] = rank;
  if (i == cells - 1)
    for (int e = fq.n; e > u; e--)
      offsets[e] = rank + c;
  const int base = fq.row_begin[u] + ((i - fq.row_off[u]) << 5);
  while (w) {
    const int p = base + (__ffs(w) - 1);
    out_pos[rank] = p;
    out_id[rank] = vertex_of[p];
    rank++;
    w &= w - 1;
  }
}

__global__ void empty_kernel() {}

inline int blocks_for(int threads) { return std::max(1, (threads + 255) / 256); }

// Development build (-DFILTER_PROFILE=ON): synchronise after every stage and
// print its time.  The synchronisations make the total slower than the normal
// build, so the lines are for attribution only.
#ifdef FILTER_PROFILE
#define FILTER_STAGE(name)                                                     \
  do {                                                                         \
    cudaDeviceSynchronize();                                                   \
    const auto now_ = std::chrono::steady_clock::now();                        \
    fprintf(stderr, "FILTER_STAGE %-8s %.4f ms\n", name,                       \
            std::chrono::duration<double, std::milli>(now_ - stage_t_).count());\
    stage_t_ = now_;                                                           \
  } while (0)
#else
#define FILTER_STAGE(name)
#endif

using Clock = std::chrono::steady_clock;
inline double ms_between(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

} // namespace

void gpu_filter_load() {
  empty_kernel<<<1, 1>>>();
  cudaCheck(cudaDeviceSynchronize());
}

FilterTiming gpu_filter(const Graph &Q, DataGraph &D) {
  const auto t0 = Clock::now();
  const int n = Q.vcount();
  if (n > FQ_MAXV) {
    throw QueryError("gpu_filter: query has " + std::to_string(n) +
                     " vertices, limit is " + std::to_string(FQ_MAXV));
  }

  // ---- query side (host) ----
  FilterQuery fq;
  memset(&fq, 0, sizeof(fq));
  fq.n = n;
  fq.exact = D.exact_sig ? 1 : 0;
  int qlabel[FQ_MAXV];
  for (int u = 0; u < n; u++)
    qlabel[u] = D.dense_label(Q.label(u));
  // A query vertex whose label, or one of whose neighbour labels, does not
  // occur in the data graph has no candidate; it gets no bitmap row.
  bool feasible[FQ_MAXV];
  int nreq = 0;
  for (int u = 0; u < n; u++) {
    feasible[u] = qlabel[u] >= 0;
    fq.req_off[u] = nreq;
    for (const auto &p : Q.nlf_[u]) {
      const int l = D.dense_label(p.first);
      if (l < 0) {
        feasible[u] = false;
        continue;
      }
      fq.need_any[u] |= 1ull << (l & 63);
      if (p.second >= 2)
        fq.need_two[u] |= 1ull << (l & 63);
      if (D.exact_sig && p.second <= 2)
        continue;
      if (nreq >= FQ_MAXREQ)
        throw QueryError("gpu_filter: too many NLF entries");
      fq.req_label[nreq] = l;
      fq.req_count[nreq] = p.second;
      nreq++;
    }
  }
  fq.req_off[n] = nreq;
  // Rows, in query-vertex order.
  for (int u = 0; u < n; u++) {
    int words = 0;
    if (feasible[u]) {
      fq.row_begin[u] = D.bucket_off[qlabel[u]];
      words = (D.bucket_off[qlabel[u] + 1] - fq.row_begin[u] + 31) / 32;
    }
    fq.row_off[u + 1] = fq.row_off[u] + words;
  }
  const int cells = fq.row_off[n];
  // Group the feasible query vertices by label.
  {
    int group_label[FQ_MAXV];
    int group_of[FQ_MAXV];
    for (int u = 0; u < n; u++) {
      group_of[u] = -1;
      if (!feasible[u])
        continue;
      int g = 0;
      while (g < fq.ngroups && group_label[g] != qlabel[u])
        g++;
      if (g == fq.ngroups)
        group_label[fq.ngroups++] = qlabel[u];
      group_of[u] = g;
    }
    int k = 0;
    for (int g = 0; g < fq.ngroups; g++) {
      const int l = group_label[g];
      fq.group_begin[g] = D.bucket_off[l];
      fq.group_len[g] = D.bucket_off[l + 1] - D.bucket_off[l];
      fq.group_wbase[g + 1] = fq.group_wbase[g] + (fq.group_len[g] + 31) / 32;
      fq.group_uoff[g] = k;
      for (int u = 0; u < n; u++)
        if (group_of[u] == g)
          fq.group_u[k++] = u;
    }
    fq.group_uoff[fq.ngroups] = k;
  }

  // Refinement schedule: the query vertices in BFS order, then in reverse.
  // The reverse pass starts at the vertex the forward pass ended with; nothing
  // changed in between, so that step is left out.
  std::vector<int> bfs_order;
  Q.generate_bfs_order(bfs_order);
  std::vector<int> schedule(bfs_order);
  for (int idx = (int)bfs_order.size() - 2; idx >= 0; idx--)
    schedule.push_back(bfs_order[idx]);
  RefineStep steps[2 * FQ_MAXV];
  int nsteps = 0;
  {
    int last_step[FQ_MAXV];
    for (int u = 0; u < n; u++)
      last_step[u] = -1;
    for (int u : schedule) {
      if (!feasible[u] || Q.adj_[u].empty())
        continue;
      RefineStep &st = steps[nsteps];
      memset(&st, 0, sizeof(st));
      st.step = nsteps + 1;
      st.prev = last_step[u];
      st.u = u;
      st.row = fq.row_off[u];
      st.words = fq.row_off[u + 1] - fq.row_off[u];
      st.begin = fq.row_begin[u];
      for (int uu : Q.adj_[u]) {
        if (!feasible[uu])
          st.kill = 1;
        st.nb_u[st.nnb] = uu;
        st.nb_label[st.nnb] = qlabel[uu];
        st.nb_row[st.nnb] = fq.row_off[uu];
        st.nb_begin[st.nnb] = fq.row_begin[uu];
        st.nnb++;
      }
      last_step[u] = st.step;
      nsteps++;
    }
  }
  const auto t1 = Clock::now();

  // ---- device ----
#ifdef FILTER_PROFILE
  auto stage_t_ = std::chrono::steady_clock::now();
#endif
  int *offsets = D.h_out;
  if (cells > 0) {
    nlf_kernel<<<blocks_for(fq.group_wbase[fq.ngroups] * 32), 256>>>(
        fq, D.d_sig, D.d_vrun, D.d_run_label, D.d_run_start, D.d_bitmap,
        D.d_changed);
    FILTER_STAGE("nlf");
    for (int i = 0; i < nsteps; i++)
      refine_kernel<<<blocks_for(steps[i].words * 32), 256>>>(
          steps[i], fq.exact, D.d_sig, D.d_vrun, D.d_run_label, D.d_run_start,
          D.d_adj, D.d_bitmap, D.d_changed);
    FILTER_STAGE("refine");
    const int blocks = blocks_for(cells);
    if (blocks > 1)
      count_kernel<<<blocks, 256>>>(D.d_bitmap, cells, D.d_block_sum);
    write_kernel<<<blocks, 256>>>(fq, D.d_bitmap, D.d_block_sum, D.d_vertex_of,
                                  D.d_out, D.d_out_positions(), D.d_ids);
    cudaCheck(cudaMemcpy(offsets, D.d_out, (n + 1) * sizeof(int),
                         cudaMemcpyDeviceToHost));
    FILTER_STAGE("compact");
    const int total = offsets[n];
    if (total > 0)
      cudaCheck(cudaMemcpy(D.h_out + (FQ_MAXV + 1), D.d_out_positions(),
                           (size_t)total * sizeof(int),
                           cudaMemcpyDeviceToHost));
    FILTER_STAGE("readback");
    cudaCheck(cudaGetLastError());
  } else {
    for (int u = 0; u <= n; u++)
      offsets[u] = 0;
  }
  const auto t2 = Clock::now();

  FilterTiming t;
  t.host_ms = ms_between(t0, t1);
  t.device_ms = ms_between(t1, t2);
  return t;
}

namespace {

// The host filter of engine/hybrid, unchanged in what it computes.
void host_filter_sets(Graph &Q, Graph &G, std::vector<std::vector<int>> &cand) {
  const int n = Q.vcount();
  cand.assign(n, std::vector<int>());
  for (int u = 0; u < n; u++) {
    for (int v : G.label_vertex_mapping_[Q.label(u)]) {
      bool fail = false;
      for (const auto &p : Q.nlf_[u]) {
        if (p.second > G.nlf_[v][p.first]) {
          fail = true;
          break;
        }
      }
      if (!fail)
        cand[u].emplace_back(v);
    }
    std::sort(cand[u].begin(), cand[u].end());
  }

  std::vector<std::vector<bool>> B(n);
  for (int u = 0; u < n; u++) {
    B[u].resize(G.vcount(), false);
    for (int v : cand[u])
      B[u][v] = true;
  }

  std::vector<int> bfs_order;
  Q.generate_bfs_order(bfs_order);
  auto refine_vertex = [&](int u) {
    for (int i = (int)cand[u].size() - 1; i >= 0; i--) {
      const int v = cand[u][i];
      for (int uu : Q.adj_[u]) {
        bool found = false;
        for (int vv : G.adj_[v]) {
          if (B[uu][vv]) {
            found = true;
            break;
          }
        }
        if (!found) {
          cand[u].erase(cand[u].begin() + i);
          B[u][v] = false;
          break;
        }
      }
    }
  };
  for (int u : bfs_order)
    refine_vertex(u);
  for (int idx = n - 1; idx >= 0; idx--)
    refine_vertex(bfs_order[idx]);
}

} // namespace

// Reference filter.  The sets are computed on the host and then stored in the
// DataGraph workspace in the form gpu_filter leaves them in.
FilterTiming cpu_filter(Graph &Q, Graph &G, DataGraph &D) {
  const auto t0 = Clock::now();
  const int n = Q.vcount();
  std::vector<std::vector<int>> cand;
  host_filter_sets(Q, G, cand);

  // Same label and ascending ids, so the positions are ascending too.
  int *offsets = D.h_out;
  int *positions = D.h_out + (QVMAX + 1);
  std::vector<int> ids;
  offsets[0] = 0;
  for (int u = 0; u < n; u++) {
    for (int v : cand[u]) {
      positions[ids.size()] = D.pos_of[v];
      ids.push_back(v);
    }
    offsets[u + 1] = (int)ids.size();
  }
  FilterTiming t;
  t.host_ms = ms_between(t0, Clock::now());
  if (!ids.empty())
    cudaCheck(cudaMemcpy(D.d_ids, ids.data(), ids.size() * sizeof(int),
                         cudaMemcpyHostToDevice));
  return t;
}

bool filter_result_matches_host(Graph &Q, Graph &G, DataGraph &D) {
  const int n = Q.vcount();
  std::vector<std::vector<int>> cand;
  host_filter_sets(Q, G, cand);
  const int *offsets = D.out_offsets();
  const int *positions = D.out_positions();
  std::vector<int> ids(std::max(1, offsets[n]));
  if (offsets[n] > 0)
    cudaCheck(cudaMemcpy(ids.data(), D.d_ids, (size_t)offsets[n] * sizeof(int),
                         cudaMemcpyDeviceToHost));
  bool same = offsets[0] == 0;
  for (int u = 0; u < n; u++) {
    const int len = offsets[u + 1] - offsets[u];
    bool ok = len == (int)cand[u].size();
    for (int i = 0; ok && i < len; i++)
      ok = ids[offsets[u] + i] == cand[u][i] &&
           positions[offsets[u] + i] == D.pos_of[cand[u][i]];
    if (!ok) {
      fprintf(stderr, "FILTER_CHECK query vertex %d differs: %d candidates, "
                      "host filter has %zu\n",
              u, len, cand[u].size());
      same = false;
    }
  }
  return same;
}
