#include "bfs.h"
#include "candidate.h"
#include "graph.h"
#include "helper.h"
#include <climits>
#include <cstdint>

// Level-synchronous vertex-at-a-time extension kernel (the BFS prefix).
//
// A partial match is stored as a row of candidate indices, one per mapped query
// vertex position (the plan order renumbers query vertices, so position = query
// vertex id after the Graph(Q, order) renumbering).  Candidate lists come from
// the candidate graph, so a level is: pick the shortest backward-neighbour list
// of the next position, then validate each of its entries against the other
// backward neighbours, injectivity and the symmetry restriction.

namespace {

__device__ __forceinline__ int cand_count(const candidate_graph_GPU &cg,
                                          int u) {
  return cg.d_cand_offset[u + 1] - cg.d_cand_offset[u];
}

__device__ __forceinline__ bool contains(const candidate_graph_GPU &cg, int b,
                                         int u, int bcand, int ci) {
  CandLen_t l = 0;
  CandLen_t *lst = cg.d_get_candidates((char)b, (char)u, (CandLen_t)bcand, l);
  return binary_search<CandLen_t>(lst, l, (CandLen_t)ci);
}

// Pick the shortest backward-neighbour list.  Returns the index in bu[], or -1
// meaning "no backward neighbour: use the full candidate set of u".
__device__ __forceinline__ int pick_driver(const candidate_graph_GPU &cg,
                                           const int *sp, const int *bu,
                                           int nbu, int u, int *out_len) {
  if (nbu == 0) {
    *out_len = cand_count(cg, u);
    return -1;
  }
  int best = 0;
  int best_len = 1 << 30;
  for (int t = 0; t < nbu; t++) {
    CandLen_t l = 0;
    cg.d_get_candidates((char)bu[t], (char)u, (CandLen_t)sp[bu[t]], l);
    if ((int)l < best_len) {
      best_len = (int)l;
      best = t;
    }
  }
  *out_len = best_len;
  return best;
}

__device__ __forceinline__ bool validate_u(const candidate_graph_GPU &cg,
                                           const int *sp, const int *sud,
                                           int len, const int *bu, int nbu,
                                           int driver_t, int u, int ci) {
  int d = cg.d_get_mapped_v((char)u, (CandLen_t)ci);
  for (int p = 0; p < len; p++) {
    if (sud[p] == d)
      return false;
  }
  for (int t = 0; t < nbu; t++) {
    if (t == driver_t)
      continue;
    if (!contains(cg, bu[t], u, sp[bu[t]], ci))
      return false;
  }
  return true;
}

__device__ __forceinline__ int fetch_candidate(const candidate_graph_GPU &cg,
                                               const int *sp, const int *bu,
                                               int drv_t, int u, int idx) {
  if (drv_t < 0)
    return idx;
  CandLen_t l = 0;
  CandLen_t *lst = cg.d_get_candidates((char)bu[drv_t], (char)u,
                                       (CandLen_t)sp[bu[drv_t]], l);
  return (int)lst[idx];
}

__device__ __forceinline__ void write_partial(int *out, int *out_count, int cap,
                                              int out_len, const int *sp,
                                              int len, int a,
                                              unsigned long long *out_w,
                                              unsigned long long w,
                                              int *out_groups, int group) {
  int slot = atomicAdd(out_count, 1);
  if (slot >= cap)
    return;
  int *dst = out + (size_t)slot * out_len;
  for (int i = 0; i < len; i++)
    dst[i] = sp[i];
  dst[len] = a;
  // Multiplicity of the prefix partial this row was expanded from.  It is
  // meaningless before the first dedup (every row is 1) but has to be carried
  // from then on, otherwise a later merge would lose the earlier one.
  if (out_w)
    out_w[slot] = w;
  if (out_groups)
    out_groups[slot] = group;
}

// Number of ways to map the folded pendant u (anchor a) below a partial: `sp`
// holds the candidate indices of positions 0 .. len - 1 and `ci_new` the one
// of position len (-1: the partial ends at len - 1).  `sud`, when given, holds
// the data vertices of sp.  Same closed form as agg_pendant_count in
// suffix_dfs.cu: the anchor's list is sorted by data vertex; the restriction
// keeps the prefix below the smallest related image; every mapped vertex of
// u's label found in that prefix takes one candidate away.
__device__ __forceinline__ int fold_count(const candidate_graph_GPU &cg, int u,
                                          int a, unsigned s_mask,
                                          unsigned rel_mask, const int *sp,
                                          const int *sud, int len,
                                          int ci_new, int *choices) {
  CandLen_t len_a = 0;
  const CandLen_t *list = cg.d_get_candidates(
      (char)a, (char)u, (CandLen_t)(a == len ? ci_new : sp[a]), len_a);
  int n_list = (int)len_a;
  int bound = INT_MAX;
  if (rel_mask != 0) {
    unsigned m = rel_mask;
    while (m) {
      const int p = __ffs(m) - 1;
      m &= m - 1;
      const int dv = p == len ? cg.d_get_mapped_v((char)p, (CandLen_t)ci_new)
                     : sud      ? sud[p]
                                : cg.d_get_mapped_v((char)p, (CandLen_t)sp[p]);
      if (dv < bound)
        bound = dv;
    }
    // First list index whose data vertex is >= bound.
    int lo = 0, hi = n_list;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (cg.d_get_mapped_v((char)u, list[mid]) < bound)
        lo = mid + 1;
      else
        hi = mid;
    }
    n_list = lo;
  }
  if (choices) {
    *choices++ = list - cg.d_cg_array;
    *choices++ = n_list;
  }
  if (s_mask != 0) {
    int sub = 0;
    unsigned m = s_mask;
    while (m) {
      const int p = __ffs(m) - 1;
      m &= m - 1;
      const int dv = p == len ? cg.d_get_mapped_v((char)p, (CandLen_t)ci_new)
                     : sud      ? sud[p]
                                : cg.d_get_mapped_v((char)p, (CandLen_t)sp[p]);
      int excluded = -1;
      if (dv < bound) {
        // Each search uses the same range in the shared candidate list.
        int lo = 0, hi = n_list - 1;
        while (lo <= hi) {
          const int mid = (lo + hi) >> 1;
          const int w = cg.d_get_mapped_v((char)u, list[mid]);
          if (w == dv) {
            sub++;
            excluded = mid;
            break;
          }
          if (w < dv)
            lo = mid + 1;
          else
            hi = mid - 1;
        }
      }
      if (choices)
        *choices++ = excluded;
    }
    n_list -= sub;
  }
  return n_list;
}

// Ways to map the whole run below a partial, times `ways`.
__device__ __forceinline__ unsigned long long
fold_run(const candidate_graph_GPU &cg, const FoldPlan &fp,
         unsigned long long ways, const int *sp, const int *sud, int len,
         int ci_new, int *choices = nullptr) {
  for (int t = 0; t < fp.m && ways != 0; t++) {
    const int c = fold_count(cg, fp.start + t, fp.a[t], fp.s_mask[t],
                             fp.rel_mask[t], sp, sud, len, ci_new, choices);
    ways = c > 0 ? ways * (unsigned long long)c : 0ull;
    if (choices)
      choices += 2 + __popc(fp.s_mask[t]);
  }
  return ways;
}

} // namespace

// ---------------------------------------------------------------------------
// One thread per partial: the run is folded into its multiplicity.
template <bool Retain>
__global__ void r2match_fold_kernel(
    const candidate_graph_GPU cg, const FoldPlan fp,
    const int *__restrict__ in, const unsigned long long *__restrict__ in_w,
    int count, int len, int *__restrict__ out,
    unsigned long long *__restrict__ out_w, int *__restrict__ out_count,
    int cap, int last, unsigned long long *__restrict__ match_count,
    EnumerationFrontier history, FoldOutput folded) {
  __shared__ unsigned long long s_match;
  if (threadIdx.x == 0)
    s_match = 0;
  __syncthreads();
  unsigned long long acc = 0;
  const int stride = gridDim.x * blockDim.x;
  for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < count; p += stride) {
    const int *row = in + (size_t)p * len;
    const int group = history.layer ? history.group(p) : 0;
    const unsigned long long weight = (last && history.layer)
                                          ? history.layer->weights[group]
                                          : in_w ? in_w[p] : 1ull;
    int *choices = Retain ? folded.choices + (size_t)p * folded.width : nullptr;
    const unsigned long long ways =
        fold_run(cg, fp, weight, row, nullptr, len, -1, choices);
    if (ways == 0)
      continue;
    if (last) {
      acc += ways;
      continue;
    }
    const int slot = atomicAdd(out_count, 1);
    if (slot >= cap)
      continue;
    int *dst = out + (size_t)slot * (len + fp.m);
    for (int i = 0; i < len; i++)
      dst[i] = row[i];
    for (int i = 0; i < fp.m; i++)
      dst[len + i] = 0;
    out_w[slot] = ways;
    if constexpr (Retain) {
      folded.groups[slot] = p;
      folded.weights[p] = ways;
      if (folded.parents)
        folded.parents[p] = group;
    }
  }
  if (acc != 0)
    atomicAdd(&s_match, acc);
  __syncthreads();
  if (threadIdx.x == 0 && s_match > 0)
    atomicAdd(match_count, (unsigned long long)s_match);
}

void r2match_launch_fold(const candidate_graph_GPU &cg, const FoldPlan &plan,
                      const int *d_in, const unsigned long long *d_in_w,
                      int count, int len, int *d_out,
                      unsigned long long *d_out_w, int *d_out_count, int cap,
                      int blocks, int last, unsigned long long *d_match,
                      EnumerationFrontier history, FoldOutput folded) {
  const int threads = 256;
  const int need = (count + threads - 1) / threads;
  if (need < blocks)
    blocks = need;
  if (blocks < 1)
    blocks = 1;
  if (folded.choices)
    r2match_fold_kernel<true><<<blocks, threads>>>(
        cg, plan, d_in, d_in_w, count, len, d_out, d_out_w, d_out_count,
        cap, last, d_match, history, folded);
  else
    r2match_fold_kernel<false><<<blocks, threads>>>(
        cg, plan, d_in, d_in_w, count, len, d_out, d_out_w, d_out_count,
        cap, last, d_match, history, folded);
}

// ---------------------------------------------------------------------------
// One warp per partial, one lane per candidate of the last enumerated
// position; every valid candidate contributes the folded run behind it.
__global__ void r2match_front_kernel(
    const candidate_graph_GPU cg, const LevelMeta gm, const FoldPlan fp,
    const int *__restrict__ in, int count, int len,
    unsigned long long *__restrict__ match_count,
    const unsigned int *__restrict__ partial_order,
    const unsigned long long *__restrict__ in_w, EnumerationFrontier history) {
  extern __shared__ int smem[];
  __shared__ unsigned long long s_match;
  if (threadIdx.x == 0)
    s_match = 0;
  __syncthreads();
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp_local = tid >> 5;
  int warps_blk = blockDim.x >> 5;
  int *sp = smem + warp_local * (2 * R2MATCH_MAXV);
  int *sud = sp + R2MATCH_MAXV;

  int u = gm.u;
  int gwarp = blockIdx.x * warps_blk + warp_local;
  int nwarps = gridDim.x * warps_blk;
  unsigned long long acc = 0;

  for (int p = gwarp; p < count; p += nwarps) {
    if (lane < len) {
      sp[lane] = in[(size_t)p * len + lane];
      sud[lane] = cg.d_get_mapped_v((char)lane, (CandLen_t)sp[lane]);
    }
    __syncwarp();
    const unsigned long long pw = history.layer
                                      ? history.layer->weights[history.group(p)]
                                      : in_w ? in_w[p] : 1ull;
    int drv_len = 0;
    int drv_t = pick_driver(cg, sp, gm.bu, gm.nbu, u, &drv_len);
    for (int t = lane; t < drv_len; t += 32) {
      int ci = fetch_candidate(cg, sp, gm.bu, drv_t, u, t);
      if (!validate_u(cg, sp, sud, len, gm.bu, gm.nbu, drv_t, u, ci)) {
        continue;
      }
      if (partial_order != nullptr) {
        int du = cg.d_get_mapped_v((char)u, (CandLen_t)ci);
        bool ordered_ok = true;
        for (int j = 0; j < len; j++) {
          if ((partial_order[j] >> u) & 1u) {
            if (du > sud[j]) {
              ordered_ok = false;
              break;
            }
          }
        }
        if (!ordered_ok)
          continue;
      }
      acc += fold_run(cg, fp, pw, sp, sud, len, ci);
    }
    __syncwarp();
  }
  if (acc != 0)
    atomicAdd(&s_match, acc);
  __syncthreads();
  if (threadIdx.x == 0 && s_match > 0) {
    atomicAdd(match_count, (unsigned long long)s_match);
  }
}

void r2match_launch_front(const candidate_graph_GPU &cg, const LevelMeta &meta,
                       const FoldPlan &plan, const int *d_in,
                       const unsigned long long *d_in_w, int count, int len,
                       int blocks, unsigned long long *d_match,
                       const unsigned int *partial_order,
                       EnumerationFrontier history) {
  int threads = 256;
  int warps_blk = threads / 32;
  int need = (count + warps_blk - 1) / warps_blk;
  if (need < blocks)
    blocks = need;
  if (blocks < 1)
    blocks = 1;
  size_t shmem = (size_t)warps_blk * 2 * R2MATCH_MAXV * sizeof(int);
  r2match_front_kernel<<<blocks, threads, shmem>>>(cg, meta, plan, d_in, count,
                                                len, d_match, partial_order,
                                                d_in_w, history);
}

// ---------------------------------------------------------------------------
// One warp per partial, one lane per candidate of the next query vertex.
__global__ void r2match_vertex_kernel(
    const candidate_graph_GPU cg, const LevelMeta gm,
    const int *__restrict__ in, int count, int len, int *__restrict__ out,
    int *__restrict__ out_count, int out_len, int cap, int last,
    unsigned long long *__restrict__ match_count,
    const unsigned int *__restrict__ partial_order,
    const unsigned long long *__restrict__ in_w,
    unsigned long long *__restrict__ out_w, EnumerationFrontier history,
    int *__restrict__ out_groups) {
  extern __shared__ int smem[];
  __shared__ unsigned long long s_match;
  if (threadIdx.x == 0)
    s_match = 0;
  __syncthreads();
  int tid = threadIdx.x;
  int lane = tid & 31;
  int warp_local = tid >> 5;
  int warps_blk = blockDim.x >> 5;
  int *sp = smem + warp_local * (2 * R2MATCH_MAXV);
  int *sud = sp + R2MATCH_MAXV;

  int u = gm.u;
  int gwarp = blockIdx.x * warps_blk + warp_local;
  int nwarps = gridDim.x * warps_blk;

  for (int p = gwarp; p < count; p += nwarps) {
    if (lane < len) {
      sp[lane] = in[(size_t)p * len + lane];
      sud[lane] = cg.d_get_mapped_v((char)lane, (CandLen_t)sp[lane]);
    }
    __syncwarp();
    const int group = history.layer ? history.group(p) : 0;
    const unsigned long long pw = (last && history.layer)
                                      ? history.layer->weights[group]
                                      : in_w ? in_w[p] : 1ull;
    int drv_len = 0;
    int drv_t = pick_driver(cg, sp, gm.bu, gm.nbu, u, &drv_len);
    for (int t = lane; t < drv_len; t += 32) {
      int ci = fetch_candidate(cg, sp, gm.bu, drv_t, u, t);
      if (!validate_u(cg, sp, sud, len, gm.bu, gm.nbu, drv_t, u, ci)) {
        continue;
      }
      if (partial_order != nullptr) {
        // Symmetry restriction: when relation[j] orders position u
        // against mapped position j, require data(u) < data(j).
        int du = cg.d_get_mapped_v((char)u, (CandLen_t)ci);
        bool ordered_ok = true;
        for (int j = 0; j < len; j++) {
          if ((partial_order[j] >> u) & 1u) {
            if (du > sud[j]) {
              ordered_ok = false;
              break;
            }
          }
        }
        if (!ordered_ok)
          continue;
      }
      if (last) {
        atomicAdd(&s_match, pw);
      } else {
        write_partial(out, out_count, cap, out_len, sp, len, ci, out_w, pw,
                      out_groups, group);
      }
    }
    __syncwarp();
  }
  __syncthreads();
  if (threadIdx.x == 0 && s_match > 0) {
    atomicAdd(match_count, (unsigned long long)s_match);
  }
}

void r2match_launch_level(const candidate_graph_GPU &cg, const LevelMeta &meta,
                       const int *d_in, const unsigned long long *d_in_w,
                       int count, int len, int *d_out,
                       unsigned long long *d_out_w, int *d_out_count,
                       int out_len, int cap, int blocks, int last,
                       unsigned long long *d_match,
                       const unsigned int *partial_order,
                       EnumerationFrontier history, int *d_out_groups) {
  int threads = 256;
  int warps_blk = threads / 32;
  int need = (count + warps_blk - 1) / warps_blk;
  if (need < blocks)
    blocks = need;
  if (blocks < 1)
    blocks = 1;
  size_t shmem = (size_t)warps_blk * 2 * R2MATCH_MAXV * sizeof(int);
  r2match_vertex_kernel<<<blocks, threads, shmem>>>(
      cg, meta, d_in, count, len, d_out, d_out_count, out_len, cap, last,
      d_match, partial_order, d_in_w, d_out_w, history, d_out_groups);
}
