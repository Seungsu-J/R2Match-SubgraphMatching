#include "bench.h"
#include "candidate.h"
#include "dfs_stk.h"
#include "gpu_mem.h"
#include "graph.h"
#include "helper.h"
#include "idle_queue.h"
#include "params.h"
#include "suffix.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thrust/device_vector.h>
#include <thrust/sort.h>
#include <type_traits>

// Optional per-level profiler for the DFS suffix (build with -DDFS_PROFILE).
//
// Every warp owns a private slot, so the counters are plain read-modify-write
// and the only cost is a few scalar accesses by lane 0 per level execution.
// Counters per level d:
//   0: level executions (warp iterations that expanded position d)
//   1: candidate tasks handed to lanes     -> fill = tasks / (32 * exec)
//   2: lane extensions that survived       -> fanout = succ / tasks
//   3: warp cycles spent in the level      -> cycle share across levels
// The level index is the query position being expanded, so the table shows
// exactly how the DFS suffix spends its time and where lanes go idle.
#ifdef DFS_PROFILE
#define PROF_STRIDE 4
#endif

// Ablation switch (development only): pretend every injectivity comparison
// passes, which removes the ancestor-chain loads and compares from the walk.
// Used to measure how much of the DFS time the injectivity chain costs; the
// resulting counts are wrong, the control flow is (almost) unchanged.
#ifdef DFS_NOINJ
#define INJ_FAIL(a, b) false
#else
#define INJ_FAIL(a, b) ((a) == (b))
#endif

// gMatch-style fine-grained DFS adapted to consume prefix partials from a flat
// level buffer instead of the MemManager pool.  Used as the suffix of the V/E
// engine for large-output queries: the BFS prefix builds at most ~10^6 partials
// with V/E groups, then this kernel counts the remaining vertex extensions
// without materializing intermediate levels.
//
// The DFS machinery (task batching, per-warp shared-memory stacks, work
// stealing) is ported from gMatch (SJTU-Liquid/gMatch); only the initial
// partial source and the entry point are new.

struct SuffixPrefix {
  EnumerationFrontier history;
  const int *order;
  int stride;

  __device__ int source_row(int i) const { return order ? order[i] : i * stride; }
};

// A stack column records its root lane. The per-warp root values carry the
// group's index in enumeration mode and the multiplicity in count mode. A
// work steal copies the root values together with the stack.
static __device__ __forceinline__ unsigned long long
root_weight(const stk_elem *stk, const unsigned long long *root_values,
            int warp_local, int this_u, int begin_len, int col,
            const EnumerationLayer *history) {
  const int root = (this_u == begin_len) ? col : (int)stk[this_u - 1].root[col];
  const unsigned long long value = root_values[warp_local * UNROLL_MIN + root];
  return history ? history->weights[value] : value;
}

// Walk backwards once as the caller visits successively lower positions.
static __device__ __forceinline__ CandLen_t
agg_mapped_index(const stk_elem *stk, const stk_elem_fixed *fixed,
                 int begin_len, int this_u, int lane_v, int p, int &depth,
                 int &column) {
  if (p == this_u)
    return (CandLen_t)lane_v;
  for (; depth > p && depth >= begin_len; --depth)
    column = stk[depth].parent_idx[column];
  return p < begin_len ? fixed[p].mapped_idx[column] : stk[p].mapped_idx[column];
}

// Number of ways to map one aggregated pendant u (anchor a) below the partial
// that ends with candidate lane_v at position this_u.  `lane_parent_idx` is
// the lane's parent column at level this_u - 1.
//
// The candidates are the list of a's image, which is sorted by data vertex.
//  - Symmetry: a relation p -> u requires data(u) < data(p), so only the list
//    prefix below min_p data(p) is valid.
//  - Injectivity: a mapped vertex can collide only if it shares u's label;
//    each one found in the (bounded) list takes one candidate away.  The list
//    is not modified, so every bisection uses the same range.
// Each walk goes down the stack once: the mask positions are visited in
// descending order and the column is carried along.  Levels below begin_len
// are the flat prefix rows, so the column stops changing there.
template <bool UseIndex>
static __device__ __forceinline__ int
agg_pendant_count(const candidate_graph_GPU &cg, int u, int a, unsigned s_mask,
                  unsigned rel_mask, const stk_elem *stk,
                  const stk_elem_fixed *fixed, int begin_len, int this_u,
                  int lane_v, int lane_parent_idx) {
  int anchor_depth = this_u - 1;
  int anchor_column = lane_parent_idx;
  const CandLen_t idx_a = agg_mapped_index(stk, fixed, begin_len, this_u, lane_v,
                                          a, anchor_depth, anchor_column);
  CandLen_t len_a = 0;
  CandLen_t *list = cg.d_get_candidates((char)a, (char)u, idx_a, len_a);

  int bound = INT_MAX;
  if (rel_mask != 0) {
    unsigned rmask = rel_mask;
    int j = this_u - 1;
    int cur = lane_parent_idx;
    while (rmask) {
      const int p = 31 - __clz(rmask);
      rmask &= ~(1u << p);
      const CandLen_t idx_p = agg_mapped_index(stk, fixed, begin_len, this_u,
                                              lane_v, p, j, cur);
#ifdef DFS_AGG_INDEX
      if constexpr (UseIndex) {
        bound = min(bound, static_cast<int>(cg.agg_index(p, u, idx_p) >> 1));
        continue;
      }
#endif
      bound = min(bound, cg.d_get_mapped_v((char)p, idx_p));
    }
    // Keep only indices below the first disallowed value in the sorted list.
    int lo = 0, hi = (int)len_a;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      const int value = UseIndex ? list[mid] : cg.d_get_mapped_v((char)u, list[mid]);
      if (value < bound)
        lo = mid + 1;
      else
        hi = mid;
    }
    len_a = (CandLen_t)lo;
  }

  if (s_mask != 0) {
    const int search_hi = (int)len_a - 1;
    int sub = 0;
    unsigned m = s_mask;
    int j = this_u - 1;
    int cur = lane_parent_idx;
    while (m) {
      const int p = 31 - __clz(m);
      m &= ~(1u << p);
      const CandLen_t idx_p = agg_mapped_index(stk, fixed, begin_len, this_u,
                                              lane_v, p, j, cur);
#ifdef DFS_AGG_INDEX
      if constexpr (UseIndex) {
        const unsigned entry = cg.agg_index(p, u, idx_p);
        const CandLen_t idx_u = entry >> 1;
        if ((entry & 1u) && idx_u < bound) {
#ifdef BITMAP_SET_INTERSECTION
          sub += cg.d_check_existence((char)a, (char)u, idx_a, idx_u);
#else
          sub += binary_search<CandLen_t>(list, len_a, idx_u);
#endif
        }
        continue;
      }
#endif
      const int dv = cg.d_get_mapped_v((char)p, idx_p);
      if (dv < bound) {
        // The list holds candidate indices, ordered like the (sorted)
        // candidate set of u, so it is sorted by data vertex.
        int lo = 0, hi = search_hi;
        while (lo <= hi) {
          const int mid = lo + (hi - lo) / 2;
          const int w = cg.d_get_mapped_v((char)u, list[mid]);
          if (w == dv) {
            sub++;
            break;
          }
          if (w < dv)
            lo = mid + 1;
          else
            hi = mid - 1;
        }
      }
    }
    len_a -= sub;
  }
  return (int)len_a;
}

// Number of ways to map the aggregated tail (see AggPlan) below the partial
// that ends with candidate lane_v at position this_u = start - 1.  The
// pendants have pairwise different labels, hence the product.
//
// The plan reaches the kernels as scalar arguments, one set per tail position
// (AGG_KERNEL_PARAMS), not as the struct, and the kernels are compiled once
// per tail length (template parameter AGG_K): the kernel of a one-pendant tail
// then contains no code for a second pendant.  Both were measured: the struct
// as a kernel parameter and a run-time test of the tail length each made the
// one-pendant tail slower than the single aggregated position it replaces.
//
// AGG_REST lists the tail positions behind the first one and AGG_LENGTHS the
// tail lengths above 1; both follow AGG_MAX.
#if AGG_MAX != 8
#error "AGG_REST and AGG_LENGTHS list the tail positions of AGG_MAX == 8"
#endif
#define AGG_REST(X) X(1) X(2) X(3) X(4) X(5) X(6) X(7)
#define AGG_LENGTHS(X) X(2) X(3) X(4) X(5) X(6) X(7) X(8)
#define AGG_PARAM(t) , int agg_a##t, unsigned agg_s##t, unsigned agg_r##t
#define AGG_PASS(t) , agg_a##t, agg_s##t, agg_r##t
#define AGG_KERNEL_PARAMS                                                      \
  int agg_k, int agg_start AGG_PARAM(0) AGG_REST(AGG_PARAM)
#define AGG_KERNEL_ARGS(agg)                                                   \
  (agg).k, (agg).start, (agg).a[0], (agg).s_mask[0], (agg).rel_mask[0],        \
      (agg).a[1], (agg).s_mask[1], (agg).rel_mask[1], (agg).a[2],              \
      (agg).s_mask[2], (agg).rel_mask[2], (agg).a[3], (agg).s_mask[3],         \
      (agg).rel_mask[3], (agg).a[4], (agg).s_mask[4], (agg).rel_mask[4],       \
      (agg).a[5], (agg).s_mask[5], (agg).rel_mask[5], (agg).a[6],              \
      (agg).s_mask[6], (agg).rel_mask[6], (agg).a[7], (agg).s_mask[7],         \
      (agg).rel_mask[7]
#define AGG_TAIL_COUNT(stk, fixed, begin_len, this_u, lane_v, col)             \
  agg_tail_count<AGG_K, UseIndex>(cg, agg_k, agg_start AGG_PASS(0) AGG_REST(AGG_PASS), \
                        stk, fixed, begin_len, this_u, lane_v, col)

// AGG_K is the tail length the kernel was compiled for: 1 serves agg_k 0 and
// 1, a longer one serves agg_k == AGG_K.
template <int AGG_K, bool UseIndex>
static __device__ __forceinline__ unsigned long long
agg_tail_count(const candidate_graph_GPU &cg, AGG_KERNEL_PARAMS,
               const stk_elem *stk, const stk_elem_fixed *fixed, int begin_len,
               int this_u, int lane_v, int lane_parent_idx) {
  unsigned long long ways = (unsigned long long)agg_pendant_count<UseIndex>(
      cg, agg_start, agg_a0, agg_s0, agg_r0, stk, fixed, begin_len, this_u,
      lane_v, lane_parent_idx);
#define AGG_FACTOR(t)                                                          \
  if (AGG_K > t) {                                                             \
    ways *= (unsigned long long)agg_pendant_count<UseIndex>(                   \
        cg, agg_start + t, agg_a##t, agg_s##t, agg_r##t, stk, fixed,           \
        begin_len, this_u, lane_v, lane_parent_idx);                           \
  }
  AGG_REST(AGG_FACTOR)
#undef AGG_FACTOR
  return ways;
}

static __device__ void init_dfs_stacks(
    const Graph_GPU Q, const candidate_graph_GPU cg,

    int *this_stk_len, stk_elem_fixed *this_stk_elem_fixed,
    stk_elem *this_stk_elem, stk_elem_cand *first_cand,

    const int *begin_partials,
    const unsigned long long *begin_weights, // per-partial multiplicity
    SuffixPrefix prefix,
    unsigned long long *root_values, // this warp's group indices or weights
    int this_offset, int partial_matching_cnt, int lane_id,
    const int begin_len) {

  const int partial_matching_id = this_offset + lane_id;
  stk_elem *e_ptr = this_stk_elem + begin_len;

  if (lane_id < UNROLL_MIN && partial_matching_id < partial_matching_cnt) {
    const int row = prefix.source_row(partial_matching_id);
    if (prefix.history.layer)
      root_values[lane_id] = prefix.history.group(row);
    else if (begin_weights)
      root_values[lane_id] = begin_weights[row];
    const int *this_partial_matching =
        begin_partials + (size_t)row * begin_len;

    for (int depth = 0; depth < begin_len; depth++) {
      this_stk_elem_fixed[depth].mapped_idx[lane_id] =
          this_partial_matching[depth];
      this_stk_elem_fixed[depth].mapped_v[lane_id] =
          cg.d_get_mapped_v(depth, this_partial_matching[depth]);
    }

    // Calculate the minimum length of the candidate set for the current partial
    // matching
    int next_u = begin_len;
    unsigned bn_mask = Q.d_bknbrs_[next_u];
    int first_uu = __ffs(bn_mask) - 1;
    bn_mask &= ~(1 << first_uu);
    int first_vv = this_partial_matching[first_uu];

    CandLen_t min_len = 0;
    int min_set =
        cg.d_get_candidates_offset(first_uu, next_u, first_vv, min_len);
    char min_set_u = first_uu;

    while (bn_mask) {
      int uu = __ffs(bn_mask) - 1;
      bn_mask &= ~(1u << uu);
      int vv = this_partial_matching[uu];
      CandLen_t this_len = 0;
      int this_set = cg.d_get_candidates_offset(uu, next_u, vv, this_len);
      if (this_len < min_len) {
        min_len = this_len;
        min_set = this_set;
        min_set_u = uu;
      }
    }

    first_cand->cand_set[lane_id] = min_set;
    first_cand->cand_len[lane_id] = min_len;
#ifdef BITMAP_SET_INTERSECTION
    e_ptr->cand_set_u[lane_id] = min_set_u;
#endif
  } else if (lane_id < UNROLL_MIN && (prefix.history.layer || begin_weights)) {
    root_values[lane_id] = 0;
  }

  if (lane_id == 0) {
    if (this_offset + UNROLL_MIN > partial_matching_cnt) {
      e_ptr->cand.cand_len[partial_matching_cnt - this_offset] = -1;
    } else {
      e_ptr->cand.cand_len[UNROLL_MIN] = -1;
    }

    e_ptr->start_idx_within_set = 0;
    e_ptr->start_set_idx = 0;
    *this_stk_len = begin_len + 1;
  }
  __syncwarp();
}

template <int AGG_K, bool UseIndex>
__global__ void static dfs_kernel(
    const Graph_GPU Q, const candidate_graph_GPU cg,
    ull *sum,                  // Sum of the number of valid partial matchings
    const int *begin_partials, // flat prefix partials, count x begin_len
    int partial_matching_cnt,  // Total number of the beginning partial results
    int *begin_offset,   // Atomic variable denoting the next unsolved partial
                         // matching
    const int begin_len, // Length of the beginning partial results
    const unsigned label_mask, const unsigned backward_mask,
    idle_queue *d_Q, // An array of idle queues allocated on the global memory
    unsigned long long *prof, // optional per-warp profiling slots
    AGG_KERNEL_PARAMS,        // aggregated tail (agg_k == 0: none)
    const unsigned long long *begin_weights, SuffixPrefix prefix
) {

  int tid = threadIdx.x + blockIdx.x * blockDim.x;  // Global thread id
  int warp_id = tid / warpSize;                     // Global warp id
  int warp_id_within_blk = warp_id % warpsPerBlock; // Warp id within the block
  int lane_id = tid % warpSize;                     // Lane id within the warp
  idle_queue *this_queue = d_Q + blockIdx.x;        // Idle queue of this block

  __shared__ int s_len[warpsPerBlock];
  // Root weights or group IDs of the UNROLL_MIN partials per warp. Kept out
  // of the stack struct so the unweighted path pays nothing, and copied on a
  // work steal together with the stack it belongs to.
  __shared__ unsigned long long root_values[warpsPerBlock * UNROLL_MIN];
  extern __shared__ char shared_mem[];

  stk_elem_fixed *s_stk_elem_fixed = (stk_elem_fixed *)shared_mem;
  stk_elem *s_stk_elem =
      (stk_elem *)(s_stk_elem_fixed + warpsPerBlock * begin_len);

#ifdef BALANCE_CNT
  bool assigned = false;
  if (lane_id == 0) {
    compute_cnt[warp_id] = 0;
    warp_time[warp_id] = 0;
    start_time[warp_id] = clock64();
  }
#endif

#ifdef LOCAL_WORK_STEALING
  __shared__ int unfinished; // Number of warps that have unfinished tasks
  __shared__ char states[warpsPerBlock]; // State of a warp (0 busy, 1 idle)

  unfinished = warpsPerBlock;
  states[warp_id_within_blk] = 0;
#endif

  // Each warp has one stack
  int *this_stk_len = s_len + warp_id_within_blk;
  stk_elem_fixed *this_stk_elem_fixed =
      s_stk_elem_fixed + warp_id_within_blk * begin_len;
  stk_elem *this_stk_elem =
      s_stk_elem + warp_id_within_blk * (Q.vcount() - begin_len) - begin_len;
  stk_elem_cand *first_cand = &this_stk_elem[begin_len].cand;

  __syncthreads();

  int this_offset = -1;

  while (true) {
    if (lane_id == 0) {
      this_offset = atomicAdd(begin_offset, UNROLL_MIN);
    }
    this_offset = __shfl_sync(FULL_MASK, this_offset, 0);

    if (this_offset >= partial_matching_cnt) {
      break;
    }

    // Initialize the stack with "UNROLL_MIN" beginning partial matchings
    init_dfs_stacks(Q, cg, this_stk_len, this_stk_elem_fixed, this_stk_elem,
                    first_cand, begin_partials, begin_weights, prefix,
                    root_values + warp_id_within_blk * UNROLL_MIN, this_offset,
                    partial_matching_cnt, lane_id, begin_len);

    while (*this_stk_len > begin_len) {

    restart:

#ifdef BALANCE_CNT
      assigned = true;
#endif

      int this_u = *this_stk_len - 1;
      stk_elem *e_ptr = &this_stk_elem[this_u];
      stk_elem_cand *cand_ptr = &e_ptr->cand;
#ifdef DFS_PROFILE
      unsigned long long prof_t0 = clock64();
#endif

#ifdef LOCAL_WORK_STEALING
      // if there are idle warps within the thread block
      if (warpsPerBlock > unfinished) {
        for (int depth = begin_len;
             depth <= begin_len + 3 && depth <= *this_stk_len - 1; depth++) {
          int unroll_size = 0;
          for (; unroll_size < UNROLL_MAX; unroll_size++) {
            if (this_stk_elem[depth].cand.cand_len[unroll_size] == -1) {
              break;
            }
          }

          // if this level is okay to split
          if (this_stk_elem[depth].start_set_idx != -1 &&
              unroll_size >= this_stk_elem[depth].start_set_idx + 2) {
            if (lane_id == 0) {
              int half_size =
                  (unroll_size - this_stk_elem[depth].start_set_idx) / 2;
              int requested_id = 0;
              bool flag = this_queue->dequeue(&requested_id);
              // the idle queue assures that only this warp can obtain
              // `requested_id`

              if (flag) {
                stk_elem_fixed *that_stk_elem_fixed =
                    s_stk_elem_fixed + requested_id * begin_len;
                for (int i = 0; i < begin_len; i++) {
                  that_stk_elem_fixed[i] = this_stk_elem_fixed[i];
                }
                if (begin_weights || prefix.history.layer) {
                  for (int i = 0; i < UNROLL_MIN; i++) {
                    root_values[requested_id * UNROLL_MIN + i] =
                        root_values[warp_id_within_blk * UNROLL_MIN + i];
                  }
                }

                stk_elem *that_stk_elem =
                    s_stk_elem + requested_id * (Q.vcount() - begin_len) -
                    begin_len;

                for (int i = begin_len; i <= depth; i++) {
                  that_stk_elem[i] = this_stk_elem[i];
                  that_stk_elem[i].start_set_idx = -1;
                }

                that_stk_elem[depth].start_set_idx = unroll_size - half_size;
                that_stk_elem[depth].start_idx_within_set = 0;
                this_stk_elem[depth].cand.cand_len[unroll_size - half_size] =
                    -1;

                s_len[requested_id] = depth + 1;

                __threadfence();
                states[requested_id] = 0;

                __threadfence();
                atomicAdd(&unfinished, 1);
#ifdef BALANCE_CNT
                atomicAdd(&steal_cnt, 1);
#endif
              }
            }
            __syncwarp();
            // break no matter successfully dequeue or not
            break;
          }
        }
      }
#endif

      // Process the candidate set of the current stack element
      int lane_parent_idx = -1;
      int lane_idx_within_set = -1;
      int lane_v = -1;
      int real_lane_v = -this_u - 1;

      int prefix_sum = -e_ptr->start_idx_within_set;
      for (int i = e_ptr->start_set_idx; e_ptr->cand.cand_len[i] != -1; i++) {
        prefix_sum += cand_ptr->cand_len[i];
        if (prefix_sum > lane_id) {
          lane_parent_idx = i;
          lane_idx_within_set = lane_id - prefix_sum + cand_ptr->cand_len[i];
          lane_v = (cand_ptr->cand_set[lane_parent_idx] +
                    cg.d_cg_array)[lane_idx_within_set];
          if (backward_mask & (1 << this_u)) {
            real_lane_v = cg.d_get_mapped_v(this_u, lane_v);
          }
          break;
        }
      }

      bool flag = true;
      if (lane_v == -1) {
        flag = false;
      }

#ifdef IDLE_CNT
      unsigned idle_mask = __ballot_sync(FULL_MASK, lane_v == -1);
      if (lane_id == 0) {
        atomicAdd(&idle_cnt, __popc(idle_mask));
        atomicAdd(&sample_cnt, 1);
      }
#endif

#ifdef BALANCE_CNT
      if (lane_id == 0) {
        compute_cnt[warp_id]++;
      }
#endif

      if (lane_id == warpSize - 1) {
        if (lane_v == -1) {
          e_ptr->start_set_idx = -1;
        } else if (lane_idx_within_set ==
                   cand_ptr->cand_len[lane_parent_idx] - 1) {
          e_ptr->start_set_idx = lane_parent_idx + 1;
          e_ptr->start_idx_within_set = 0;
          if (e_ptr->cand.cand_len[e_ptr->start_set_idx] == -1) {
            e_ptr->start_set_idx = -1;
          }
        } else {
          e_ptr->start_set_idx = lane_parent_idx;
          e_ptr->start_idx_within_set = lane_idx_within_set + 1;
        }
      }

      if (flag) {
        int cur_parent = lane_parent_idx;
        int j = *this_stk_len - 2;
        unsigned bn_mask = Q.d_bknbrs_[this_u];
        // For each backward neighbor uu of this_u (enumerate uu in descending
        // order)
        while (bn_mask) {
          int uu = 31 - __clz(bn_mask);
          bn_mask &= ~(1u << uu);
          int vv = -1;
          int real_vv = -1;

#ifdef BITMAP_SET_INTERSECTION
          if (e_ptr->cand_set_u[lane_parent_idx] == uu) {
            continue;
          }
#endif

          if (real_lane_v >= 0) {
            while (j > uu) {
              if (j < begin_len) {
                real_vv = this_stk_elem_fixed[j].mapped_v[cur_parent];
              } else {
                real_vv = this_stk_elem[j].mapped_v[cur_parent];
                cur_parent = this_stk_elem[j].parent_idx[cur_parent];
              }
              j--;

              if (INJ_FAIL(real_vv, real_lane_v)) {
                // lane_v has been mapped before
                flag = false;
                break;
              }
            }

            if (flag == false) {
              break;
            }
          } else {
            while (j > uu) {
              if (j >= begin_len) {
                cur_parent = this_stk_elem[j].parent_idx[cur_parent];
              }
              j--;
            }
          }

          // Now j == uu
          if (real_lane_v >= 0) {
            if (j < begin_len) {
              real_vv = this_stk_elem_fixed[j].mapped_v[cur_parent];
              vv = this_stk_elem_fixed[j].mapped_idx[cur_parent];
            } else {
              real_vv = this_stk_elem[j].mapped_v[cur_parent];
              vv = this_stk_elem[j].mapped_idx[cur_parent];
              cur_parent = this_stk_elem[j].parent_idx[cur_parent];
            }
            j--;

            if (INJ_FAIL(real_vv, real_lane_v)) {
              flag = false;
              break;
            }
          } else {
            if (j < begin_len) {
              vv = this_stk_elem_fixed[j].mapped_idx[cur_parent];
            } else {
              vv = this_stk_elem[j].mapped_idx[cur_parent];
              cur_parent = this_stk_elem[j].parent_idx[cur_parent];
            }
            j--;
          }

#ifdef BITMAP_SET_INTERSECTION
          if (false == cg.d_check_existence(uu, this_u, vv, lane_v)) {
            flag = false;
            break;
          }
#else
          CandLen_t this_len = 0;
          int this_set = cg.d_get_candidates_offset(uu, this_u, vv, this_len);

          if (this_set == cand_ptr->cand_set[lane_parent_idx]) {
            continue;
          }

          if (false == binary_search<CandLen_t>(cg.d_cg_array + this_set,
                                                this_len, lane_v)) {
            flag = false;
            break;
          }
#endif
        }

#ifndef DFS_NOINJ
        if (flag && real_lane_v >= 0) {
          while (j >= 0) {
            int real_vv = -1;
            if (j < begin_len) {
              real_vv = this_stk_elem_fixed[j].mapped_v[cur_parent];
            } else {
              real_vv = this_stk_elem[j].mapped_v[cur_parent];
              cur_parent = this_stk_elem[j].parent_idx[cur_parent];
            }
            if (INJ_FAIL(real_vv, real_lane_v)) {
              flag = false;
              break;
            }
            j--;
          }
        }
#endif
      }

      unsigned int flag_mask = __ballot_sync(FULL_MASK, flag);
#ifdef DFS_PROFILE
      {
        unsigned int task_mask = __ballot_sync(FULL_MASK, lane_v != -1);
        if (lane_id == 0) {
          unsigned long long *slot = prof +
                                     (size_t)warp_id * QVMAX * PROF_STRIDE +
                                     this_u * PROF_STRIDE;
          slot[0] += 1;
          slot[1] += __popc(task_mask);
          slot[2] += __popc(flag_mask);
        }
      }
#endif

      if (flag_mask == 0) {
        if (lane_id == 0) {
          do {
            if (this_stk_elem[*this_stk_len - 1].start_set_idx != -1) {
              break;
            } else {
              (*this_stk_len)--;
            }
          } while (*this_stk_len > begin_len);
        }
        __syncwarp();
      } else { // flag_mask != 0
        if (*this_stk_len == Q.vcount()) {
          // With weighted roots, a valid lane contributes the
          // multiplicity of the root partial it descends from instead
          // of 1, so the popc shortcut no longer applies.
          unsigned long long leaf_terms;
          if (begin_weights || prefix.history.layer) {
            unsigned long long c = 0;
            if (flag) {
              c = root_weight(this_stk_elem, root_values, warp_id_within_blk,
                              this_u, begin_len, lane_parent_idx,
                              prefix.history.layer);
            }
            for (int off = 16; off > 0; off >>= 1) {
              c += __shfl_down_sync(FULL_MASK, c, off);
            }
            leaf_terms = c;
          } else {
            leaf_terms = (ull)__popc(flag_mask);
          }
          if (lane_id == 0) {
            sum[warp_id] += leaf_terms;
            do {
              if (this_stk_elem[*this_stk_len - 1].start_set_idx != -1) {
                break;
              } else {
                (*this_stk_len)--;
              }
            } while (*this_stk_len > begin_len);
          }
          __syncwarp();
        } else { // *this_stk_len != Q.vcount()
          if (agg_k > 0 && *this_stk_len == agg_start) {
            // Every remaining position belongs to the aggregated tail:
            // count its mappings in closed form instead of pushing
            // another level.
            unsigned long long contrib = 0;
            if (flag) {
              contrib = AGG_TAIL_COUNT(this_stk_elem, this_stk_elem_fixed,
                                       begin_len, this_u, lane_v,
                                       lane_parent_idx);
            }
            if ((begin_weights || prefix.history.layer) && contrib) {
              // Same multiplicity as the leaf path: every extension
              // below a root partial belongs to the group it stands for.
              contrib *=
                  root_weight(this_stk_elem, root_values, warp_id_within_blk,
                              this_u, begin_len, lane_parent_idx,
                              prefix.history.layer);
            }
            for (int off = 16; off > 0; off >>= 1) {
              contrib += __shfl_down_sync(FULL_MASK, contrib, off);
            }
            if (lane_id == 0) {
              sum[warp_id] += contrib;
              do {
                if (this_stk_elem[*this_stk_len - 1].start_set_idx != -1) {
                  break;
                } else {
                  (*this_stk_len)--;
                }
              } while (*this_stk_len > begin_len);
            }
            __syncwarp();
          } else {
            if (lane_id == 0) {
              this_stk_elem[*this_stk_len].start_set_idx = 0;
              this_stk_elem[*this_stk_len].start_idx_within_set = 0;
              (*this_stk_len)++;
            }
            __syncwarp();

            // "e_ptr" is the pointer of previous stack top
            // "new_e_ptr" is the pointer of the level we are about to search
            int next_u = *this_stk_len - 1;
            stk_elem *new_e_ptr = &this_stk_elem[next_u];
            stk_elem_cand *new_cand_ptr = &new_e_ptr->cand;

            if (lane_id == 0) {
              new_e_ptr->cand.cand_len[__popc(flag_mask)] = -1;
            }
            __syncwarp();

            // Select candidates at the current level
            // Organize their minimum candidate sets
            // Proceed to the next level

            int chosen_index = -1;
            if (flag_mask & (1 << lane_id)) {
              unsigned mask_low = flag_mask & ((1 << (lane_id + 1)) - 1);
              chosen_index = __popc(mask_low) - 1;
            }

            if (chosen_index >= 0) {
              e_ptr->parent_idx[chosen_index] = lane_parent_idx;
              e_ptr->mapped_idx[chosen_index] = lane_v;
              // The column descends from parent column lane_parent_idx
              // (or from root partial lane_parent_idx at the first
              // level), so it inherits that partial's multiplicity.
              e_ptr->root[chosen_index] =
                  (unsigned char)((this_u == begin_len)
                                      ? lane_parent_idx
                                      : (int)this_stk_elem[this_u - 1]
                                            .root[lane_parent_idx]);
              if (real_lane_v < 0 && (label_mask & (1 << this_u))) {
                real_lane_v = cg.d_get_mapped_v(this_u, lane_v);
              }
              e_ptr->mapped_v[chosen_index] = real_lane_v;

              int j = *this_stk_len - 2;
              int cur_parent = chosen_index;
              int min_set = 0;
#ifdef SHORT_CANDIDATE_SET
              CandLen_t min_len = SHRT_MAX;
#else
              CandLen_t min_len = INT_MAX;
#endif
              char min_set_u = 0;
              unsigned bn_mask = Q.d_bknbrs_[next_u];

              while (bn_mask) {
                int uu = 31 - __clz(bn_mask);
                bn_mask &= ~(1u << uu);
                int vv = -1;

                while (j > uu) {
                  if (j >= begin_len) {
                    cur_parent = this_stk_elem[j].parent_idx[cur_parent];
                    j--;
                  } else {
                    j = uu;
                    break;
                  }
                }

                // Now j == uu
                if (j < begin_len) {
                  vv = this_stk_elem_fixed[j].mapped_idx[cur_parent];
                } else {
                  vv = this_stk_elem[j].mapped_idx[cur_parent];
                }

                CandLen_t this_len = 0;
                int this_set =
                    cg.d_get_candidates_offset(uu, next_u, vv, this_len);

                if (min_len > this_len) {
                  min_len = this_len;
                  min_set = this_set;
                  min_set_u = uu;
                }
              }

              new_cand_ptr->cand_set[chosen_index] = min_set;
              new_cand_ptr->cand_len[chosen_index] = min_len;
#ifdef BITMAP_SET_INTERSECTION
              new_e_ptr->cand_set_u[chosen_index] = min_set_u;
#endif
            }
            __syncwarp();
          }
        }
      }
#ifdef DFS_PROFILE
      if (lane_id == 0) {
        unsigned long long *slot =
            prof + (size_t)warp_id * QVMAX * PROF_STRIDE + this_u * PROF_STRIDE;
        slot[3] += clock64() - prof_t0;
      }
#endif
    }
  }

#ifdef BALANCE_CNT
  if (lane_id == 0) {
    warp_time[warp_id] = clock64();
    ull duration = (warp_time[warp_id] - start_time[warp_id]) / 1e6;
    atomicCAS(&first_finish, 0, duration);
  }
  __syncwarp();
#endif

#ifdef LOCAL_WORK_STEALING
  bool leave = false;
  if (lane_id == 0) {
    if (this_queue->length() >= unfinished + 2) {
      leave = true;
    } else {
      states[warp_id_within_blk] = 1;
      __threadfence();
      this_queue->enqueue(warp_id_within_blk);
    }
    atomicSub(&unfinished, 1);
  }
  leave = __shfl_sync(FULL_MASK, leave, 0);

  int sleep_time = 10;

  if (leave) {
    goto end;
  }

  while (unfinished > 0) {
    bool restart_flag = false;
    if (lane_id == 0) {
      if (states[warp_id_within_blk] == 0) {
        restart_flag = true;
      }
    }
    restart_flag = __shfl_sync(FULL_MASK, restart_flag, 0);
    if (restart_flag) {
      goto restart;
    }

    sleep_time *= 2;
    if (sleep_time > 1000) {
      sleep_time = 1000;
    }
    __nanosleep(sleep_time);
  }
#endif

end:

#ifdef BALANCE_CNT
  if (lane_id == 0) {
    if (assigned) {
      warp_time[warp_id] = static_cast<ull>(
          static_cast<double>(warp_time[warp_id] - start_time[warp_id]) / 1e6);
    } else {
      warp_time[warp_id] = 0;
    }
  }
#endif
}

namespace {

// Set up the per-block work-stealing queues for one suffix launch.  Only the
// blocks that are actually launched get a queue, and all queue storage comes
// from two bulk allocations, so setup is a handful of CUDA calls instead of
// 5*1024 cudaMallocs plus 5*1024 cudaFrees on return (which cost ~35 ms per
// launch and dominated short queries).  Returns the number of launched blocks.
int init_idle_queues(int nblocks, idle_queue **d_Q_out, int **d_qdata,
                     int **d_qmeta) {
  const int cap = 2048;
  if (nblocks > maxBlocks)
    nblocks = maxBlocks;
  if (nblocks < 1)
    nblocks = 1;
  idle_queue *h_Q = (idle_queue *)calloc((size_t)nblocks, sizeof(idle_queue));
  cudaCheck(cudaMallocAsync(d_Q_out, sizeof(idle_queue) * (size_t)nblocks,
                            gpu_mem::stream));
  cudaCheck(cudaMallocAsync(d_qdata, sizeof(int) * (size_t)cap * nblocks,
                            gpu_mem::stream));
  cudaCheck(cudaMemset(*d_qdata, -1, sizeof(int) * (size_t)cap * nblocks));
  cudaCheck(cudaMallocAsync(d_qmeta, sizeof(int) * 4 * (size_t)nblocks,
                            gpu_mem::stream));
  int meta[4 * maxBlocks];
  for (int i = 0; i < nblocks; i++) {
    meta[4 * i + 0] = 0;   // head
    meta[4 * i + 1] = 0;   // rear
    meta[4 * i + 2] = 0;   // size
    meta[4 * i + 3] = cap; // limit_size
    h_Q[i].data = *d_qdata + (size_t)i * cap;
    h_Q[i].head = *d_qmeta + 4 * i + 0;
    h_Q[i].rear = *d_qmeta + 4 * i + 1;
    h_Q[i].size = *d_qmeta + 4 * i + 2;
    h_Q[i].limit_size = *d_qmeta + 4 * i + 3;
  }
  cudaCheck(cudaMemcpy(*d_qmeta, meta, sizeof(int) * 4 * (size_t)nblocks,
                       cudaMemcpyHostToDevice));
  cudaCheck(cudaMemcpy(*d_Q_out, h_Q, sizeof(idle_queue) * (size_t)nblocks,
                       cudaMemcpyHostToDevice));
  free(h_Q); // calloc/free: no idle_queue destructor, no per-queue cudaFree
  return nblocks;
}

__global__ void make_prefix_keys(const int *in, int count, int len, int stride,
                                 unsigned long long *keys, int *idx) {
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= count)
    return;
  const int source = p * stride;
  const int *row = in + (size_t)source * len;
  unsigned long long k = 0;
  for (int i = 0; i < len && i < 3; i++) {
    k = (k << 21) ^ (unsigned long long)(row[i] & 0x1fffff);
  }
  keys[p] = k;
  idx[p] = source;
}

// Keep the permutation of source rows so every root uses the same row for
// its partial, multiplicity and group index, including in sampled runs.
int *sort_prefix_rows(const int *rows, int count, int len, int stride) {
  thrust::device_vector<unsigned long long> keys(count);
  int *order = nullptr;
  cudaCheck(cudaMallocAsync(&order, (size_t)count * sizeof(int),
                            gpu_mem::stream));
  constexpr int threads = 256;
  make_prefix_keys<<<ceil_div(count, threads), threads>>>(
      rows, count, len, stride, thrust::raw_pointer_cast(keys.data()), order);
  cudaCheck(cudaGetLastError());
  thrust::sort_by_key(keys.begin(), keys.end(),
                      thrust::device_pointer_cast(order));
  return order;
}

// The tail a launch from begin_len can aggregate.  The aggregate is evaluated
// on the candidates of position agg.start - 1, which the suffix only expands
// when begin_len < agg.start; after a later handoff the leading tail positions
// are ordinary levels and the rest of the tail is still aggregated.  Dropping
// them needs no new masks: tail positions share no label with one another.
AggPlan agg_for_launch(const AggPlan &agg, int begin_len) {
  const int drop = agg.first_tail_offset(begin_len);
  if (drop == 0)
    return agg;
  AggPlan out;
  if (drop == agg.k)
    return out;
  out.k = agg.k - drop;
  out.start = agg.start + drop;
  for (int t = 0; t < out.k; t++) {
    out.a[t] = agg.a[t + drop];
    out.s_mask[t] = agg.s_mask[t + drop];
    out.rel_mask[t] = agg.rel_mask[t + drop];
  }
  return out;
}

#ifdef DFS_PROFILE
static unsigned long long *prof_alloc() {
  unsigned long long *d = nullptr;
  size_t bytes =
      (size_t)warpNum * QVMAX * PROF_STRIDE * sizeof(unsigned long long);
  cudaMallocAsync(&d, bytes, gpu_mem::stream);
  cudaMemset(d, 0, bytes);
  return d;
}

// Reduce the per-warp counters and print the per-level table.  fill is the
// average fraction of the 32 lanes that held a candidate task in a level
// execution; fanout is the fraction of those tasks that survived validation;
// cyc_share is the fraction of warp cycles spent expanding that position.
static void prof_report(const char *tag, unsigned long long *d_prof,
                        int begin_len, int nv) {
  size_t n = (size_t)warpNum * QVMAX * PROF_STRIDE;
  unsigned long long *h =
      (unsigned long long *)malloc(n * sizeof(unsigned long long));
  cudaMemcpy(h, d_prof, n * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
  unsigned long long tot[QVMAX][PROF_STRIDE];
  memset(tot, 0, sizeof(tot));
  int active = 0;
  for (int w = 0; w < warpNum; w++) {
    const unsigned long long *base = h + (size_t)w * QVMAX * PROF_STRIDE;
    bool any = false;
    for (int d2 = 0; d2 < QVMAX; d2++) {
      if (base[d2 * PROF_STRIDE] != 0)
        any = true;
      for (int c = 0; c < PROF_STRIDE; c++)
        tot[d2][c] += base[d2 * PROF_STRIDE + c];
    }
    if (any)
      active++;
  }
  unsigned long long cyc_all = 0;
  for (int d2 = 0; d2 < QVMAX; d2++)
    cyc_all += tot[d2][3];
  printf("PROF_BEGIN %s begin_len=%d n=%d warps_active=%d cyc=%llu\n", tag,
         begin_len, nv, active, cyc_all);
  for (int d2 = begin_len; d2 < nv; d2++) {
    double fill =
        tot[d2][0] ? (double)tot[d2][1] / (32.0 * (double)tot[d2][0]) : 0.0;
    double fan = tot[d2][1] ? (double)tot[d2][2] / (double)tot[d2][1] : 0.0;
    double share = cyc_all ? 100.0 * (double)tot[d2][3] / (double)cyc_all : 0.0;
    printf("PROF_LEVEL %d tasks=%llu exec=%llu fill=%.3f succ=%llu fanout=%.3f "
           "cyc=%llu share=%.1f%%\n",
           d2, tot[d2][1], tot[d2][0], fill, tot[d2][2], fan, tot[d2][3],
           share);
  }
  printf("PROF_END\n");
  free(h);
}
#endif

} // namespace

static int dfs_shared_memory(int nv, int begin_len) {
  return warpsPerBlock * (nv - begin_len) * sizeof(stk_elem) +
         warpsPerBlock * begin_len * sizeof(stk_elem_fixed);
}

// Select the kernel specialization on the host, before entering the DFS.
template <class Run>
static void dispatch_agg_index(bool use_index, Run run) {
#ifdef DFS_AGG_INDEX
  if (use_index) {
    run(std::true_type{});
    return;
  }
#endif
  run(std::false_type{});
}

ull r2match_launch_suffix_dfs(const candidate_graph_GPU &cg, const Graph_GPU &Q,
                             const int *d_begin_partials, int count,
                             int begin_len, unsigned label_mask,
                             unsigned backward_mask, bool sort_prefix,
                             int sample_stride, const AggPlan &agg_plan,
                             const unsigned long long *d_weights, bool use_index,
                             EnumerationFrontier history) {
  if (count <= 0 || begin_len >= Q.vcount())
    return 0;
  const AggPlan agg = agg_for_launch(agg_plan, begin_len);
  // The caller already applied the stride to count.
  int *d_sorted = nullptr;
  if (sort_prefix && count > 1)
    d_sorted = sort_prefix_rows(d_begin_partials, count, begin_len, sample_stride);
  const SuffixPrefix prefix{history, d_sorted, sample_stride};
  const int dynamic_shared_size = dfs_shared_memory(Q.vcount(), begin_len);
  const int blocks_per_sm =
      r2match_dfs_blocks_per_sm(Q.vcount(), begin_len, agg.k, false, use_index);
  int *d_qdata = nullptr;
  int *d_qmeta = nullptr;
  idle_queue *d_Q = nullptr;
  int thread_block_num = init_idle_queues(
      blocks_per_sm * gpu_mem::sm_count, &d_Q, &d_qdata, &d_qmeta);

  ull *d_sum = nullptr;
  cudaMallocAsync(&d_sum, sizeof(ull) * warpNum, gpu_mem::stream);
  cudaMemset(d_sum, 0, sizeof(ull) * warpNum);
  int *d_begin_offset = nullptr;
  cudaMallocAsync(&d_begin_offset, sizeof(int), gpu_mem::stream);
  cudaMemset(d_begin_offset, 0, sizeof(int));

#ifdef DFS_PROFILE
  unsigned long long *d_prof = prof_alloc();
#else
  unsigned long long *d_prof = nullptr;
#endif
  printf("DFS_LAUNCH begin_len=%d count=%d blocks=%d shared=%d\n", begin_len,
         count, thread_block_num, dynamic_shared_size);
  if (algo_bench::enabled)
    algo_bench::gpu_begin();
  dispatch_agg_index(use_index, [&](auto indexed) {
    constexpr bool UseIndex = decltype(indexed)::value;
    switch (agg.k) {
#define AGG_CASE(K)                                                            \
  case K:                                                                      \
    dfs_kernel<K, UseIndex><<<thread_block_num, threadsPerBlock, dynamic_shared_size>>>( \
        Q, cg, d_sum, d_begin_partials, count, d_begin_offset, begin_len,      \
        label_mask, backward_mask, d_Q, d_prof, AGG_KERNEL_ARGS(agg),          \
        d_weights, prefix);                                                    \
    break;
      AGG_LENGTHS(AGG_CASE)
#undef AGG_CASE
    default:
      dfs_kernel<1, UseIndex><<<thread_block_num, threadsPerBlock, dynamic_shared_size>>>(
          Q, cg, d_sum, d_begin_partials, count, d_begin_offset, begin_len,
          label_mask, backward_mask, d_Q, d_prof, AGG_KERNEL_ARGS(agg),
          d_weights, prefix);
    }
  });
  if (algo_bench::enabled)
    algo_bench::suffix_ms += algo_bench::gpu_end();
  cudaCheck(cudaGetLastError());
  cudaCheck(cudaDeviceSynchronize());
#ifdef DFS_PROFILE
  prof_report("nonsym", d_prof, begin_len, Q.vcount());
  cudaFreeAsync(d_prof, gpu_mem::stream);
#endif

  ull *h_sum = (ull *)malloc(sizeof(ull) * warpNum);
  cudaMemcpy(h_sum, d_sum, sizeof(ull) * warpNum, cudaMemcpyDeviceToHost);
  ull ret = 0;
  for (int i = 0; i < warpNum; i++)
    ret += h_sum[i];
  free(h_sum);
  cudaFreeAsync(d_sum, gpu_mem::stream);
  cudaFreeAsync(d_begin_offset, gpu_mem::stream);
  cudaFreeAsync(d_Q, gpu_mem::stream);
  cudaFreeAsync(d_qdata, gpu_mem::stream);
  cudaFreeAsync(d_qmeta, gpu_mem::stream);
  if (d_sorted)
    cudaFreeAsync(d_sorted, gpu_mem::stream);
  return ret;
}

template <int AGG_K, bool UseIndex>
__global__ void static dfs_kernel_sym(
    const Graph_GPU Q, const candidate_graph_GPU cg, ull *sum,
    const int *begin_partials, int partial_matching_cnt, int *begin_offset,
    const int begin_len, const unsigned label_mask,
    const unsigned backward_mask, int *d_partial_order, idle_queue *d_Q,
    unsigned long long *prof,
    AGG_KERNEL_PARAMS, // aggregated tail (agg_k == 0: none)
    const unsigned long long *begin_weights, SuffixPrefix prefix
) {

  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int warp_id = tid / warpSize;
  int warp_id_within_blk = warp_id % warpsPerBlock;
  int lane_id = tid % warpSize;
  idle_queue *this_queue = d_Q + blockIdx.x; // Idle queue of this block

  __shared__ int s_len[warpsPerBlock];
  __shared__ unsigned long long root_values[warpsPerBlock * UNROLL_MIN];
  __shared__ uint32_t s_partial_order[32];
  extern __shared__ char shared_mem[];

  stk_elem_fixed *s_stk_elem_fixed = (stk_elem_fixed *)shared_mem;
  stk_elem *s_stk_elem =
      (stk_elem *)(s_stk_elem_fixed + warpsPerBlock * begin_len);

  if (threadIdx.x < Q.vcount()) {
    s_partial_order[threadIdx.x] = d_partial_order[threadIdx.x];
  }

#ifdef BALANCE_CNT
  bool assigned = false;
  if (lane_id == 0) {
    compute_cnt[warp_id] = 0;
    warp_time[warp_id] = 0;
    start_time[warp_id] = clock64();
  }
#endif

#ifdef LOCAL_WORK_STEALING
  __shared__ int unfinished; // Number of warps that have unfinished tasks
  __shared__ char states[warpsPerBlock]; // State of a warp (0 busy, 1 idle)

  unfinished = warpsPerBlock;
  states[warp_id_within_blk] = 0;
#endif

  int *this_stk_len = s_len + warp_id_within_blk;
  stk_elem_fixed *this_stk_elem_fixed =
      s_stk_elem_fixed + warp_id_within_blk * begin_len;
  stk_elem *this_stk_elem =
      s_stk_elem + warp_id_within_blk * (Q.vcount() - begin_len) - begin_len;
  stk_elem_cand *first_cand = &this_stk_elem[begin_len].cand;

  __syncthreads();

  int this_offset = -1;

  while (true) {
    if (lane_id == 0) {
      this_offset = atomicAdd(begin_offset, UNROLL_MIN);
    }
    this_offset = __shfl_sync(FULL_MASK, this_offset, 0);

    if (this_offset >= partial_matching_cnt) {
      break;
    }

    init_dfs_stacks(Q, cg, this_stk_len, this_stk_elem_fixed, this_stk_elem,
                    first_cand, begin_partials, begin_weights, prefix,
                    root_values + warp_id_within_blk * UNROLL_MIN, this_offset,
                    partial_matching_cnt, lane_id, begin_len);

    while (*this_stk_len > begin_len) {

    restart:

#ifdef BALANCE_CNT
      assigned = true;
#endif

      int this_u = *this_stk_len - 1;
      stk_elem *e_ptr = &this_stk_elem[this_u];
      stk_elem_cand *cand_ptr = &e_ptr->cand;
#ifdef DFS_PROFILE
      unsigned long long prof_t0 = clock64();
#endif

#ifdef LOCAL_WORK_STEALING
      // if there are idle warps within the thread block
      if (warpsPerBlock > unfinished) {
        for (int depth = begin_len;
             depth <= begin_len + 3 && depth <= *this_stk_len - 1; depth++) {
          int unroll_size = 0;
          for (; unroll_size < UNROLL_MAX; unroll_size++) {
            if (this_stk_elem[depth].cand.cand_len[unroll_size] == -1) {
              break;
            }
          }

          // if this level is okay to split
          if (this_stk_elem[depth].start_set_idx != -1 &&
              unroll_size >= this_stk_elem[depth].start_set_idx + 2) {
            if (lane_id == 0) {
              int half_size =
                  (unroll_size - this_stk_elem[depth].start_set_idx) / 2;
              int requested_id = 0;
              bool flag = this_queue->dequeue(&requested_id);
              // the idle queue assures that only this warp can obtain
              // `requested_id`

              if (flag) {
                stk_elem_fixed *that_stk_elem_fixed =
                    s_stk_elem_fixed + requested_id * begin_len;
                for (int i = 0; i < begin_len; i++) {
                  that_stk_elem_fixed[i] = this_stk_elem_fixed[i];
                }
                if (begin_weights || prefix.history.layer) {
                  for (int i = 0; i < UNROLL_MIN; i++) {
                    root_values[requested_id * UNROLL_MIN + i] =
                        root_values[warp_id_within_blk * UNROLL_MIN + i];
                  }
                }

                stk_elem *that_stk_elem =
                    s_stk_elem + requested_id * (Q.vcount() - begin_len) -
                    begin_len;

                for (int i = begin_len; i <= depth; i++) {
                  that_stk_elem[i] = this_stk_elem[i];
                  that_stk_elem[i].start_set_idx = -1;
                }

                that_stk_elem[depth].start_set_idx = unroll_size - half_size;
                that_stk_elem[depth].start_idx_within_set = 0;
                this_stk_elem[depth].cand.cand_len[unroll_size - half_size] =
                    -1;

                s_len[requested_id] = depth + 1;

                __threadfence();
                states[requested_id] = 0;

                __threadfence();
                atomicAdd(&unfinished, 1);
#ifdef BALANCE_CNT
                atomicAdd(&steal_cnt, 1);
#endif
              }
            }
            __syncwarp();
            // break no matter successfully dequeue or not
            break;
          }
        }
      }
#endif

      int lane_parent_idx = -1;
      int lane_idx_within_set = -1;
      int lane_v = -1;
      int real_lane_v = -this_u - 1;

      int prefix_sum = -e_ptr->start_idx_within_set;
      for (int i = e_ptr->start_set_idx; e_ptr->cand.cand_len[i] != -1; i++) {
        prefix_sum += cand_ptr->cand_len[i];
        if (prefix_sum > lane_id) {
          lane_parent_idx = i;
          lane_idx_within_set = lane_id - prefix_sum + cand_ptr->cand_len[i];
          lane_v = (cand_ptr->cand_set[lane_parent_idx] +
                    cg.d_cg_array)[lane_idx_within_set];
          if (backward_mask & (1 << this_u)) {
            real_lane_v = cg.d_get_mapped_v(this_u, lane_v);
          }
          break;
        }
      }

      bool flag = true;
      if (lane_v == -1) {
        flag = false;
      }

#ifdef IDLE_CNT
      unsigned idle_mask = __ballot_sync(FULL_MASK, lane_v == -1);
      if (lane_id == 0) {
        atomicAdd(&idle_cnt, __popc(idle_mask));
        atomicAdd(&sample_cnt, 1);
      }
#endif

#ifdef BALANCE_CNT
      if (lane_id == 0) {
        compute_cnt[warp_id]++;
      }
#endif

      if (lane_id == warpSize - 1) {
        if (lane_v == -1) {
          e_ptr->start_set_idx = -1;
        } else if (lane_idx_within_set ==
                   cand_ptr->cand_len[lane_parent_idx] - 1) {
          e_ptr->start_set_idx = lane_parent_idx + 1;
          e_ptr->start_idx_within_set = 0;
          if (e_ptr->cand.cand_len[e_ptr->start_set_idx] == -1) {
            e_ptr->start_set_idx = -1;
          }
        } else {
          e_ptr->start_set_idx = lane_parent_idx;
          e_ptr->start_idx_within_set = lane_idx_within_set + 1;
        }
      }

      if (flag) {
        int cur_parent = lane_parent_idx;
        int j = *this_stk_len - 2;
        unsigned bn_mask = Q.d_bknbrs_[this_u];
        while (bn_mask) {
          int uu = 31 - __clz(bn_mask);
          bn_mask &= ~(1u << uu);
          int vv = -1;
          int real_vv = -1;

#ifdef BITMAP_SET_INTERSECTION
          if (e_ptr->cand_set_u[lane_parent_idx] == uu) {
            continue;
          }
#endif
          if (real_lane_v >= 0) {
            while (j > uu) {
              if (j < begin_len) {
                real_vv = this_stk_elem_fixed[j].mapped_v[cur_parent];
              } else {
                real_vv = this_stk_elem[j].mapped_v[cur_parent];
                cur_parent = this_stk_elem[j].parent_idx[cur_parent];
              }
              j--;

              if (INJ_FAIL(real_vv, real_lane_v)) {
                flag = false;
                break;
              } else if (s_partial_order[j + 1] & (1 << this_u)) {
                if (real_lane_v > real_vv) {
                  flag = false;
                  break;
                }
              }
            }

            if (flag == false) {
              break;
            }
          } else {
            while (j > uu) {
              if (j >= begin_len) {
                cur_parent = this_stk_elem[j].parent_idx[cur_parent];
              }
              j--;
            }
          }

          if (real_lane_v >= 0) {
            if (j < begin_len) {
              real_vv = this_stk_elem_fixed[j].mapped_v[cur_parent];
              vv = this_stk_elem_fixed[j].mapped_idx[cur_parent];
            } else {
              real_vv = this_stk_elem[j].mapped_v[cur_parent];
              vv = this_stk_elem[j].mapped_idx[cur_parent];
              cur_parent = this_stk_elem[j].parent_idx[cur_parent];
            }
            j--;

            if (INJ_FAIL(real_vv, real_lane_v)) {
              flag = false;
              break;
            } else if (s_partial_order[uu] & (1 << this_u)) {
              if (real_lane_v > real_vv) {
                flag = false;
                break;
              }
            }
          } else {
            if (j < begin_len) {
              vv = this_stk_elem_fixed[j].mapped_idx[cur_parent];
            } else {
              vv = this_stk_elem[j].mapped_idx[cur_parent];
              cur_parent = this_stk_elem[j].parent_idx[cur_parent];
            }
            j--;
          }

#ifdef BITMAP_SET_INTERSECTION
          if (false == cg.d_check_existence(uu, this_u, vv, lane_v)) {
            flag = false;
            break;
          }
#else
          CandLen_t this_len = 0;
          int this_set = cg.d_get_candidates_offset(uu, this_u, vv, this_len);

          if (this_set == cand_ptr->cand_set[lane_parent_idx]) {
            continue;
          }

          if (false == binary_search<CandLen_t>(cg.d_cg_array + this_set,
                                                this_len, lane_v)) {
            flag = false;
            break;
          }
#endif
        }

#ifndef DFS_NOINJ
        if (flag && real_lane_v >= 0) {
          while (j >= 0) {
            int real_vv = -1;
            if (j < begin_len) {
              real_vv = this_stk_elem_fixed[j].mapped_v[cur_parent];
            } else {
              real_vv = this_stk_elem[j].mapped_v[cur_parent];
              cur_parent = this_stk_elem[j].parent_idx[cur_parent];
            }
            if (INJ_FAIL(real_vv, real_lane_v)) {
              flag = false;
              break;
            } else if (s_partial_order[j] & (1 << this_u)) {
              if (real_lane_v > real_vv) {
                flag = false;
                break;
              }
            }
            j--;
          }
        }
#endif
      }

      unsigned int flag_mask = __ballot_sync(FULL_MASK, flag);
#ifdef DFS_PROFILE
      {
        unsigned int task_mask = __ballot_sync(FULL_MASK, lane_v != -1);
        if (lane_id == 0) {
          unsigned long long *slot = prof +
                                     (size_t)warp_id * QVMAX * PROF_STRIDE +
                                     this_u * PROF_STRIDE;
          slot[0] += 1;
          slot[1] += __popc(task_mask);
          slot[2] += __popc(flag_mask);
        }
      }
#endif

      if (flag_mask == 0) {
        if (lane_id == 0) {
          do {
            if (this_stk_elem[*this_stk_len - 1].start_set_idx != -1) {
              break;
            } else {
              (*this_stk_len)--;
            }
          } while (*this_stk_len > begin_len);
        }
        __syncwarp();
      } else {
        if (*this_stk_len == Q.vcount()) {
          // With weighted roots, a valid lane contributes the
          // multiplicity of the root partial it descends from instead
          // of 1, so the popc shortcut no longer applies.
          unsigned long long leaf_terms;
          if (begin_weights || prefix.history.layer) {
            unsigned long long c = 0;
            if (flag) {
              c = root_weight(this_stk_elem, root_values, warp_id_within_blk,
                              this_u, begin_len, lane_parent_idx,
                              prefix.history.layer);
            }
            for (int off = 16; off > 0; off >>= 1) {
              c += __shfl_down_sync(FULL_MASK, c, off);
            }
            leaf_terms = c;
          } else {
            leaf_terms = (ull)__popc(flag_mask);
          }
          if (lane_id == 0) {
            sum[warp_id] += leaf_terms;
            do {
              if (this_stk_elem[*this_stk_len - 1].start_set_idx != -1) {
                break;
              } else {
                (*this_stk_len)--;
              }
            } while (*this_stk_len > begin_len);
          }
          __syncwarp();
        } else if (agg_k > 0 && *this_stk_len == agg_start) {
          // The aggregated tail of a symmetric query: the same closed form,
          // with the prefix bounds of the restriction (rel_mask).  It counts
          // the restricted (canonical) extensions; the caller multiplies by
          // alpha.
          unsigned long long contrib = 0;
          if (flag) {
            contrib = AGG_TAIL_COUNT(this_stk_elem, this_stk_elem_fixed,
                                     begin_len, this_u, lane_v,
                                     lane_parent_idx);
          }
          if ((begin_weights || prefix.history.layer) && contrib) {
            // Same multiplicity as the leaf path: every extension
            // below a root partial belongs to the group it stands for.
            contrib *= root_weight(this_stk_elem, root_values, warp_id_within_blk,
                                   this_u, begin_len, lane_parent_idx,
                                   prefix.history.layer);
          }
          for (int off = 16; off > 0; off >>= 1) {
            contrib += __shfl_down_sync(FULL_MASK, contrib, off);
          }
          if (lane_id == 0) {
            sum[warp_id] += contrib;
            do {
              if (this_stk_elem[*this_stk_len - 1].start_set_idx != -1) {
                break;
              } else {
                (*this_stk_len)--;
              }
            } while (*this_stk_len > begin_len);
          }
          __syncwarp();
        } else {
          if (lane_id == 0) {
            this_stk_elem[*this_stk_len].start_set_idx = 0;
            this_stk_elem[*this_stk_len].start_idx_within_set = 0;
            (*this_stk_len)++;
          }
          __syncwarp();

          int next_u = *this_stk_len - 1;
          stk_elem *new_e_ptr = &this_stk_elem[next_u];
          stk_elem_cand *new_cand_ptr = &new_e_ptr->cand;

          if (lane_id == 0) {
            new_e_ptr->cand.cand_len[__popc(flag_mask)] = -1;
          }
          __syncwarp();

          int chosen_index = -1;
          if (flag_mask & (1 << lane_id)) {
            unsigned mask_low = flag_mask & ((1 << (lane_id + 1)) - 1);
            chosen_index = __popc(mask_low) - 1;
          }

          if (chosen_index >= 0) {
            e_ptr->parent_idx[chosen_index] = lane_parent_idx;
            e_ptr->mapped_idx[chosen_index] = lane_v;
            // The column descends from parent column lane_parent_idx
            // (or from root partial lane_parent_idx at the first
            // level), so it inherits that partial's multiplicity.
            e_ptr->root[chosen_index] =
                (unsigned char)((this_u == begin_len)
                                    ? lane_parent_idx
                                    : (int)this_stk_elem[this_u - 1]
                                          .root[lane_parent_idx]);
            if (real_lane_v < 0 && (label_mask & (1 << this_u))) {
              real_lane_v = cg.d_get_mapped_v(this_u, lane_v);
            }
            e_ptr->mapped_v[chosen_index] = real_lane_v;

            int j = *this_stk_len - 2;
            int cur_parent = chosen_index;
            int min_set = 0;
#ifdef SHORT_CANDIDATE_SET
            CandLen_t min_len = SHRT_MAX;
#else
            CandLen_t min_len = INT_MAX;
#endif
            char min_set_u = 0;
            unsigned bn_mask = Q.d_bknbrs_[next_u];

            while (bn_mask) {
              int uu = 31 - __clz(bn_mask);
              bn_mask &= ~(1u << uu);
              int vv = -1;

              while (j > uu) {
                if (j >= begin_len) {
                  cur_parent = this_stk_elem[j].parent_idx[cur_parent];
                  j--;
                } else {
                  j = uu;
                  break;
                }
              }

              if (j < begin_len) {
                vv = this_stk_elem_fixed[j].mapped_idx[cur_parent];
              } else {
                vv = this_stk_elem[j].mapped_idx[cur_parent];
              }

              CandLen_t this_len = 0;
              int this_set =
                  cg.d_get_candidates_offset(uu, next_u, vv, this_len);

              if (min_len > this_len) {
                min_len = this_len;
                min_set = this_set;
                min_set_u = uu;
              }
            }

            new_cand_ptr->cand_set[chosen_index] = min_set;
            new_cand_ptr->cand_len[chosen_index] = min_len;
#ifdef BITMAP_SET_INTERSECTION
            new_e_ptr->cand_set_u[chosen_index] = min_set_u;
#endif
          }
          __syncwarp();
        }
      }
#ifdef DFS_PROFILE
      if (lane_id == 0) {
        unsigned long long *slot =
            prof + (size_t)warp_id * QVMAX * PROF_STRIDE + this_u * PROF_STRIDE;
        slot[3] += clock64() - prof_t0;
      }
#endif
    }
  }

#ifdef BALANCE_CNT
  if (lane_id == 0) {
    warp_time[warp_id] = clock64();
    ull duration = (warp_time[warp_id] - start_time[warp_id]) / 1e6;
    atomicCAS(&first_finish, 0, duration);
  }
  __syncwarp();
#endif

#ifdef LOCAL_WORK_STEALING
  bool leave = false;
  if (lane_id == 0) {
    if (this_queue->length() >= unfinished + 2) {
      leave = true;
    } else {
      states[warp_id_within_blk] = 1;
      __threadfence();
      this_queue->enqueue(warp_id_within_blk);
    }
    atomicSub(&unfinished, 1);
  }
  leave = __shfl_sync(FULL_MASK, leave, 0);

  int sleep_time = 10;

  if (leave) {
    goto end;
  }

  while (unfinished > 0) {
    bool restart_flag = false;
    if (lane_id == 0) {
      if (states[warp_id_within_blk] == 0) {
        restart_flag = true;
      }
    }
    restart_flag = __shfl_sync(FULL_MASK, restart_flag, 0);
    if (restart_flag) {
      goto restart;
    }

    sleep_time *= 2;
    if (sleep_time > 1000) {
      sleep_time = 1000;
    }
    __nanosleep(sleep_time);
  }
#endif

end:

#ifdef BALANCE_CNT
  if (lane_id == 0) {
    if (assigned) {
      warp_time[warp_id] = static_cast<ull>(
          static_cast<double>(warp_time[warp_id] - start_time[warp_id]) / 1e6);
    } else {
      warp_time[warp_id] = 0;
    }
  }
#endif
}

ull r2match_launch_suffix_dfs_sym(
    const candidate_graph_GPU &cg, const Graph_GPU &Q,
    const int *d_begin_partials, int count, int begin_len, unsigned label_mask,
    unsigned backward_mask, const unsigned int *d_partial_order,
    bool sort_prefix, int sample_stride, const AggPlan &agg_plan,
    const unsigned long long *d_weights, bool use_index,
    EnumerationFrontier history) {
  if (count <= 0 || begin_len >= Q.vcount())
    return 0;
  const AggPlan agg = agg_for_launch(agg_plan, begin_len);
  // The caller already applied the stride to count.
  int *d_sorted = nullptr;
  if (sort_prefix && count > 1)
    d_sorted = sort_prefix_rows(d_begin_partials, count, begin_len, sample_stride);
  const SuffixPrefix prefix{history, d_sorted, sample_stride};
  const int dynamic_shared_size = dfs_shared_memory(Q.vcount(), begin_len);
  const int blocks_per_sm =
      r2match_dfs_blocks_per_sm(Q.vcount(), begin_len, agg.k, true, use_index);
  int *d_qdata = nullptr;
  int *d_qmeta = nullptr;
  idle_queue *d_Q = nullptr;
  int thread_block_num = init_idle_queues(
      blocks_per_sm * gpu_mem::sm_count, &d_Q, &d_qdata, &d_qmeta);

  ull *d_sum = nullptr;
  cudaMallocAsync(&d_sum, sizeof(ull) * warpNum, gpu_mem::stream);
  cudaMemset(d_sum, 0, sizeof(ull) * warpNum);
  int *d_begin_offset = nullptr;
  cudaMallocAsync(&d_begin_offset, sizeof(int), gpu_mem::stream);
  cudaMemset(d_begin_offset, 0, sizeof(int));
#ifdef DFS_PROFILE
  unsigned long long *d_prof = prof_alloc();
#else
  unsigned long long *d_prof = nullptr;
#endif
  printf("DFS_SYM_LAUNCH begin_len=%d count=%d blocks=%d shared=%d\n",
         begin_len, count, thread_block_num, dynamic_shared_size);
  if (algo_bench::enabled)
    algo_bench::gpu_begin();
  dispatch_agg_index(use_index, [&](auto indexed) {
    constexpr bool UseIndex = decltype(indexed)::value;
    switch (agg.k) {
#define AGG_CASE(K)                                                            \
  case K:                                                                      \
    dfs_kernel_sym<K, UseIndex><<<thread_block_num, threadsPerBlock,           \
                        dynamic_shared_size>>>(                                \
        Q, cg, d_sum, d_begin_partials, count, d_begin_offset, begin_len,      \
        label_mask, backward_mask, (int *)d_partial_order, d_Q, d_prof,        \
        AGG_KERNEL_ARGS(agg), d_weights, prefix);                              \
    break;
      AGG_LENGTHS(AGG_CASE)
#undef AGG_CASE
    default:
      dfs_kernel_sym<1, UseIndex><<<thread_block_num, threadsPerBlock,
                                  dynamic_shared_size>>>(
          Q, cg, d_sum, d_begin_partials, count, d_begin_offset, begin_len,
          label_mask, backward_mask, (int *)d_partial_order, d_Q, d_prof,
          AGG_KERNEL_ARGS(agg), d_weights, prefix);
    }
  });
  if (algo_bench::enabled)
    algo_bench::suffix_ms += algo_bench::gpu_end();
  cudaCheck(cudaGetLastError());
  cudaCheck(cudaDeviceSynchronize());
#ifdef DFS_PROFILE
  prof_report("sym", d_prof, begin_len, Q.vcount());
  cudaFreeAsync(d_prof, gpu_mem::stream);
#endif
  ull *h_sum = (ull *)malloc(sizeof(ull) * warpNum);
  cudaMemcpy(h_sum, d_sum, sizeof(ull) * warpNum, cudaMemcpyDeviceToHost);
  ull ret = 0;
  for (int i = 0; i < warpNum; i++)
    ret += h_sum[i];
  free(h_sum);
  cudaFreeAsync(d_sum, gpu_mem::stream);
  cudaFreeAsync(d_begin_offset, gpu_mem::stream);
  cudaFreeAsync(d_Q, gpu_mem::stream);
  cudaFreeAsync(d_qdata, gpu_mem::stream);
  cudaFreeAsync(d_qmeta, gpu_mem::stream);
  if (d_sorted)
    cudaFreeAsync(d_sorted, gpu_mem::stream);
  return ret;
}


// Use the same occupancy calculation for planning and for the actual launch.
int r2match_dfs_blocks_per_sm(int nv, int begin_len, int agg_k, bool symmetric,
                           bool use_index) {
  const int shared = dfs_shared_memory(nv, begin_len);
  int blocks = 0;
  dispatch_agg_index(use_index, [&](auto indexed) {
    constexpr bool UseIndex = decltype(indexed)::value;
    switch (agg_k) {
#define OCCUPANCY_CASE(K)                                                      \
  case K:                                                                      \
    if (symmetric)                                                             \
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(                           \
          &blocks, dfs_kernel_sym<K, UseIndex>, threadsPerBlock, shared);     \
    else                                                                       \
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(                           \
          &blocks, dfs_kernel<K, UseIndex>, threadsPerBlock, shared);         \
    break;
      AGG_LENGTHS(OCCUPANCY_CASE)
    default:
      OCCUPANCY_CASE(1)
#undef OCCUPANCY_CASE
    }
  });
  return blocks;
}
