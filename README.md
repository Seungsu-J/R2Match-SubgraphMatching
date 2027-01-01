# ER

The final version of the engine.  It is `engine/hybrid` with two changes:

1. **No adaptive V/E switch.**  Every BFS level maps exactly one query vertex.
   The edge-at-a-time kernel, the frontier-statistics kernel, the fanout table
   and the `--adaptive` / `--groups` family of options are gone.
2. **GPU candidate filter.**  Label/NLF filtering and the refinement run on the
   device against a query-independent index of the data graph, instead of on
   the host against per-vertex hash maps.

Everything else is unchanged: the per-level frontier dedup, the work-stealing
DFS suffix, the aggregated last position, the symmetry restriction.  Counts are
identical to `engine/hybrid`, and so are the candidate sets.

One later change (2026-11-12): by default the suffix aggregates more than the
last position where the query allows it (`--agg-levels auto`, see "The
aggregated tail"): first the last *two* positions, then, the same day, a tail
of up to eight whose length follows from the query and from where the search
hands off ("The length of the tail"), and finally the same closed form inside
the BFS, so that a query that never reaches the suffix is aggregated as well
("Aggregation in the BFS").  Counts are unchanged.  `--count-only --agg-levels 1
--no-agg-bfs` is the engine as described above, and it is the configuration
every table in "Results" was measured with.

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Needs CMake >= 3.22, CUDA 12.4, an 11 GB GPU.  Variant builds, each in its own
directory:

- `-DWIDE_CANDIDATE=ON`: 32-bit candidate indices, needed when a candidate set
  exceeds `SHRT_MAX` (the default build stops with an explicit error).
- `-DFILTER_PROFILE=ON`: synchronises after every filter stage and prints
  `FILTER_STAGE <name> <ms>` on stderr.  Attribution only: the extra
  synchronisations make the stage total slower than the normal build.
- `-DDFS_PROFILE=ON`: per-level profile of the DFS suffix.

## Run

```bash
./ER -d /path/data.graph -q /path/query.in [options]
./ER -d /path/data.graph -q /path/query_dir [options]   # every *.in file in it
```

`-q` takes one query file or a directory of query files.  With a directory the
data graph is loaded and indexed once and the queries are run one after the
other in the same process; see "A directory of queries" below.

The defaults are `--materialize --bench --order-strategy frontier --cap 4000000
--dfs-threshold 1000000 --agg-levels auto --agg-cap 8`. Symmetry pruning and
DFS binary search reuse are enabled in the standard build. The tables in
"Results" were measured before `--agg-levels auto` existed; to run that
configuration, add `--count-only --agg-levels 1 --no-agg-bfs`.  The measurements of "The
aggregated tail" in front of "The length of the tail" are those of `--agg-cap
2 --no-agg-bfs`, and those of "The length of the tail" of `--no-agg-bfs`.

| Option | Meaning |
|---|---|
| `--materialize` | default. Retain compressed enumeration histories on the device until the terminal search completes. Prints `ENUM_MEM` for each query |
| `--count-only` | keep only multiplicities across merges and folds |
| `--order a,b,c,...` | provide a connected matching order and bypass the frontier planner |
| `--order-strategy frontier` | enabled by default. Evaluate matching orders for eligible tree queries using candidate-degree sketches, projected live frontiers, and DFS block residency. Use the structural heuristic when the planner does not select a new order. The planner and any repeated candidate preparation are included in `ALGO_MS order`. |
| `--order-strategy default` | use the structural heuristic directly |
| `--plan-order` | print `MATCHING_ORDER source=... order=...` after frontier planning and exit before search. Benchmark output is disabled in this mode. Pass the resulting vertex list to `--order` to reuse it across runs. |
| `--cap N` | level-buffer capacity in partials (default 4,000,000) |
| `--blocks N` | max grid blocks per level (default 1024) |
| `--dfs-threshold N` | switch to the DFS suffix at this frontier size (default 1,000,000; 0 = off, which also disables the aggregation) |
| `--dfs-min-pos P` | do not start the DFS suffix before position P |
| `--no-agg` | disable aggregation of the tail (every position is enumerated) |
| `--no-binary-reuse` | use data-vertex ID searches for DFS tail counts in a build with `DFS_AGG_INDEX=ON` |
| `--agg-max-share N` | max label-sharing positions for an aggregatable last position (default 32) |
| `--agg-levels K` | how many positions at the end of the order are aggregated: `auto` (default) or 1 to 8.  1: only the last position.  K: up to K - 1 more pendants, with pairwise different labels, are moved to the positions in front of it before the search starts, and the tail is counted as a product; a query with fewer such pendants gets the longest tail it has.  `auto`: the same tail, but the BFS keeps the order of the single aggregated position.  A tail pendant that does not already end that order is only moved when the engine hands off to the suffix while it is still unmapped (`AGG_SWITCH`), so the tail is as long as the pendants that are unmapped at the handoff; and at the last position in front of a tail of two or more the engine hands off whenever the frontier has at least `--agg-min-rows` rows (`AGG_FRONT`).  `AGG_AUTO` prints what the query offers (`static`: the order already ends with two or more of the pendants, `lazy`: some are deferred, `single`: none), `AGG_STAGES` the deferred tails (position of the earliest pendant each one moves, its length), `AGG_TAIL k=...` the tail that was used (the last such line after a switch).  See "The aggregated tail" |
| `--agg-cap K` | with `--agg-levels auto`: the longest tail, 1 to 8 (default 8).  `--agg-cap 2` is the default of 2026-11-12 before the tail was allowed to be longer than two |
| `--agg-min-rows N` | with `--agg-levels auto`: smallest frontier that is handed to the suffix in front of a 2-tail (default 256) |
| `--agg-min-rows-long N` | the same in front of a tail of three or more (default 32) |
| `--no-agg-bfs` | keep the closed form in the DFS suffix only (the engine before "Aggregation in the BFS"): a query that finishes in the BFS enumerates its pendants, and the handoff rules in front of the tail apply |
| `--agg-front MODE` | who runs the last position that has to be enumerated when everything behind it is aggregated: `fused` (the BFS front kernel), `suffix` (the DFS suffix), `level` (an ordinary level and dedup pass, then a fold), or `auto` (default): `fused` below `--agg-front-rows` frontier rows, `suffix` from there on.  `AGG_FRONT ... front=` prints the choice |
| `--agg-front-rows N` | the frontier size from which `--agg-front auto` uses the suffix (default 65536) |
| `--no-agg-fold` | experiments: only aggregate the run of pendants that ends the order in the BFS, not the ones in the middle of it |
| `--handoff-at P` | experiments: hand off to the suffix exactly at position P and nowhere else (P >= number of query vertices: never; a level that overflows `--cap` still falls back to the suffix).  Used by `bench/agg_k_sweep.py` |
| `--agg-min-tail K`, `--agg-deep-rows N` | experiments, see "The length of the tail": apply the handoff in front of the tail from a K-tail on (default 2); also hand off further in front of the tail from N rows on when no dedup pass in between can merge rows (default 0: never) |
| `--agg-work X` | hand off in front of the last position when (frontier rows) x (largest candidate set of the tail) exceeds X (default 5e7, the value that used to be fixed) |
| `--no-dedup` / `--no-dedup-levels` | disable frontier dedup entirely / keep only the handoff pass |
| `--dedup-min N` | skip a per-level dedup pass below N rows (default 256) |
| `--no-sym` | ablation: skip the automorphism restriction |
| `--cpu-filter` | use the host reference filter instead of the device one (same candidate sets; for A/B checks) |
| `--check-filter` | also run the host filter and compare the candidate sets vertex by vertex; prints `FILTER_CHECK identical` or `FILTER_CHECK MISMATCH` on stderr, exit code 3 on a mismatch |
| `--pool-mb N` | device memory reserved in the CUDA memory pool before anything is timed (default 4096; capped at 90% of the free device memory; 0 = reserve nothing) |
| `--bench` | default output mode. Print algorithm-only timing and results, including `MATCHING_ORDER` when using the frontier strategy without an explicit order. |
| `--no-bench` | print detailed search diagnostics and `TOTAL_MS` |

`--adaptive`, `--groups`, `--max-e`, `--mid-threshold`, `--task-threshold`,
`--extra-budget` and `--static-stats` are **rejected** (exit code 2) rather
than ignored, so an old command line cannot silently run a different
configuration from the one it names.  The V/E ablations still live in
`engine/hybrid`.

### Compressed enumeration histories

With `--materialize`, each successful merge records the data vertex IDs of
the newly retired positions. Group boundaries and a parent group per input
row preserve correlations across merges. A nonterminal pendant fold records
the symmetry-bounded candidate slice and the offsets excluded by injectivity.
These slices share the candidate graph, including across deferred tail
renumbering. If a layer allocation fails, the engine keeps the unmerged
frontier or extends the pendant normally.

Nonterminal BFS rows pass their group IDs through a spare column of the
existing level buffer. DFS carries group IDs with the roots during work
stealing. Terminal kernels consume the group weights and accumulate counts.
They leave no branch records. The query releases all history layers on the
search stream without reconstructing matches.

`ENUM_MEM retained_bytes` sums `retired_bytes`, `choice_bytes` and
`metadata_bytes` across all retained layers. The line also reports merge
`layers`, `fold_layers`, `parent_links`, `refused_merges` and `refused_folds`.
`alloc_ms` is included in `ALGO_MS search_cpu` and `write_ms` in `ALGO_MS gpu`.
The latter covers dedicated layer writes only. Fold descriptors and group
propagation are timed inside the regular search kernels. For the full
overhead, compare `ALGO_MS total` and `INIT_MS peak_bytes` across the two
modes with the same inputs and search configuration. Use
`run_er.py --compare-materialization` from the repository root for this
comparison.

### A directory of queries

With `-q <directory>` the engine runs every regular file named `*.in` in that
directory (subdirectories are not searched), in natural order of the file
names (`Q_2.in` before `Q_10.in`).  All options apply to every query;
`--order` names the vertices of one query and is rejected (exit code 2).

In a directory run each query starts with a `QUERY` line. In `--no-bench`
mode, each query then prints its detailed diagnostics. Two lines close the
batch.

```
QUERY /path/query_dir/Q_0.in
...                                  # the lines of a single run, ending with
Result: <count>                      #   TOTAL_MS and Result
QUERY /path/query_dir/Q_1.in
...
BATCH queries=100 ok=100 failed=0
INIT_MS context=... pool=... | pool_mb=... peak_mb=... grown=0 peak_bytes=... (not part of ALGO_MS)
```

In the default benchmark mode, `LOAD_MS` is printed once before the first
query. Each query prints `ALGO_MS`, its matching order when available, and
`Result`. `BATCH` carries the sum of the `ALGO_MS` totals.

```
LOAD_MS graph=... index=... (not part of ALGO_MS)
QUERY /path/query_dir/Q_0.in
ALGO_MS total=... cpu=... gpu=... | order=... ...
MATCHING_ORDER source=retained order=...
Result: <count>
...
BATCH queries=100 ok=100 failed=0 algo_ms=...
INIT_MS ...
```

`INIT_MS` covers the whole batch: `peak_mb` is the largest amount of device
memory any query had in use, `grown=1` means some query outgrew the pool.

A query that cannot be run (more than `QVMAX` vertices, a query graph that is
not connected, a candidate set too large for the build's candidate index, a
`--check-filter` mismatch) prints its reason and
`QUERY_FAILED <path> status=<n>` on stderr, `QUERY_FAILED status=<n>` on
stdout in place of its `Result` line, and the batch continues.  The exit code
is 0 when every query ran, 1 when at least one failed, 3 when at least one
failure was a `--check-filter` mismatch.  What a batch does not survive:

- a CUDA error (for example device memory exhausted) still ends the process,
  as it does for a single query;
- a query cannot be interrupted, so one very long query holds up the queries
  after it.  The results of the earlier queries are already printed
  (the output is flushed at every `QUERY` line).

Every query releases its device memory before the next one starts; if one does
not, the engine prints `gpu_mem: <query> left <n> bytes of device memory
allocated` on stderr.

**`ALGO_MS` of a batch is not the `ALGO_MS` of one process per query.**  The
first query of a batch costs what it costs alone; the later ones are cheaper,
because the one-time costs a process pays inside its first query are paid once
per batch.  Measured on an idle GPU against one process per query, same engine
otherwise, counts identical on every query:

| folder | queries | sum of `total`, per process -> batch | per-query geomean |
|---|---|---|---|
| github query_4 | 100 | 101.8 -> 62.0 ms | 1.66x |
| github query_8 | 100 | 1440.3 -> 1418.5 ms | 1.16x |
| dblp query_12 (52 that finish within 30 s) | 52 | 23473.7 -> 23439.6 ms | 1.11x |
| gowalla query_8 | 10 | 93.3 -> 88.4 ms | 1.15x |
| wikitalk query_8 | 6 | 57.8 -> 54.8 ms | 1.21x |
| youtube query_8 (without Q_1) | 5 | 6813.5 -> 6835.1 ms | 1.07x |

So a batch number must not be compared with a per-process number, of this
engine or of another one.  The result tables below, `bench/verify_final.py`
and `bench/bench_algo.py` are all one process per query.

Output differences from `engine/hybrid` that a parser has to know about:

- `LEVEL` lines have no `type=` field and there is no `PLAN_GROUPS` or `STATS`
  line.
- `--bench` prints two more lines, and `ALGO_MS` has a `filter_gpu` field and
  no `stats` field (`INIT_MS` is also printed, after `Result`, without
  `--bench`):

```
INIT_MS context=... pool=... | pool_mb=... peak_mb=... grown=0 peak_bytes=... (not part of ALGO_MS)
LOAD_MS graph=... index=... (not part of ALGO_MS)
ALGO_MS total=... cpu=... gpu=... | order=... filter=... filter_gpu=... cgbuild=... search_cpu=... dedup=... suffix=...
Result: <count>
```

`filter` is the whole filter stage by host wall clock.  `filter_gpu` is its
device part (kernels, the wait for them, readback of the candidate sets) and
is counted under `gpu`; the rest is counted under `cpu`.  So `gpu` here is
not the same quantity as `gpu` of `engine/hybrid`: the search kernels alone are
`gpu - filter_gpu`.

## The filter

Both filters compute the same thing:

1. label + NLF: `v` is a candidate of `u` when `label(v) = label(u)` and, for
   every label `l`, `v` has at least as many neighbours labelled `l` as `u`;
2. refinement: one pass over the query vertices in BFS order and one in
   reverse, each removing the candidates of `u` that have no neighbour among
   the current candidates of some query neighbour of `u`.

**Data-graph index** (`data_graph.{h,cu}`, built once at load).

- *Positions.*  The vertices are renumbered by (label, id); the rank of a
  vertex in that order is its position.  The vertices of one label are one
  contiguous range of positions (its bucket), in ascending id order.  A query
  vertex draws its candidates from one bucket, so a candidate bitmap row needs
  one bit per vertex of that bucket, not one per data vertex.  The adjacency,
  the bitmap and the candidate graph all work in positions; vertex ids only
  come back in the last kernel.
- *Runs.*  The adjacency of a vertex is sorted by position, hence by (label of
  the neighbour, neighbour id), and cut into runs of equal label with a
  per-vertex run directory.  The neighbours of `v` labelled `l` are one
  contiguous, id-sorted range, and the NLF entry is the length of that run.
- *Signatures.*  Two 64-bit words per vertex: bit `l mod 64` of `any` is set
  when the vertex has a neighbour labelled `l`, of `two` when it has at least
  two.  With at most 64 labels the bits are exact: NLF counts of 1 and 2 are
  decided by the signature alone, and the run for label `l` is found with a
  popcount instead of a search.  With more labels the signatures are only a
  pre-test and the run is found by binary search.

The build is multi-threaded (up to 16 threads) when the adjacency has at least
2^20 entries.  The threshold is measured, not derived: on github (578,006
entries) threads shorten the build from 31 to 23 ms, but the query that follows
then runs about 20% slower in every bucket (1.23 -> 1.5 ms `ALGO_MS`).  The
cause was not identified.  From dblp upwards the query times are the same
either way.

**Device stages** (`filter.cu`), all on the default stream; the host waits
once, in the readback of the candidate-set offsets:

| Stage | Work |
|---|---|
| `nlf_kernel` | one warp per (distinct query label, 32 vertices of that label's bucket); two signature compares, then only the run-directory lookups the signatures do not decide; writes one bitmap word per query vertex of that label |
| `refine_kernel` | one launch per step, at most 2n - 1; one warp per word of row `u`; walks only the run with the query neighbour's label and stops at the first supporting neighbour |
| `count_kernel` | popcount per block of 256 bitmap words; not launched when the bitmap fits one block |
| `write_kernel` | one thread per bitmap word; ranks the word, emits its candidates in ascending order, as positions and as vertex ids, and writes the candidate-set offsets |

One warp owns one bitmap word in the first two kernels: its 32 lanes test the
32 vertices of the word and the word is written once from the ballot.  There
are no atomics, the bitmap is never cleared, and an all-zero word costs the
refinement one read.

A refinement step writes row `u` and only reads the rows of `u`'s query
neighbours, so the candidates of `u` are independent of one another and the
parallel step computes exactly what the sequential host loop does.  Two steps
of the host schedule do no work and are not paid for:

- the reverse pass starts at the vertex the forward pass ended with, and
  nothing changed in between, so that step is not launched;
- a step for `u` returns at once when no row of a query neighbour of `u` lost
  a candidate since `u` was last refined (every remaining candidate of `u`
  still has the support it was kept for).  The kernels record the last step
  that shrank each row, so this needs no readback.

Only the offsets and the candidate positions are copied to the host (the
candidate-graph build needs them).  The candidate vertex ids are only read by
the search kernels and stay on the device.

**Relation to FSSM-64mem's filter.**  The bitmap-per-query-vertex layout and
the popcount compaction are taken from it.  What is different:

- FSSM visits every data vertex and rebuilds its neighbour-label histogram by
  walking the adjacency with a label gather per neighbour.  Here only the
  vertices carrying a query label are visited, and the NLF test is two 64-bit
  compares against the precomputed signatures (plus a run-directory lookup for
  a required count of three or more); the adjacency is not touched.
- FSSM's rows have one bit per data vertex; here one bit per vertex of the
  query vertex's label.
- FSSM's filter stops at label/degree/NLF; this one also runs the refinement
  on the device, which is where most of the host time used to go.
- FSSM compacts with one scan per query vertex; here all rows are compacted by
  one count and one write kernel.

No timing comparison against FSSM's filter was made: the two do not compute the
same candidate sets (FSSM has no refinement and has a similarity threshold).

**Candidate graph** (`candidate.cu`, still on the host).  Built in positions:
for a query edge `(u1, u2)` only the run of `N(v)` with `u2`'s label is walked,
and a position-to-index scratch array replaces the per-edge `cand_idx` tables
and the `vector<bool>` membership bitmaps.

### What is and is not in `ALGO_MS`

The index build is part of the graph load and is **not** in `ALGO_MS`.  It
replaces the per-vertex NLF hash maps that `engine/hybrid` and gMatch build
while loading the graph, which are not in their `ALGO_MS` either; `LOAD_MS`
prints both numbers on every `--bench` run so the excluded cost stays visible.
The filter workspace (bitmap, block sums, output buffers) is allocated with the
index and reused.  The CUDA module that holds the kernels is also loaded there
(`gpu_filter_load`, an empty kernel launch, about 2 ms): it is paid once per
process by whichever call touches the module first.  The previous filter did
not pay it in the query either (its first call took 0.2 ms); the only device
call it made at load that this one does not is a cub size query, so that is
presumably where it went, but that was not traced.

The filter stage itself is timed by host wall clock from the query-side
preparation until the offsets and the candidate positions are on the host,
including the wait for the kernels and both device-to-host copies.

### Device memory

Every device buffer is allocated with `cudaMallocAsync` and freed with
`cudaFreeAsync` on the default stream (`gpu_mem.h`), so it comes from the
device's default CUDA memory pool.  `gpu_mem::init` runs first in `main`: it
creates the context, sets the pool's release threshold so that freed blocks
stay in the pool, and reserves `--pool-mb` MB (default 4096, at most 90% of
the free device memory) by allocating one block and freeing it.  None of that
is timed: it is outside `ALGO_MS`, `TOTAL_MS` and the load times, and
`INIT_MS context=... pool=...` reports it on every run.

Allocations that happen inside a timed region (the dedup workspace and output
buffers, the radix-sort temp buffer, the suffix launch's queues) are still
inside it; they are now sub-allocations of the reservation.  The same line
says whether that held: `peak_mb` is the most device memory in use at once,
and `grown=1` means the pool had to grow past the reservation, i.e. some
allocation went to the driver where it was timed.  Raise `--pool-mb` then.

Two things are not pooled: the pinned host buffer of the filter result
(`cudaMallocHost`) and the `thrust::device_vector`s of `--sort-prefix`.

## The aggregated tail

A position at the end of the order whose query vertex is a pendant (one
neighbour) is not enumerated by the suffix: the number of ways to map it is
the length of one candidate list, minus the injectivity collisions with
mapped vertices of its label, cut to the prefix the symmetry restriction
allows.  `--agg-levels` says how many such positions there are:

- **1**: the last position.  A pendant is moved there before the search
  starts (`AGG_REORDER`).
- **2**: also the position in front of it, for a second pendant whose label
  differs from the first one's.  Two pendants with different labels can never
  take the same data vertex and no automorphism relates them, so a partial
  extends in (count of one) x (count of the other) ways.  The second pendant
  is moved to position n-2 before the search starts as well.  Two pendants
  with the same label are not handled.
- **3 to 8**: the same for more pendants with pairwise different labels.
- **auto** (default): the tail, taken only where it pays.  The rest of this
  section describes and measures it as it was first built, with at most two
  positions and in the suffix only (`--agg-cap 2 --no-agg-bfs` today); "The
  length of the tail" and "Aggregation in the BFS" below are the current
  default.  `--agg-levels` only sets the tail of the suffix: in this section
  and the next, every setting named (`--agg-levels 1`, `2`, `auto`, the caps)
  was measured before the BFS aggregated anything, and needs `--no-agg-bfs`
  to be run again as it was.

Where the static 2-tail pays and where it does not (190 queries: github
`query_8`, the first 50 of github and of dblp `query_12`, minus those that
exceed 30 s; 119 of them have a second pendant):

- when the engine ends in the suffix anyway, the suffix has one position less
  to enumerate: 3.38x geomean on 72 queries, none slower;
- when the plan finishes in the BFS and the second pendant already stands at
  n-2, the plan does not change;
- when the plan finishes in the BFS and the pendant has to be moved, the
  order of the BFS levels changes, and that can cost more than the tail
  saves: github `query_8/Q_91` 1.15 -> 2.45 ms (the frontier that collapsed
  to 516 rows in the dedup pass after the pendant's level stays at 9,594).

`auto` therefore does three things:

1. The BFS keeps the order of the single aggregated position.  A second
   pendant that is not at n-2 is *deferred* (`AGG_AUTO lazy pos=P`).
2. If the engine hands off to the suffix while that pendant is still unmapped
   (frontier at the threshold, level overflow, rule 3), the suffix runs on the
   order with the pendant moved to n-2 (`AGG_SWITCH`).  Nothing is recomputed
   on the device: the per-vertex tables of the candidate graph are renumbered
   (`candidate_graph_GPU::renumber`), which is valid because a pendant that
   moves away from its anchor keeps the direction of every query edge.
3. In front of a 2-tail, at position n-3, the engine hands off whenever the
   frontier has at least `--agg-min-rows` rows (default 256; `AGG_FRONT`).
   The suffix enumerates that one level and counts the two behind it; the BFS
   would materialise and sort two levels.

Measured with `--agg-levels 1`, `2` and `auto` given explicitly, idle RTX 2080
Ti, 2026-11-11, one process per run, minimum over the rounds.  Time is the
device time by events: level kernels + dedup passes + the whole suffix launch.
"Faster"/"slower" is beyond 5% and 0.1 ms.

| queries | n | 1 -> 2 | 1 -> auto |
|---|---|---|---|
| second pendant available | 119 | 2.16x, 78 faster, 2 slower | 2.39x, 113 faster, 0 slower |
| ... 1-tail plan runs the suffix | 72 | 3.38x, 64 faster, 0 slower | 3.61x, 72 faster, 0 slower |
| ... 1-tail plan finishes in BFS | 47 | 1.09x, 14 faster, 2 slower | 1.27x, 41 faster, 0 slower |
| no second pendant | 71 | same plan | same plan |

Sum of the time, ms, over the queries of a panel that finish in all three
settings: github `query_8` (100) 1403 -> 258 -> 239; dblp `query_12` (49)
37393 -> 28154 -> 28169; github `query_12` (41) 129397 -> 23421 -> 23669.
Seven github `query_12` queries exceed 30 s with `1` and finish in 1.6-19.7 s
with `2` or `auto`.  Raw data and reports: `results/agg_levels/auto_*.json`,
`bench/agg_trace.py`, `bench/agg_trace_report.py`.

What goes with those numbers:

- **Rule 3 depends on a launch that used to cost 1 ms.**  Every suffix launch
  called `cudaGetDeviceProperties` (0.9 ms).  The SM count is now read once in
  `gpu_mem::init`, for every setting.  That time was outside `ALGO_MS` (the
  launch setup is not counted there), which is why the table uses event time.
- **The floor of 256 rows is measured, on one GPU and two panels**
  (`results/agg_levels/auto_floor_*.json`, `bench/agg_floor_report.py`, 120
  queries of amazon `query_12` and github `query_4`, 83 of which reach
  position n-3 with a 2-tail): below 64 rows the handoff loses 0.15-0.17 ms on
  32 of 33 queries; from 256 rows up it is never slower and gains 0.19 ms on
  average (46 queries); between 64 and 256 rows there are four queries, three
  faster and one slower.
- **A deferred pendant further than n-3 from the tail** is only taken when the
  engine hands off anyway; rule 3 was not measured there.
- **`--agg-levels 1` is not exactly the engine of the Results tables.**  The
  kernels were restructured for the tail; with `--agg-levels 1` two of three
  long queries are 1.2-1.4% slower than commit `a417b67` and the third 2.8%
  faster (github `query_12/Q_4` 563 -> 571 ms, dblp `query_12/Q_20` 1077 ->
  1089 ms, github `query_12/Q_0` 1040 -> 1010 ms).
- **In the sums above, github `query_12` is slower with `auto` than with `2`**
  by 250 ms.  That is one 6 s query whose plan is the same in all three
  settings and which was timed once (`Q_17`, 5770 vs 6066 ms).
- **One query used to return a varying count, in every setting and in commit
  `a417b67`: github `query_12/Q_24`.  Fixed 2026-11-12** (`dedup.cu`).  It was
  a buffer overflow in the dedup workspace, not a property of the query.  The
  second key word (`d_k1`, `d_k1_b`, used when the live positions do not fit
  one 64-bit word) was allocated with the row count of the pass that first
  needed it and then kept.  On `Q_24` (11-bit fields, 5 per word) the pass at
  position 6 allocated it for 17,360 rows and the pass at position 7 wrote
  21,696 rows into it: 21,696 still fits the capacity left by position 5
  (46,376), so nothing was reallocated.  Distinct rows were then merged
  (21,690-21,696 runs reported for 21,696 distinct rows), which changes the
  count only when the merged rows have different numbers of completions.  The
  pair is now allocated at the workspace capacity, like the other buffers.
  What the out-of-bounds writes overwrote was not traced.
  - 40 interleaved runs of each build, no options: before, position 7 reported
    fewer than 21,696 rows in 29 runs and the count was wrong in 10; after,
    21,696 rows and 161,481,843,641 in all 40, which is also the count of
    `--no-dedup-levels`.  15 runs each of `--agg-levels 1`, `--agg-levels 2`
    and `--bench` return the same count.
  - Replaying the old allocation rule over the dedup traces in
    `results/agg_levels/auto_*.json` (320 queries, 944 runs) finds the
    overflow on this query only.  The fixed build returns the recorded `auto`
    count on 247 of those queries (github `query_8` and `query_4` as batches,
    the github and dblp `query_12` queries recorded under 4 s); the nine
    slower ones were not rerun.
  - The `auto` entry of `Q_24` in `auto_github_query_12.json`
    (161,481,893,326) is one of the corrupted runs.  The file was not
    regenerated.

As the default (2026-11-12, no options, against `--agg-levels 1`):

- `ALGO_MS` summed over a batch (`-q <directory> --bench`, three runs each):
  github `query_8` 1426-1438 -> 240-241 ms, dblp `query_8` 187-190 -> 169-172
  ms, github `query_4` 62-63 -> 37-38 ms.  The committed engine (`a417b67`)
  is at 1397-1433, 187-194 and 62-63 ms, i.e. `--agg-levels 1` is the old
  engine within noise here.
- Counts on datasets the measurements above do not cover (first 20 queries of
  gowalla `query_8`, wikitalk `query_8`, youtube `query_8` and gowalla
  `query_12`, 25 s limit): 70 queries finish both ways, all identical.  The
  wide build (`-DWIDE_CANDIDATE=ON`) returns the same counts as the default
  build on 16 queries, 13 of them with a switch.
- **Seven of those queries finish only with the default.**  Four were
  confirmed by letting `--agg-levels 1` run on (gowalla `query_12` Q_3, Q_14,
  Q_15, Q_18: 30-73 s against 0.2-15 s).  Three have no enumerated reference:
  youtube `query_8/Q_1` (2.7 s, 171,292,219,411,907), gowalla `query_12/Q_5`
  and `Q_8` (4 s each).  Their counts agree with `--agg-levels 2`, which
  shares the closed form; `--agg-levels 1` exceeds 110 s on each.

Counts: identical between the three settings on the 190 queries (github
`query_12/Q_24` only since the fix above); identical to `--agg-levels 1` with
the handoff forced at different positions (100 runs on 27 queries, 69 of them
with a switch);
identical to `--no-agg` on symmetric queries with a deferred pendant (7 real
ones, 23 variants with a twin vertex added, and the two queries
`bench/testdata/sym_deferred_tail{1,2}.in`, whose tail carries a symmetry
bound after the switch).

### The length of the tail (2026-11-12)

Until here the tail had at most two positions.  It now has up to eight
(`AGG_MAX`; the suffix kernels are compiled once per length), and with
`--agg-levels auto` its length is not a setting: it follows from the query,
from the matching order and from where the search hands off.

1. **The query** gives the candidates: its pendants, at most one per label,
   chosen as for the 2-tail (fewest label-sharing positions first).
   `--agg-cap` (default 8) limits how many are taken.
2. **The matching order** splits them.  The ones that already end the order
   are in the tail from the start (`static=` in `AGG_STAGES`).  Every other
   one is deferred, and there is one *stage* per deferred pendant: stage j is
   the order with the j + 1 deferred pendants that stand latest moved behind
   everything else (`[pos=P k=K]`: P is the earliest position it moves, K its
   tail length).
3. **The handoff** picks the stage.  A handoff at position p takes the stage
   that moves every deferred pendant still unmapped at p; the pendants the BFS
   has already mapped stay where they are.  So the earlier the engine hands
   off, the longer the tail, and a plan that finishes in the BFS moves
   nothing.
4. In front of the tail (one unmapped position left that is not in it) the
   engine hands off from 256 rows for a 2-tail, as before, and from 32 rows
   for a tail of three or more (`--agg-min-rows-long`).

No cost model picks the length, because the measurements did not ask for one:
with the handoff at the same position, in front of both tails, the longer
tail was faster in every measured run (second table).  What is left to choose
is the handoff position, and that is not solved (see the caveats).

Measured on an idle RTX 2080 Ti with `bench/agg_k_sweep.py`: one batch
process per configuration, a warm-up query first, minimum over the rounds
(three on the first four panels, two on the others; github `query_12`: two
for `1` and cap 2, one for the larger caps).  Time is the device time by
events (level kernels + dedup passes + the whole suffix launch), summed in
ms over the queries that have a count in every column; the ratio is the
geomean against `--agg-levels 1`.  These are batch numbers and are not
comparable with the per-process numbers above.  `ALGO_MS` was not measured.

| panel | queries | `--agg-levels 1` | cap 2 | cap 3 | cap 4 | cap 8 (default) |
|---|---|---|---|---|---|---|
| github query_8 | 100 | 1382.1 | 205.7, 1.81x | 171.8, 2.02x | 169.6, 2.06x | 169.8, 2.06x |
| dblp query_8 | 100 | 129.0 | 113.8, 1.19x | 109.1, 1.28x | 107.7, 1.31x | 107.7, 1.32x |
| gowalla query_8 | 99 of 100 | 1724.1 | 442.4, 1.76x | 305.7, 2.16x | 304.4, 2.19x | 305.0, 2.18x |
| amazon query_12 | 100 | 9.6 | 9.6, 1.00x | 9.7, 0.99x | 9.6, 0.99x | 9.6, 0.99x |
| youtube query_8 | 47 of 50 | 17974.5 | 623.0, 4.53x | 183.3, 9.88x | 153.7, 13.09x | 151.7, 14.02x |
| wikitalk query_8 | 49 of 50 | 11553.1 | 419.6, 1.99x | 364.8, 3.30x | 357.6, 4.29x | 351.7, 5.26x |
| dblp query_12 | 49 of 50 | 37374.1 | 28109.9, 1.35x | 27947.0, 1.47x | 27926.1, 1.53x | 27928.1, 1.53x |
| github query_12 | 39 of 50 | 84587.4 | 20821.4, 2.38x | 14289.2, 3.41x | 13863.3, 3.43x | 13664.6, 3.42x |
| all | 583 | | 1.64x | 2.00x | 2.12x | 2.16x |

Cap 8 against cap 2, the previous default, on the 595 queries both finish:
1.40x geomean, 152 faster, 4 slower (beyond 5% and 0.1 ms).  On the 179 of
them where the tail is longer than two: 3.09x.  Queries `--agg-levels 1` does
not finish within the limit (10-20 s without output) are not in the table:
youtube `Q_1`, `Q_30`, `Q_39` take 10781 ms with cap 2 and 336 ms with cap 8,
nine github `query_12` queries 83937 and 10911 ms.  gowalla `query_8/Q_39`
and wikitalk `query_8/Q_12` finish only with a tail of three or more.

The tail cap 8 ends up with, over those 595 queries: none 49, one position
147, two 221, three 118, four 37, five 15, six 8.  The smallest cap that is
as fast as the best one is 2 on 443 queries, 3 on 99, 4 on 34, 6 or more on
19.

The handoff forced at the same position (`--handoff-at`) with cap 2 and with
cap 8, on the runs where cap 8 then has the longer tail, by the number of
positions the suffix enumerates in front of that tail:

| panel | 1 position | 2 positions | 3 or more | handoff inside the cap-8 tail |
|---|---|---|---|---|
| github query_8 | 3.83x, 13 runs, 0 slower | 9.26x, 13, 0 slower | 9.82x, 11, 0 slower | 1.02x, 41 runs, 16 slower |
| youtube query_8 | 12.27x, 44, 0 slower | 10.52x, 20, 0 slower | no such run | 3.36x, 63, 2 slower |
| wikitalk query_8 | 10.90x, 30, 0 slower | 5.95x, 15, 0 slower | no such run | 2.77x, 114, 3 slower |

What goes with those numbers:

- **The handoff position is still chosen by rules, and the rules are behind
  the best position.**  github `query_8`, caps 1, 2, 3, 8 with the handoff
  forced at every position from 2 to n: the best plan per query sums to 126.9
  ms against 169.9 ms for the default, which is 1.22x behind (geomean) and
  more than 10% behind on 55 of the 100 queries.  The gap is where the suffix
  starts, not the tail length (`Q_92`: 4.41 ms from position 5, 2.02 ms from
  position 4, a 2-tail in both).  Two rules for it were tried and are not the
  default:
  - `--agg-min-tail 1`, the handoff in front of the tail for a single
    aggregated position as well: 1.03x on github `query_8` (12 queries
    faster, none slower), 1.04x dblp `query_8`, 1.02x gowalla `query_8`,
    1.01x dblp `query_12`, 0.99x-1.00x on amazon, youtube and wikitalk; not
    measured on github `query_12`.
  - `--agg-deep-rows 4096`, a handoff further in front of the tail when no
    dedup pass in between can merge rows: github `query_8` 169.9 -> 165.9
    ms, but youtube `query_8` 489.4 -> 2775.5 ms (`Q_1` 334 -> 2620 ms: the
    suffix starts from 7,363 rows at position 2 instead of 915,797 at
    position 3; five more queries are 19-44% slower, one is faster).
- **A handoff that lands inside the tail can be slower with the longer
  tail** (last column).  The suffix then enumerates the first unmapped tail
  pendant, and which one that is follows the label-sharing order of the tail,
  not the list lengths: github `query_8/Q_33` forced at position 5 takes 6.73
  ms with cap 2 and 52.39 ms with cap 8.  Under the rules no query of the
  eight panels hands off inside a tail of two or more, with cap 2 or with cap
  8, so this was only seen with a forced position.
- **The floor of 32 rows rests on few queries, most of them with a tail of
  five or six.**  Floor 0 against floor 256 where they differ (five panels):
  tails of five and six between 32 and 256 rows, 11 queries, all faster with
  the handoff, by 0.07-0.80 ms; tails of three and four, 23 queries below 32
  rows (10 slower with the handoff, none faster) and one at 128-256 rows
  (faster); none between 32 and 128 rows.  For a 2-tail the 256 of the
  previous section is confirmed: 31 queries below 128 rows, 30 of them slower with
  the handoff, by 0.06 ms on average; 3 at 128-256 rows, faster.  Floor 32 against floor
  256 on wikitalk `query_8`: 1.36x, 11 queries faster.
- **The four queries slower than with cap 2 run the same plan in both.**
  amazon `query_12/Q_25` (0.16 -> 0.32 ms) and wikitalk `query_8/Q_1` (0.57
  -> 0.75 ms) are equal in separate processes (five runs each, 0.34-0.36 and
  0.98-1.10 ms in both settings); inside a batch one dedup pass or the suffix
  launch is slower, depending on what ran before.  The cause was not traced.
  github `query_12/Q_46` (1440 -> 1690 ms, 1437 ms with cap 4) and `Q_34`
  (47.4 -> 50.9 ms) are long queries timed once or twice.
- **The static tail still loses where it reorders a plan that stays in the
  BFS**: `--agg-levels 3` to `6` on github `query_8` sum to 195 ms (1.69x)
  with `Q_91` at 0.88 -> 2.17 ms; wikitalk `query_8/Q_28` 1.37 -> 6.45 ms.
- **amazon does not move**: its frontiers stay below either floor.
- Only the first 50 queries of youtube, wikitalk and the two `query_12`
  panels were run; patents and gowalla `query_12` were not.

Counts (`bench/agg_k_counts.py`): 14,982 runs on 597 queries of the eight
panels, 0 disagreements.  They cover `--agg-levels 1` to `6`, the caps 2, 3,
4, 6, 8, the forced handoff positions and the rule variants, and as
references the previous commit (`af8f330`) with `--agg-levels 1` on the six
`query_8`/amazon panels, with `--no-agg` on four of them, and with its default
on the two `query_12` panels.  Symmetric queries: 41 variants of github
`query_8` queries with a twin added to a pendant (alpha 2, a tail of three or
more in all of them, a switch in 30), 17 settings, 668 runs, 0 disagreements;
22 of them finish `--no-agg` and 32 `--agg-levels 1`, the other 9 only agree
between the settings with a tail of two or more.  The three symmetric queries
in `bench/testdata`: 48 runs, `--no-agg` included, equal.  The wide build
returns the counts of the default build on 160 queries, three settings each.
Without an enumerated reference: gowalla `query_8/Q_39` and wikitalk
`query_8/Q_12` (only tails of three or more finish).

Reproduce (raw data in `results/agg_k/`):

```bash
python3 bench/agg_k_sweep.py --dataset github --query-dir query_8 \
    --out results/agg_k/github_query_8.json      # static, auto, forced
python3 bench/agg_k_sweep.py --dataset github --query-dir query_8 --sets static --kmax 1 \
    --cfgs 'n2=--agg-levels auto --agg-cap 2;n8=--agg-levels auto --agg-cap 8' \
    --out results/agg_k/github_query_8.json      # adds columns to the file
python3 bench/agg_k_caps.py results/agg_k/*.json           # first table
python3 bench/agg_k_report.py results/agg_k/github_query_8.json   # best plan per query
python3 bench/agg_k_counts.py results/agg_k/github_query_8.json other_run.json
```

### Aggregation in the BFS (2026-11-12)

Up to here the closed form lived in the DFS suffix only.  A query that
finishes in the BFS enumerated its pendants level by level and relied on the
dedup pass behind each level to collapse them again, and the handoff rules
above existed to get such a query into the suffix for the sake of its tail.
The closed form does not need the suffix: it needs a partial and a candidate
graph.  It is now applied to the rows of the frontier as well.

A position is **foldable** when its vertex is a pendant whose image no later
position observes: no later position carries its label and the symmetry
restriction leads from it to no later position.  (Its anchor and the
positions its count depends on are then all in front of it.)  `AGG_BFS
foldable=...` prints the positions, `end_run` the first position of the
foldable run that ends the order.  The BFS uses them in three places:

1. **Fold** (`FOLD pos=P m=M ... final=0`).  A run of foldable positions in
   the middle of the order is not expanded.  One kernel, one thread per row,
   multiplies the count of each position into the row's multiplicity and
   drops the rows that have no completion; the frontier does not grow.  The
   pendant does not have to be moved for this, so the order of the BFS levels
   stays what it was.  The columns of the run hold index 0 and nothing reads
   them.
2. **Final fold** (`final=1`).  When every position left is foldable, the
   same kernel adds the products up and the query is done.
3. **Front** (`AGG_FRONT ... front=`, `FRONT`).  When one position is left in
   front of the run that ends the order, that position is enumerated and the
   run is folded per valid candidate, with nothing materialised.  Two
   operators can do that: the BFS front kernel (`fused`: the level kernel
   with the closed form in place of the output row) and the suffix, which
   does the same from a work-stealing launch.  `--agg-front auto` takes the
   front kernel below 65,536 frontier rows and the suffix from there on.

The handoff rules of the two sections above (the work estimate, the floors of
256 and 32 rows in front of the tail) are not used in this mode: a tail is no
longer a reason to leave the BFS.  What remains is the frontier threshold,
the level overflow and rule 3.  A suffix that starts behind a fold can still
take a deferred tail ("The length of the tail"), except a stage whose
restriction observes a folded position.  `--no-agg-bfs` is the engine of the
previous section, with any `--agg-levels` setting: the option only sets the
tail of the suffix, and the BFS folds what it can with `--agg-levels 1` too.

Measured as in the previous section (`bench/agg_k_sweep.py`, batch, device
time by events, minimum over three rounds on the first five panels, two on
youtube, wikitalk and dblp `query_12`, one on github `query_12`), `old` is
`--no-agg-bfs`, i.e. the default of the previous section; faster/slower is
beyond 5% and 0.1 ms:

| panel | queries | old, ms | default, ms | geomean | faster | slower |
|---|---|---|---|---|---|---|
| github query_4 | 100 | 23.9 | 13.3 | 1.86x | 23 | 0 |
| github query_8 | 100 | 169.4 | 162.9 | 1.09x | 22 | 1 |
| dblp query_8 | 100 | 107.2 | 99.2 | 1.14x | 26 | 0 |
| gowalla query_8 | 100 | 305.1 | 299.9 | 1.07x | 18 | 0 |
| amazon query_12 | 100 | 9.5 | 8.0 | 1.17x | 3 | 0 |
| youtube query_8 | 50 | 485.2 | 488.2 | 1.09x | 11 | 1 |
| wikitalk query_8 | 50 | 353.0 | 351.5 | 1.70x | 13 | 0 |
| dblp query_12 | 49 of 50 | 27925.2 | 27925.4 | 1.03x | 9 | 0 |
| github query_12 | 48 of 50 | 24542.6 | 25177.6 | 1.01x | 2 | 1 |
| all | 697 | | | 1.22x | 127 | 3 |

The gain is on the short queries, and the sums show it: by the time of
`old`, below 1 ms 442 queries, 1.34x (182.3 -> 152.7 ms); 1 to 5 ms 170
queries, 1.06x; 5 to 100 ms 51 queries, 1.00x; above 100 ms 34 queries, 0.99x.
A long query spends its time in the suffix in front of the tail, which this
does not touch: on the first seven panels the default spends 941 of its 1423
ms in suffix launches, 338 in dedup passes, 104 in level kernels, 19 in the
front kernel and 0.8 in folds (the remaining 21 ms are not itemised by the
report).

By what ends the search, the first seven panels (600 queries): the suffix
before and the front kernel now, 254 queries, 1.36x, none slower; the last
BFS level before and the front kernel now, 166 queries, 1.35x, none slower;
the suffix in both, 125 queries, 1.00x; the last level in both (no pendant
ends the order), 46 queries, 1.00x; a final fold, 8 queries, 2.8x-3.1x; one
query goes from the last level to the suffix (1.8 -> 1.0 ms).

The front, by the frontier it starts from (`--agg-front fused`, `suffix` and
`level` on the 527 queries of those panels that reach it; sums in ms):

| frontier rows | queries | fused | suffix | level | fused faster / slower than suffix |
|---|---|---|---|---|---|
| below 256 | 112 | 16.9 | 26.1 | 18.6 | 12 / 0 |
| 256 - 4,096 | 195 | 72.3 | 89.2 | 99.6 | 24 / 0 |
| 4,096 - 16,384 | 58 | 34.9 | 39.0 | 52.3 | 7 / 0 |
| 16,384 - 65,536 | 55 | 49.5 | 51.1 | 76.0 | 4 / 0 |
| 65,536 - 262,144 | 51 | 70.6 | 67.0 | 121.9 | 1 / 17 |
| above 262,144 | 56 | 236.5 | 207.3 | 325.6 | 1 / 50 |

Always fused 480.7 ms, always suffix 479.7 ms, the better of the two per
query 445.4 ms, the rule at 65,536 rows 448.0 ms (more than 5% and 0.1 ms
behind the better one on 2 queries; 4 at 32,768 and at 131,072, 18 at
262,144).

Folds in the middle of the order: 16 of the 600 queries have one.  On those,
`old` 21.5 ms, `--no-agg-fold` 26.0 ms, default 17.1 ms (1.55x against no
fold, 1.46x against `old`); youtube `query_8/Q_23` 4.76 -> 1.75 ms, where the
level of the pendant has 3.5 M rows and the fold 260,505.

What goes with those numbers:

- **The total time of a panel hardly moves** (1453.3 -> 1422.9 ms on the
  first seven, and the two `query_12` panels are suffix time to 99%).  This
  change removes fixed costs from queries that are short already; it is not
  a second 2x.
- **The three slower queries run the suffix from the same position in both
  settings**: github `query_8/Q_3` 1.64 -> 1.75 ms, youtube `query_8/Q_5`
  0.87 -> 0.97 ms, github `query_12/Q_17` 5818 -> 6317 ms (one run; the same
  query moved between 5581 and 6224 ms with an unchanged plan in the previous
  section).  The first two were not traced.
- **The front kernel loses on large frontiers.**  One warp per partial
  leaves lanes idle when the lists are short; above 262,144 rows the front
  step alone is 103.9 ms fused against 74.8 ms in the suffix.  A front kernel
  with one thread per partial was tried: it is the fastest of the three on
  about half of the frontiers above 65,536 rows (47 of 102), up to 8.7x
  slower than the warp kernel on skewed ones (10.12 against 1.16 ms), and
  slower in total (71.5 against 50.9 ms above 1 M rows); it is not in the
  code.
- **The threshold of 65,536 rows was read off the panels it is reported on**
  (one GPU, the seven panels above).
- **`--agg-front level` is the slowest way to run the front** (0.88x against
  `old` over 600 queries, 211 slower): it materialises and sorts the level the
  other two only walk.  It exists for the comparison.
- **A pendant that shares its label with a later position is not folded**; it
  is still enumerated in the BFS and can still go into a suffix tail.
- **A dedup pass behind a fold is skipped when the front is next.**  It
  merged nothing and cost as much as the front step (gowalla `query_8/Q_17`
  1.51 -> 1.29 ms with the pass skipped).
- **The gap to the best handoff position** of the previous section (1.22x on
  github `query_8`) was not re-measured in this mode, and `ALGO_MS` was not
  measured.
- Batch numbers, first 50 queries of youtube, wikitalk and the `query_12`
  panels, as before.

Counts (`bench/agg_k_counts.py`), all with 0 disagreements:

- the 697 queries of the nine panels: the default, `--no-agg-bfs`, the three
  `--agg-front` modes and `--no-agg-fold` (two settings on the `query_12`
  panels), and on six panels ten more settings each (`--dfs-threshold 50` and
  `2000`, so that the suffix starts behind folds; `--handoff-at 2` to `6`;
  `--agg-cap 2`; `--no-sym`): 8,286 runs.  Compared with them, query by
  query, are the runs of the previous section, which include the previous
  commit with `--agg-levels 1` and with `--no-agg`.
- symmetric queries: 207 variants of github, wikitalk, dblp and youtube
  `query_8` queries with a twin added to a pendant (alpha 2 on 177, 4 to 24
  on 30), 17 settings, 3,416 runs.  The later twin is folded with a symmetry
  bound and a collision correction.  105 of them have a fold in the middle of
  the order, 137 end in the front kernel, and 436 runs start the suffix
  behind a fold.  `--no-agg` finishes on 119 of them; on the other 88 the
  reference is `--no-agg-bfs`.  The three symmetric queries in
  `bench/testdata`: 51 runs, `--no-agg` included.
- the wide build: 220 queries (60 of them twin variants), four settings, 880
  runs, equal to the default build.

Reproduce (raw data in `results/agg_bfs/`):

```bash
python3 bench/agg_k_sweep.py --dataset github --query-dir query_8 --sets none \
    --cfgs 'old=--no-agg-bfs;auto=;nfus=--agg-front fused;nsuf=--agg-front suffix;nlev=--agg-front level;nnofold=--no-agg-fold' \
    --out results/agg_bfs/github_query_8.json
python3 bench/agg_bfs_report.py results/agg_bfs/*.json
```

## Verification

```bash
# counts, candidate sets and ALGO_MS buckets against engine/hybrid, interleaved
python3 bench/verify_final.py --dataset github --query-dir query_8 --ids 0-19 --check-cands

# the panels of the Results section (waits for an idle GPU)
bench/final_sweep.sh

# gMatch vs the final engine, algorithm-only timing
python3 bench/bench_algo.py --engine final --dataset github \
    --queries query_4/Q_92.in query_8/Q_88.in --rounds 2
```

`bench/testdata/absent_label.in` is a query with a label that no data vertex
carries; the result must be 0 with either filter.

`--check-cands` compares set sizes and the candidate-edge total between two
binaries.  `--check-filter` is the stronger check inside one binary: the host
filter is run on the same query and every candidate set is compared element by
element (vertex ids and positions).  `bench/check_filter.py` runs it over the
first 20 queries of 15 panels, four of them on drugbank (96 labels, the only
dataset here on the path where the signatures are not exact):

```bash
python3 bench/check_filter.py
python3 bench/check_filter.py --bin build_wide/ER patents:query_12
```

Timings are only evidence on an otherwise idle GPU.  `verify_final.py` refuses
to start when another compute process is on the device (`--allow-busy` for a
counts-only check) and records in its JSON whether one appeared during the run.

## Results

Idle RTX 2080 Ti, 2026-11-11.  `engine/hybrid --adaptive --dfs-threshold
1000000 --cap 4000000` against this engine with no options (which aggregated
the last position only then: `--count-only --agg-levels 1 --no-agg-bfs` today), interleaved, three
rounds, minimum; `ALGO_MS` buckets in ms; speedups are geometric means of the
per-query ratios.  `search` is `gpu - filter_gpu`.  The full report, generated
from the raw JSON, is `results/final/REPORT.md` (`bench/report_final.py`).

| panel | verified | filter median, hybrid -> final | filter | cgbuild | search | total |
|---|---|---|---|---|---|---|
| github query_4 | 20/20 | 3.617 -> 0.126 | 28.6x | 3.17x | 1.10x | 4.33x |
| github query_8 | 20/20 | 6.574 -> 0.171 | 38.4x | 3.62x | 1.08x | 2.76x |
| github query_12 | 3/3 | 8.579 -> 0.221 | 39.3x | 3.80x | 1.00x | 1.38x |
| dblp query_12 | 20/20 | 89.44 -> 0.280 | 303.7x | 2.25x | 1.04x | 12.28x |
| amazon query_12 | 20/20 | 77.08 -> 0.239 | 319.2x | 1.25x | 1.77x | 141.39x |
| gowalla query_8 | 10/10 | 39.72 -> 0.196 | 199.0x | 3.29x | 1.02x | 6.19x |
| wikitalk query_8 | 6/6 | 118.21 -> 0.234 | 530.8x | 10.36x | 1.08x | 30.06x |
| youtube query_8 | 5/6 | 148.29 -> 0.252 | 586.0x | 4.47x | 1.06x | 10.84x |
| patents query_12 | 3/3 | 1332.26 -> 0.781 | 1620.9x | 3.04x | 1.01x | 114.87x |

107 of 108 queries verified: identical counts and identical candidate sets
(`|C(u)|` per query vertex and the candidate-edge total).  No mismatch.

Element-by-element check of the device filter against the host filter
(`bench/check_filter.py`): 298 queries identical, 0 mismatches -- 278 with the
default build (58 of them on drugbank) and the 20 patents `query_12` queries
with the wide build.  Not covered: queries with more than 16 vertices, which
the engine rejects (`QVMAX`).

### The filter rewrite (2026-11-11)

The filter described above replaced the first device filter of this engine
(commit `c2d1fd7`: one bit per data vertex, atomic bitmap writes, a cub scan
for the compaction, candidate ids read back and re-uploaded).  Same panels,
previous build against this one, same protocol; report in
`results/final/filter_ab/REPORT.md`:

| panel | filter median, previous -> now | filter | cgbuild | search | total |
|---|---|---|---|---|---|
| github query_4 | 0.206 -> 0.126 | 1.64x | 1.67x | 0.95x | 1.11x |
| github query_8 | 0.249 -> 0.171 | 1.46x | 1.64x | 0.99x | 1.06x |
| github query_12 | 0.315 -> 0.226 | 1.44x | 1.56x | 1.00x | 1.01x |
| dblp query_12 | 0.423 -> 0.280 | 1.49x | 1.17x | 0.98x | 1.02x |
| amazon query_12 | 0.341 -> 0.240 | 1.40x | 0.68x | 0.97x | 1.15x |
| gowalla query_8 | 0.292 -> 0.198 | 1.48x | 1.73x | 0.96x | 1.07x |
| wikitalk query_8 | 0.350 -> 0.233 | 1.48x | 1.48x | 0.96x | 1.01x |
| youtube query_8 | 0.447 -> 0.255 | 1.67x | 1.65x | 0.98x | 1.11x |
| patents query_12 | 1.763 -> 0.785 | 2.32x | 1.26x | 0.98x | 1.23x |

Over the 107 verified queries: filter 1.52x (1.30x-2.40x, faster on every
query), cgbuild 1.30x, search 0.97x, total 1.08x.  Counts and candidate sets
identical on all 107.  What goes with those numbers:

- **The search bucket got about 3% slower, and the search code did not
  change.**  0.87x-1.04x per query; 28 queries are more than 5% slower, the
  five below 0.90x lose 0.05-0.19 ms each.  The loss is in the first
  frontier-dedup passes.  Two contributors were measured, each on one query:
  - cub's first use in the process.  The previous filter compacted with a cub
    scan and paid it inside `filter`; this filter does not use cub, so the
    first dedup pass pays it.  github `query_4/Q_5`: dedup 0.57 ms before,
    0.64 ms now, 0.59 ms when a cub scan is run at load (an experiment, not
    in the code).
  - the `cudaMalloc` of the radix-sort temp buffer inside a dedup pass takes
    longer.  gowalla `query_8/Q_2`, one level, same 168 kB request: 0.003 ms
    before, 0.09 ms now.  Why the allocator is slower was not investigated.

  Neither was changed: both fixes are in `dedup.cu` (warm up or preallocate at
  load) and would move cost out of `ALGO_MS` rather than remove it.

  The allocator half of this no longer applies: the temp buffer is now a
  sub-allocation of the pool reserved before the timers start (see "Device
  memory").  The numbers in this section and in the tables above were
  measured before that change.
- **`total` is not faster on every query.**  8 of the 107 are slower, seven of
  them by 3% or less; the worst is wikitalk `query_8/Q_0`, 2.14 -> 2.34 ms.
- **amazon's candidate-graph build got slower**, 0.019 -> 0.028 ms (median).
  The candidate sets there have 12 to 886 vertices in total; the cause was not
  investigated.
- **The index build** (outside `ALGO_MS`), `LOAD_MS index=` in ms:

  | github | dblp | amazon | gowalla | youtube | wikitalk | patents |
  |---|---|---|---|---|---|---|
  | 24 -> 32 | 89 -> 70 | 85 -> 69 | 78 -> 55 | 286 -> 178 | 492 -> 325 | 1700 -> 741 |

  It builds more than before (positions, two signature words) and is threaded
  from 2^20 adjacency entries up.  github is below that and got slower; see
  the note on the threshold in the index section.

### What the tables do not show

- **One query is unverified.**  youtube `query_8/Q_1` exceeds the 60 s limit in
  both engines, so nothing was compared on it.  (With today's default it
  finishes in 2.7 s, still without a reference count: see "The aggregated
  tail".)
- **The index build is outside these numbers** (see above), and it is not
  small: 32 ms on github, 70 ms on dblp, 178 ms on youtube, 0.74 s on patents
  (`LOAD_MS index=`), so the `filter` column is the per-query cost with the
  index in place, not the cost of the first query of a process.  What the
  first query sees is the whole-process wall time, which is also lower because
  the NLF hash maps are no longer built at load (one query, `/usr/bin/time`,
  single runs, not a benchmark):

  | dataset | hybrid wall, RSS | final wall, RSS |
  |---|---|---|
  | github | 0.55 s, 132 MB | 0.39 s, 124 MB |
  | dblp | 1.24 s, 258 MB | 0.71 s, 173 MB |
  | youtube | 3.27 s, 550 MB | 1.57 s, 304 MB |
  | patents | 22.2 s, 2.05 GB | 8.1 s, 0.99 GB |
- **The total speedup is as large as the filter's share was.**  Where the
  search dominates the gain is small: github query_12 1.38x, youtube
  `query_8/Q_3` 235 -> 76 ms with the search at 68.8 ms in both.
- **The filter is no longer the largest pre-search stage on the big graphs.**
  The host candidate-graph build takes 1.3 ms (median) on youtube and 5.4 ms on
  patents, against 0.25 and 0.78 ms for the filter.  Inside the filter the
  refinement is the largest stage (`-DFILTER_PROFILE=ON`, two runs each: 0.11-0.13
  of 0.21-0.23 ms on github `query_8/Q_0`, 0.52 of 0.74 ms on patents
  `query_12/Q_1`; the stage sum is higher than the normal build's `filter`).
- **Removing the edge step costs a little on some queries.**  `engine/hybrid`
  chose an edge step on 10 of the 40 github query_4/query_8 queries.  On those
  the search is 1.00x here (geomean), against 1.12x on the 30 queries whose
  plan did not change, and two of them are slower: `query_4/Q_19`
  0.588 -> 0.715 ms and `query_4/Q_4` 0.666 -> 0.753 ms.  Per-query table in
  the report.
- **No comparison with FSSM-64mem's filter**, for the reason given above.

Against gMatch on 15 queries (`results/final/gmatch_*.json`), same timing
standard, counts equal on all 15: 58.4x geomean, from 2.1x (dblp
`query_12/Q_3`, 374 -> 177 ms, search-bound) to 1755x (dblp `query_12/Q_5`).
gMatch's filter takes 3.9-9.8 ms on github, 74-96 ms on dblp and 77-80 ms on
amazon, against 0.12-0.35 ms here.
