#ifndef R2MATCH_FILTER_H
#define R2MATCH_FILTER_H

#include "data_graph.h"
#include "graph.h"
#include <vector>

// Candidate filtering: for every query vertex u, the sorted data vertices
// that can match it.  Both filters compute exactly the same sets:
//
//   1. label + neighbourhood-label-frequency (NLF): v is kept for u when
//      label(v) = label(u) and, for every label l, v has at least as many
//      neighbours labelled l as u has;
//   2. refinement: one pass over the query vertices in BFS order and one in
//      reverse, each removing the candidates v of u that have no neighbour
//      among the current candidates of some query neighbour of u.
//
// gpu_filter runs on the device against the DataGraph index (see filter.cu);
// cpu_filter is the original host implementation, kept as the reference
// (--cpu-filter) and needs the data graph loaded with its NLF tables.
//
// Both leave the result in the DataGraph workspace: offsets and candidate
// positions in D.h_out, candidate vertex ids on the device in D.d_ids.
//
// The timings are milliseconds of host wall clock.  device_ms covers the
// kernels, their synchronisation and the result readback; host_ms the
// query-side preparation.
struct FilterTiming {
  double host_ms = 0.0;
  double device_ms = 0.0;
};

FilterTiming gpu_filter(const Graph &Q, DataGraph &D);

FilterTiming cpu_filter(Graph &Q, Graph &G, DataGraph &D);

// Runs the host filter and compares its candidate sets, vertex by vertex, with
// the result currently in the DataGraph workspace (--check-filter).
bool filter_result_matches_host(Graph &Q, Graph &G, DataGraph &D);

// Loads the CUDA module that holds the filter kernels.  The first kernel
// launch of a process pays this one-time load (about 2 ms here); it is device
// setup, so it is done with the index build rather than inside the first
// query's filter.  The kernels themselves are not launched.
void gpu_filter_load();

#endif
