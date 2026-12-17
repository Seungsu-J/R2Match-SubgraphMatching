#ifndef ER_FILTER_H
#define ER_FILTER_H

#include "data_graph.h"
#include "graph.h"
#include <vector>

// Both filters return sorted candidates in the DataGraph workspace. The CPU
// filter requires NLF tables. Reported times are host-clock milliseconds, with
// device_ms including kernel completion and readback.
struct FilterTiming {
  double host_ms = 0.0;
  double device_ms = 0.0;
};

FilterTiming gpu_filter(const Graph &Q, DataGraph &D);

FilterTiming cpu_filter(Graph &Q, Graph &G, DataGraph &D);

bool filter_result_matches_host(Graph &Q, Graph &G, DataGraph &D);

// Load the filter's CUDA module before per-query timing starts.
void gpu_filter_load();

#endif
