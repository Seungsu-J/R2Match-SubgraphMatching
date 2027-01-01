cmake_minimum_required(VERSION 3.22)
if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures")
endif()
project(R2Match LANGUAGES CUDA CXX)

if (NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -pthread -march=native")

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Wno-deprecated-gpu-targets")

set(CMAKE_CUDA_RUNTIME_LIBRARY Static)

option(DFS_PROFILE "Per-level profiler for the DFS suffix (development build)" OFF)
option(FILTER_PROFILE "Per-stage timing of the GPU filter (development build)" OFF)
option(DFS_AGG_INDEX "Use packed candidate-index translations in DFS tail counts" ON)
if (DFS_AGG_INDEX)
    add_compile_definitions(DFS_AGG_INDEX)
endif()
# Candidate indices are 16-bit (short) by default; graphs whose candidate sets
# exceed SHRT_MAX (livejournal query_12) need 32-bit indices.
option(WIDE_CANDIDATE "Use 32-bit candidate indices" OFF)
if (WIDE_CANDIDATE)
    add_compile_definitions(WIDE_CANDIDATE_SET)
endif()

add_library(graph_objects SHARED graph.cu graph.h)

add_library(r2match_objects SHARED candidate.cu candidate.h data_graph.cu data_graph.h filter.cu filter.h bfs_kernels.cu bfs.h suffix_dfs.cu suffix.h dfs_stk.h idle_queue.h dedup.cu dedup.h enumeration.cu enumeration.h gpu_mem.h query_error.h frontier_order.cu frontier_order.h)
if (DFS_PROFILE)
    target_compile_definitions(r2match_objects PRIVATE DFS_PROFILE)
endif()
if (FILTER_PROFILE)
    target_compile_definitions(r2match_objects PRIVATE FILTER_PROFILE)
endif()

set_target_properties(graph_objects r2match_objects PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

add_executable(R2Match main.cu bfs.h)
target_link_libraries(R2Match PRIVATE graph_objects r2match_objects)
