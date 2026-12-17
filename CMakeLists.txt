cmake_minimum_required(VERSION 3.22)
if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "75" CACHE STRING "CUDA architectures")
endif()
project(ER LANGUAGES CUDA CXX)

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
option(WIDE_CANDIDATE "Use 32-bit candidate indices" OFF)
if (WIDE_CANDIDATE)
    add_compile_definitions(WIDE_CANDIDATE_SET)
endif()

add_library(graph_objects SHARED src/graph.cu src/graph.h)

add_library(er_objects SHARED
    src/candidate.cu
    src/candidate.h
    src/data_graph.cu
    src/data_graph.h
    src/filter.cu
    src/filter.h
    src/bfs_kernels.cu
    src/bfs.h
    src/suffix_dfs.cu
    src/suffix.h
    src/dfs_stk.h
    src/idle_queue.h
    src/dedup.cu
    src/dedup.h
    src/gpu_mem.h
    src/query_error.h
    src/frontier_order.cu
    src/frontier_order.h
)
if (DFS_PROFILE)
    target_compile_definitions(er_objects PRIVATE DFS_PROFILE)
endif()
if (FILTER_PROFILE)
    target_compile_definitions(er_objects PRIVATE FILTER_PROFILE)
endif()

set_target_properties(graph_objects er_objects PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON)

add_executable(ER src/main.cu src/bfs.h)
target_link_libraries(ER PRIVATE graph_objects er_objects)
