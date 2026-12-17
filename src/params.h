#pragma once

// Use the wide build when a query needs more than SHRT_MAX candidates for a vertex.
#ifndef WIDE_CANDIDATE_SET
#define SHORT_CANDIDATE_SET
#endif

#define SYMMETRY_BREAKING

#ifdef SHORT_CANDIDATE_SET
#define BITMAP_SET_INTERSECTION
#define CandLen_t short
#else
#define CandLen_t int
#endif

#define LOCAL_WORK_STEALING

#define UNROLL_MIN 4
#define UNROLL_MAX 32

#define QVMAX 16

#define maxBlocks 1024
#define threadsPerBlock 256
#define warpsPerBlock (threadsPerBlock / 32)
#define warpNum (maxBlocks * warpsPerBlock)

#define memPoolBlockSize                                                       \
  (32LL * QVMAX * sizeof(int))          // # of bytes within a block
#define memPoolBlockNum (1024LL * 64LL) // # of memory blocks within a mempool

#define FULL_MASK 0xffffffff
