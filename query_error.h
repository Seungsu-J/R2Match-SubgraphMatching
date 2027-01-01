#ifndef R2MATCH_QUERY_ERROR_H
#define R2MATCH_QUERY_ERROR_H

// A query this build cannot run: too many NLF entries for the filter, or a
// candidate set too large for the candidate-index type.  It is thrown before
// the query has allocated any device memory, so the driver can report it and,
// in a batch, go on to the next query.
//
// CUDA errors are not QueryErrors.  cudaCheck still ends the process.

#include <stdexcept>

struct QueryError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

#endif // R2MATCH_QUERY_ERROR_H
