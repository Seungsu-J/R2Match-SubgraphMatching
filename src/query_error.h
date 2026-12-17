#ifndef ER_QUERY_ERROR_H
#define ER_QUERY_ERROR_H

// A recoverable query limit detected before allocating its device buffers.

#include <stdexcept>

struct QueryError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

#endif // ER_QUERY_ERROR_H
