#include "pow2_arith.h"

#include <cassert>

namespace pow2
{

void vec_add64(uint64_t* out, const uint64_t* a, const uint64_t* b,
               std::size_t n, uint64_t logq)
{
  assert(logq > 0 && logq <= 64);
  const uint64_t mask = mask64(logq);
  for (std::size_t i = 0; i < n; ++i) out[i] = (a[i] + b[i]) & mask;
}

void vec_sub64(uint64_t* out, const uint64_t* a, const uint64_t* b,
               std::size_t n, uint64_t logq)
{
  const uint64_t mask = mask64(logq);
  for (std::size_t i = 0; i < n; ++i) out[i] = (a[i] - b[i]) & mask;
}

void vec_neg64(uint64_t* out, const uint64_t* a, std::size_t n, uint64_t logq)
{
  const uint64_t mask = mask64(logq);
  for (std::size_t i = 0; i < n; ++i) out[i] = (-a[i]) & mask;
}

void vec_mul64(uint64_t* out, const uint64_t* a, const uint64_t* b,
               std::size_t n, uint64_t logq)
{
  const uint64_t mask = mask64(logq);
  for (std::size_t i = 0; i < n; ++i) out[i] = (a[i] * b[i]) & mask;
}

void vec_fma_scalar64(uint64_t* out, const uint64_t* a, uint64_t scalar,
                      const uint64_t* c, std::size_t n, uint64_t logq)
{
  const uint64_t mask = mask64(logq);
  for (std::size_t i = 0; i < n; ++i) out[i] = (a[i] * scalar + c[i]) & mask;
}

void vec_add128(U128* out, const U128* a, const U128* b, std::size_t n)
{
  for (std::size_t i = 0; i < n; ++i) out[i] = add128(a[i], b[i]);
}

void vec_sub128(U128* out, const U128* a, const U128* b, std::size_t n)
{
  for (std::size_t i = 0; i < n; ++i) out[i] = sub128(a[i], b[i]);
}

void vec_neg128(U128* out, const U128* a, std::size_t n)
{
  for (std::size_t i = 0; i < n; ++i) out[i] = neg128(a[i]);
}

void vec_mul128(U128* out, const U128* a, const U128* b, std::size_t n)
{
  for (std::size_t i = 0; i < n; ++i) out[i] = mul128(a[i], b[i]);
}

void vec_fma_scalar128(U128* out, const U128* a, U128 scalar,
                       const U128* c, std::size_t n)
{
  for (std::size_t i = 0; i < n; ++i) out[i] = add128(mul128(a[i], scalar), c[i]);
}

}  // namespace pow2
