#pragma once

#include <cstddef>
#include <cstdint>

namespace pow2
{

struct U128
{
  uint64_t lo;
  uint64_t hi;
};

inline uint64_t mask64(uint64_t logq)
{
  return logq == 64 ? ~0ULL : ((1ULL << logq) - 1);
}

inline uint64_t add64(uint64_t a, uint64_t b, uint64_t logq)
{
  return (a + b) & mask64(logq);
}

inline uint64_t sub64(uint64_t a, uint64_t b, uint64_t logq)
{
  return (a - b) & mask64(logq);
}

inline uint64_t neg64(uint64_t a, uint64_t logq)
{
  return (-a) & mask64(logq);
}

inline uint64_t mul64(uint64_t a, uint64_t b, uint64_t logq)
{
  return (a * b) & mask64(logq);
}

inline uint64_t shl64(uint64_t a, uint64_t shift, uint64_t logq)
{
  return (shift >= 64 ? 0ULL : (a << shift)) & mask64(logq);
}

inline U128 add128(U128 a, U128 b)
{
  U128 r;
  r.lo = a.lo + b.lo;
  r.hi = a.hi + b.hi + static_cast<uint64_t>(r.lo < a.lo);
  return r;
}

inline U128 sub128(U128 a, U128 b)
{
  U128 r;
  r.lo = a.lo - b.lo;
  r.hi = a.hi - b.hi - static_cast<uint64_t>(a.lo < b.lo);
  return r;
}

inline U128 neg128(U128 a)
{
  return sub128(U128{0, 0}, a);
}

inline U128 mul128(U128 a, U128 b)
{
  const __uint128_t p00 = static_cast<__uint128_t>(a.lo) * b.lo;
  const __uint128_t p01 = static_cast<__uint128_t>(a.lo) * b.hi;
  const __uint128_t p10 = static_cast<__uint128_t>(a.hi) * b.lo;
  U128 r;
  r.lo = static_cast<uint64_t>(p00);
  r.hi = static_cast<uint64_t>(p00 >> 64);
  r.hi += static_cast<uint64_t>(p01);
  r.hi += static_cast<uint64_t>(p10);
  return r;
}

inline U128 shl128(U128 a, uint64_t shift)
{
  if (shift >= 128) return U128{0, 0};
  if (shift == 0) return a;
  if (shift >= 64) return U128{0, a.lo << (shift - 64)};
  return U128{a.lo << shift, (a.hi << shift) | (a.lo >> (64 - shift))};
}

void vec_add64(uint64_t* out, const uint64_t* a, const uint64_t* b,
               std::size_t n, uint64_t logq = 64);
void vec_sub64(uint64_t* out, const uint64_t* a, const uint64_t* b,
               std::size_t n, uint64_t logq = 64);
void vec_neg64(uint64_t* out, const uint64_t* a, std::size_t n,
               uint64_t logq = 64);
void vec_mul64(uint64_t* out, const uint64_t* a, const uint64_t* b,
               std::size_t n, uint64_t logq = 64);
void vec_fma_scalar64(uint64_t* out, const uint64_t* a, uint64_t scalar,
                      const uint64_t* c, std::size_t n, uint64_t logq = 64);

void vec_add128(U128* out, const U128* a, const U128* b, std::size_t n);
void vec_sub128(U128* out, const U128* a, const U128* b, std::size_t n);
void vec_neg128(U128* out, const U128* a, std::size_t n);
void vec_mul128(U128* out, const U128* a, const U128* b, std::size_t n);
void vec_fma_scalar128(U128* out, const U128* a, U128 scalar,
                       const U128* c, std::size_t n);

}  // namespace pow2
