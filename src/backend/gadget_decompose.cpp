#include "gadget_decompose.h"

#include <cassert>

#if defined(__GNUC__) || defined(__clang__)
#include <immintrin.h>
#endif

namespace pow2
{

void decompose_centered_128_low64_scalar_impl(uint64_t** out, const U128* in,
                                              std::size_t n, uint64_t L,
                                              uint64_t logB);

namespace
{

uint64_t low_mask(uint64_t bits)
{
  assert(bits > 0 && bits <= 64);
  return bits == 64 ? ~0ULL : ((1ULL << bits) - 1);
}

uint64_t arshift64(uint64_t x, uint64_t shift)
{
  if (shift == 0) return x;
  const uint64_t sign = x >> 63;
  if (shift >= 64) return sign ? ~0ULL : 0ULL;
  const uint64_t logical = x >> shift;
  return sign ? (logical | (~0ULL << (64 - shift))) : logical;
}

uint64_t round_shift_signed64(uint64_t x, uint64_t shift)
{
  assert(shift > 0 && shift < 64);
  const uint64_t sign_mask = 0ULL - (x >> 63);
  uint64_t abs_x = (x ^ sign_mask) - sign_mask;
  abs_x += 1ULL << (shift - 1);
  const uint64_t rounded = abs_x >> shift;
  return (rounded ^ sign_mask) - sign_mask;
}

uint64_t sign_extend64(uint64_t x, uint64_t bits)
{
  assert(bits > 0 && bits <= 64);
  if (bits == 64) return x;
  const uint64_t sign = 1ULL << (bits - 1);
  x &= low_mask(bits);
  return (x ^ sign) - sign;
}

U128 bit128(uint64_t bit)
{
  assert(bit < 128);
  return bit < 64 ? U128{1ULL << bit, 0} : U128{0, 1ULL << (bit - 64)};
}

bool negative128(U128 x)
{
  return (x.hi >> 63) != 0;
}

U128 lshr128(U128 x, uint64_t shift)
{
  if (shift == 0) return x;
  if (shift >= 128) return U128{0, 0};
  if (shift >= 64) return U128{x.hi >> (shift - 64), 0};
  return U128{(x.lo >> shift) | (x.hi << (64 - shift)), x.hi >> shift};
}

U128 arshift128(U128 x, uint64_t shift)
{
  if (shift == 0) return x;
  const bool neg = negative128(x);
  if (shift >= 128) return neg ? U128{~0ULL, ~0ULL} : U128{0, 0};
  if (shift >= 64) return U128{arshift64(x.hi, shift - 64), neg ? ~0ULL : 0};
  return U128{(x.lo >> shift) | (x.hi << (64 - shift)),
              arshift64(x.hi, shift)};
}

U128 round_shift_signed128(U128 x, uint64_t shift)
{
  assert(shift > 0 && shift < 128);
  const bool neg = negative128(x);
  U128 abs_x = neg ? neg128(x) : x;
  abs_x = add128(abs_x, bit128(shift - 1));
  U128 rounded = lshr128(abs_x, shift);
  return neg ? neg128(rounded) : rounded;
}

__int128 to_signed_int128(U128 x)
{
  const __int128 hi = static_cast<__int128>(static_cast<int64_t>(x.hi));
  return hi * (static_cast<__int128>(1) << 64) +
         static_cast<__int128>(x.lo);
}

#if defined(__GNUC__) || defined(__clang__)
bool cpu_supports_avx2()
{
#if defined(__x86_64__) || defined(__i386__)
  static bool inited = false;
  if (!inited)
  {
    __builtin_cpu_init();
    inited = true;
  }
  return __builtin_cpu_supports("avx2");
#else
  return false;
#endif
}

bool cpu_supports_avx512dq()
{
#if defined(__x86_64__) || defined(__i386__)
  static bool inited = false;
  if (!inited)
  {
    __builtin_cpu_init();
    inited = true;
  }
  return __builtin_cpu_supports("avx512f") &&
         __builtin_cpu_supports("avx512dq");
#else
  return false;
#endif
}

void decompose_centered_64_bits_scalar(uint64_t** out, const uint64_t* in,
                                       std::size_t n, uint64_t bits,
                                       uint64_t L, uint64_t logB);

__attribute__((target("avx2"))) void decompose_centered_64_avx2(
    uint64_t** out, const uint64_t* in, std::size_t n, uint64_t L,
    uint64_t logB, uint64_t ignore)
{
  const uint64_t digit_mask = low_mask(logB);
  const uint64_t neg_digit_add = logB == 64 ? 0ULL : (0ULL - (1ULL << logB));
  const uint64_t fill_mask = (~0ULL) << (64ULL - logB);

  const __m256i v_digit_mask =
      _mm256_set1_epi64x(static_cast<int64_t>(digit_mask));
  const __m256i v_neg_digit_add =
      _mm256_set1_epi64x(static_cast<int64_t>(neg_digit_add));
  const __m256i v_zero = _mm256_setzero_si256();
  const __m256i v_shift_base = _mm256_set1_epi64x(static_cast<int64_t>(logB));
  const __m256i v_shift_sign =
      _mm256_set1_epi64x(static_cast<int64_t>(logB - 1));
  const __m256i v_fill_mask =
      _mm256_set1_epi64x(static_cast<int64_t>(fill_mask));
  const __m256i v_shift_ignore =
      _mm256_set1_epi64x(static_cast<int64_t>(ignore));
  const __m256i v_round = _mm256_set1_epi64x(
      ignore == 0 ? 0 : static_cast<int64_t>(1ULL << (ignore - 1)));

  std::size_t i = 0;
  for (; i + 4 <= n; i += 4)
  {
    __m256i u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
    if (ignore > 0)
    {
      const __m256i sign = _mm256_cmpgt_epi64(v_zero, u);
      __m256i abs_u = _mm256_sub_epi64(_mm256_xor_si256(u, sign), sign);
      abs_u = _mm256_add_epi64(abs_u, v_round);
      __m256i rounded = _mm256_srlv_epi64(abs_u, v_shift_ignore);
      u = _mm256_sub_epi64(_mm256_xor_si256(rounded, sign), sign);
    }
    for (uint64_t j = 0; j + 1 < L; ++j)
    {
      const __m256i r = _mm256_and_si256(u, v_digit_mask);
      const __m256i neg = _mm256_srlv_epi64(r, v_shift_sign);
      const __m256i neg_mask = _mm256_sub_epi64(v_zero, neg);
      const __m256i digit =
          _mm256_add_epi64(r, _mm256_and_si256(neg_mask, v_neg_digit_add));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[j] + i), digit);

      const __m256i sign = _mm256_cmpgt_epi64(v_zero, u);
      const __m256i logical = _mm256_srlv_epi64(u, v_shift_base);
      const __m256i fill = _mm256_and_si256(sign, v_fill_mask);
      u = _mm256_add_epi64(_mm256_or_si256(logical, fill), neg);
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out[L - 1] + i), u);
  }

  if (i < n)
  {
    uint64_t* out_tail[64];
    assert(L <= 64);
    for (uint64_t j = 0; j < L; ++j) out_tail[j] = out[j] + i;
    decompose_centered_64_bits_scalar(out_tail, in + i, n - i, 64, L, logB);
  }
}

__attribute__((target("avx512f,avx512dq"))) void decompose_centered_64_avx512(
    uint64_t** out, const uint64_t* in, std::size_t n, uint64_t L,
    uint64_t logB, uint64_t ignore)
{
  const uint64_t digit_mask = low_mask(logB);
  const uint64_t neg_digit_add = logB == 64 ? 0ULL : (0ULL - (1ULL << logB));
  const uint64_t fill_mask = (~0ULL) << (64ULL - logB);

  const __m512i v_digit_mask =
      _mm512_set1_epi64(static_cast<int64_t>(digit_mask));
  const __m512i v_neg_digit_add =
      _mm512_set1_epi64(static_cast<int64_t>(neg_digit_add));
  const __m512i v_zero = _mm512_setzero_si512();
  const __m512i v_shift_base = _mm512_set1_epi64(static_cast<int64_t>(logB));
  const __m512i v_shift_sign =
      _mm512_set1_epi64(static_cast<int64_t>(logB - 1));
  const __m512i v_fill_mask =
      _mm512_set1_epi64(static_cast<int64_t>(fill_mask));
  const __m512i v_shift_ignore = _mm512_set1_epi64(static_cast<int64_t>(ignore));
  const __m512i v_round = _mm512_set1_epi64(
      ignore == 0 ? 0 : static_cast<int64_t>(1ULL << (ignore - 1)));

  std::size_t i = 0;
  for (; i + 8 <= n; i += 8)
  {
    __m512i u = _mm512_loadu_si512(reinterpret_cast<const void*>(in + i));
    if (ignore > 0)
    {
      const __mmask8 neg_u = _mm512_cmpgt_epi64_mask(v_zero, u);
      __m512i abs_u = u;
      abs_u = _mm512_mask_sub_epi64(abs_u, neg_u, v_zero, abs_u);
      abs_u = _mm512_add_epi64(abs_u, v_round);
      __m512i rounded = _mm512_srlv_epi64(abs_u, v_shift_ignore);
      u = _mm512_mask_sub_epi64(rounded, neg_u, v_zero, rounded);
    }
    for (uint64_t j = 0; j + 1 < L; ++j)
    {
      const __m512i r = _mm512_and_si512(u, v_digit_mask);
      const __m512i neg = _mm512_srlv_epi64(r, v_shift_sign);
      const __m512i neg_mask = _mm512_sub_epi64(v_zero, neg);
      const __m512i digit =
          _mm512_add_epi64(r, _mm512_and_si512(neg_mask, v_neg_digit_add));
      _mm512_storeu_si512(reinterpret_cast<void*>(out[j] + i), digit);

      const __mmask8 sign = _mm512_cmpgt_epi64_mask(v_zero, u);
      const __m512i logical = _mm512_srlv_epi64(u, v_shift_base);
      const __m512i fill = _mm512_maskz_mov_epi64(sign, v_fill_mask);
      u = _mm512_add_epi64(_mm512_or_si512(logical, fill), neg);
    }
    _mm512_storeu_si512(reinterpret_cast<void*>(out[L - 1] + i), u);
  }

  if (i < n)
  {
    uint64_t* out_tail[64];
    assert(L <= 64);
    for (uint64_t j = 0; j < L; ++j) out_tail[j] = out[j] + i;
    decompose_centered_64_bits_scalar(out_tail, in + i, n - i, 64, L, logB);
  }
}

__attribute__((target("avx512f,avx512dq"))) void
decompose_centered_128_low64_l3b24_avx512(uint64_t** out, const U128* in,
                                          std::size_t n)
{
  const __m512i v_zero = _mm512_setzero_si512();
  const __m512i v_one = _mm512_set1_epi64(1);
  const __m512i v_all_ones = _mm512_set1_epi64(static_cast<int64_t>(~0ULL));
  const __m512i v_round_lo =
      _mm512_set1_epi64(static_cast<int64_t>(1ULL << 55));
  const __m512i v_digit_mask = _mm512_set1_epi64(0xFFFFFF);
  const __m512i v_digit_sign = _mm512_set1_epi64(0x800000);
  const __m512i v_neg_digit_add =
      _mm512_set1_epi64(static_cast<int64_t>(0ULL - (1ULL << 24)));
  const __m512i v_gather_lo =
      _mm512_set_epi64(14, 12, 10, 8, 6, 4, 2, 0);
  const __m512i v_gather_hi =
      _mm512_set_epi64(15, 13, 11, 9, 7, 5, 3, 1);
  const int64_t* base = reinterpret_cast<const int64_t*>(in);

  std::size_t i = 0;
  for (; i + 8 <= n; i += 8)
  {
    const int64_t* p = base + 2 * i;
    __m512i lo = _mm512_i64gather_epi64(v_gather_lo, p, 8);
    __m512i hi = _mm512_i64gather_epi64(v_gather_hi, p, 8);

    const __mmask8 neg = _mm512_cmpgt_epi64_mask(v_zero, hi);
    const __m512i neg_lo = _mm512_sub_epi64(v_zero, lo);
    __m512i neg_hi = _mm512_xor_si512(hi, v_all_ones);
    const __mmask8 lo_zero = _mm512_cmpeq_epi64_mask(lo, v_zero);
    neg_hi = _mm512_mask_add_epi64(neg_hi, lo_zero, neg_hi, v_one);
    __m512i abs_lo = _mm512_mask_mov_epi64(lo, neg, neg_lo);
    __m512i abs_hi = _mm512_mask_mov_epi64(hi, neg, neg_hi);

    const __m512i rounded_abs_lo = _mm512_add_epi64(abs_lo, v_round_lo);
    const __mmask8 carry = _mm512_cmplt_epu64_mask(rounded_abs_lo, abs_lo);
    abs_hi = _mm512_mask_add_epi64(abs_hi, carry, abs_hi, v_one);

    lo = _mm512_or_si512(_mm512_srli_epi64(rounded_abs_lo, 56),
                         _mm512_slli_epi64(abs_hi, 8));
    hi = _mm512_srli_epi64(abs_hi, 56);

    const __m512i rneg_lo = _mm512_sub_epi64(v_zero, lo);
    __m512i rneg_hi = _mm512_xor_si512(hi, v_all_ones);
    const __mmask8 rlo_zero = _mm512_cmpeq_epi64_mask(lo, v_zero);
    rneg_hi = _mm512_mask_add_epi64(rneg_hi, rlo_zero, rneg_hi, v_one);
    lo = _mm512_mask_mov_epi64(lo, neg, rneg_lo);
    hi = _mm512_mask_mov_epi64(hi, neg, rneg_hi);

    __m512i r = _mm512_and_si512(lo, v_digit_mask);
    __mmask8 digit_neg =
        _mm512_cmpneq_epi64_mask(_mm512_and_si512(r, v_digit_sign), v_zero);
    __m512i digit =
        _mm512_mask_add_epi64(r, digit_neg, r, v_neg_digit_add);
    _mm512_storeu_si512(reinterpret_cast<void*>(out[0] + i), digit);

    lo = _mm512_or_si512(_mm512_srli_epi64(lo, 24),
                         _mm512_slli_epi64(hi, 40));
    hi = _mm512_srai_epi64(hi, 24);
    lo = _mm512_mask_add_epi64(lo, digit_neg, lo, v_one);
    const __mmask8 carry0 = _mm512_cmpeq_epi64_mask(lo, v_zero) & digit_neg;
    hi = _mm512_mask_add_epi64(hi, carry0, hi, v_one);

    r = _mm512_and_si512(lo, v_digit_mask);
    digit_neg =
        _mm512_cmpneq_epi64_mask(_mm512_and_si512(r, v_digit_sign), v_zero);
    digit = _mm512_mask_add_epi64(r, digit_neg, r, v_neg_digit_add);
    _mm512_storeu_si512(reinterpret_cast<void*>(out[1] + i), digit);

    lo = _mm512_or_si512(_mm512_srli_epi64(lo, 24),
                         _mm512_slli_epi64(hi, 40));
    hi = _mm512_srai_epi64(hi, 24);
    lo = _mm512_mask_add_epi64(lo, digit_neg, lo, v_one);
    const __mmask8 carry1 = _mm512_cmpeq_epi64_mask(lo, v_zero) & digit_neg;
    hi = _mm512_mask_add_epi64(hi, carry1, hi, v_one);
    _mm512_storeu_si512(reinterpret_cast<void*>(out[2] + i), lo);
  }

  if (i < n)
  {
    uint64_t* out_tail[3] = {out[0] + i, out[1] + i, out[2] + i};
    decompose_centered_128_low64_scalar_impl(out_tail, in + i, n - i, 3, 24);
  }
}
#endif

void decompose_centered_64_bits_scalar(uint64_t** out, const uint64_t* in,
                                       std::size_t n, uint64_t bits,
                                       uint64_t L, uint64_t logB)
{
  const uint64_t ignore = bits - L * logB;
  const uint64_t digit_mask = low_mask(logB);
  const uint64_t digit_sign_shift = logB - 1;
  const uint64_t neg_digit_add = logB == 64 ? 0ULL : (0ULL - (1ULL << logB));

  for (std::size_t i = 0; i < n; ++i)
  {
    uint64_t u = sign_extend64(in[i], bits);
    if (ignore > 0) u = round_shift_signed64(u, ignore);
    for (uint64_t j = 0; j + 1 < L; ++j)
    {
      const uint64_t r = u & digit_mask;
      const uint64_t neg = (r >> digit_sign_shift) & 1ULL;
      out[j][i] = r + ((0ULL - neg) & neg_digit_add);
      u = arshift64(u, logB) + neg;
    }
    out[L - 1][i] = u;
  }
}

}  // namespace

void decompose_centered_64(uint64_t** out, const uint64_t* in, std::size_t n,
                           uint64_t L, uint64_t logB)
{
  decompose_centered_64_bits(out, in, n, 64, L, logB);
}

void decompose_centered_64_bits(uint64_t** out, const uint64_t* in,
                                std::size_t n, uint64_t bits, uint64_t L,
                                uint64_t logB)
{
  assert(out != nullptr && in != nullptr);
  assert(bits > 0 && bits <= 64);
  assert(L > 0 && logB > 0 && logB <= bits);
  assert(L * logB <= bits);

#if defined(__GNUC__) || defined(__clang__)
  if (bits == 64 && logB < 64)
  {
    const uint64_t ignore = bits - L * logB;
    if (cpu_supports_avx512dq())
    {
      decompose_centered_64_avx512(out, in, n, L, logB, ignore);
      return;
    }
    if (cpu_supports_avx2())
    {
      decompose_centered_64_avx2(out, in, n, L, logB, ignore);
      return;
    }
  }
#endif

  decompose_centered_64_bits_scalar(out, in, n, bits, L, logB);
}

void decompose_centered_128(U128** out, const U128* in, std::size_t n,
                            uint64_t L, uint64_t logB)
{
  assert(out != nullptr && in != nullptr);
  assert(L > 0 && logB > 0 && logB <= 64);
  assert(L <= 128 / logB);
  const uint64_t ignore = 128 - L * logB;
  const uint64_t digit_mask = low_mask(logB);
  const uint64_t digit_sign_shift = logB - 1;
  const uint64_t neg_digit_add = logB == 64 ? 0ULL : (0ULL - (1ULL << logB));

  for (std::size_t i = 0; i < n; ++i)
  {
    U128 u = in[i];
    if (ignore > 0) u = round_shift_signed128(u, ignore);
    for (uint64_t j = 0; j + 1 < L; ++j)
    {
      const uint64_t r = u.lo & digit_mask;
      const uint64_t neg = (r >> digit_sign_shift) & 1ULL;
      out[j][i] = neg ? U128{r + neg_digit_add, ~0ULL} : U128{r, 0};
      u = arshift128(u, logB);
      if (neg) u = add128(u, U128{1, 0});
    }
    out[L - 1][i] = u;
  }
}

void decompose_centered_128_low64_scalar_impl(uint64_t** out, const U128* in,
                                              std::size_t n, uint64_t L,
                                              uint64_t logB)
{
  const uint64_t ignore = 128 - L * logB;
  const uint64_t digit_mask = low_mask(logB);
  const uint64_t digit_sign_shift = logB - 1;
  const uint64_t neg_digit_add = logB == 64 ? 0ULL : (0ULL - (1ULL << logB));

  for (std::size_t i = 0; i < n; ++i)
  {
    const U128 rounded =
        ignore > 0 ? round_shift_signed128(in[i], ignore) : in[i];
    __int128 u = to_signed_int128(rounded);
    for (uint64_t j = 0; j + 1 < L; ++j)
    {
      const uint64_t r = static_cast<uint64_t>(u) & digit_mask;
      const uint64_t neg = (r >> digit_sign_shift) & 1ULL;
      out[j][i] = r + ((0ULL - neg) & neg_digit_add);
      u >>= logB;
      u += static_cast<__int128>(neg);
    }
    out[L - 1][i] = static_cast<uint64_t>(u);
  }
}

void decompose_centered_128_low64(uint64_t** out, const U128* in,
                                  std::size_t n, uint64_t L, uint64_t logB)
{
  assert(out != nullptr && in != nullptr);
  assert(L > 0 && logB > 0 && logB <= 64);
  assert(L <= 128 / logB);

#if defined(__GNUC__) || defined(__clang__)
  if (L == 3 && logB == 24 && cpu_supports_avx512dq())
  {
    decompose_centered_128_low64_l3b24_avx512(out, in, n);
    return;
  }
#endif

  decompose_centered_128_low64_scalar_impl(out, in, n, L, logB);
}

std::vector<std::vector<uint64_t>> decompose_centered_64(const uint64_t* in,
                                                         std::size_t n,
                                                         uint64_t L,
                                                         uint64_t logB)
{
  std::vector<std::vector<uint64_t>> rows(L, std::vector<uint64_t>(n));
  std::vector<uint64_t*> ptrs(L);
  for (uint64_t i = 0; i < L; ++i) ptrs[i] = rows[i].data();
  decompose_centered_64(ptrs.data(), in, n, L, logB);
  return rows;
}

std::vector<std::vector<uint64_t>> decompose_centered_64_bits(
    const uint64_t* in, std::size_t n, uint64_t bits, uint64_t L,
    uint64_t logB)
{
  std::vector<std::vector<uint64_t>> rows(L, std::vector<uint64_t>(n));
  std::vector<uint64_t*> ptrs(L);
  for (uint64_t i = 0; i < L; ++i) ptrs[i] = rows[i].data();
  decompose_centered_64_bits(ptrs.data(), in, n, bits, L, logB);
  return rows;
}

}  // namespace pow2
