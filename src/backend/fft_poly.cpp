#include "fft_poly.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace
{

std::size_t next_pow2(std::size_t x)
{
  std::size_t p = 1;
  while (p < x) p <<= 1;
  return p;
}

uint64_t limb_bits(uint64_t x, uint64_t limb, uint64_t bits)
{
  assert(bits > 0 && bits <= 52);
  const uint64_t shift = bits * limb;
  if (shift >= 64) return 0;
  const uint64_t mask = (1ULL << bits) - 1;
  return (x >> shift) & mask;
}

uint64_t torus64_mod_from_rounded_double(double y, uint64_t output_shift)
{
  assert(output_shift < 64);
  if (y == 0.0) return 0;

  uint64_t bits = 0;
  static_assert(sizeof(bits) == sizeof(y), "unexpected double size");
  std::memcpy(&bits, &y, sizeof(bits));

  const uint64_t mantissa_mask = 0x000fffffffffffffULL;
  const uint64_t implicit_bit = 0x0010000000000000ULL;
  const uint64_t exponent_mask = 0x7ffULL;
  const uint64_t mantissa = (bits & mantissa_mask) | implicit_bit;
  const uint64_t exponent = (bits >> 52) & exponent_mask;

  if (exponent == 0) return 0;
  if (exponent == exponent_mask) return 0;

  // A double is mantissa * 2^(exponent - 1023 - 52).  Reducing modulo 2^64
  // makes shifts by 64 or more vanish.
  const int shift = static_cast<int>(exponent) - 1075 +
                    static_cast<int>(output_shift);
  uint64_t value = 0;
  if (shift >= 64)
    value = 0;
  else if (shift >= 0)
    value = mantissa << shift;
  else if (shift <= -64)
    value = 0;
  else
    value = mantissa >> (-shift);

  return (bits >> 63) ? uint64_t(0) - value : value;
}

uint64_t torus64_mod_from_double(double x, uint64_t output_shift = 0)
{
  assert(output_shift < 64);
  if (x == 0.0) return 0;

  // Fast path for the common case where the rounded coefficient fits in int64.
  // Casting through int64 is much cheaper than decoding the IEEE-754 exponent,
  // and the final unsigned shift still gives reduction modulo 2^64.
  if (x >= -0x1p63 && x < 0x1p63)
  {
    const double rounded = x + (x >= 0.0 ? 0.5 : -0.5);
    const int64_t v = static_cast<int64_t>(rounded);
    return static_cast<uint64_t>(v) << output_shift;
  }

  return torus64_mod_from_rounded_double(std::nearbyint(x), output_shift);
}

#if defined(__AVX512DQ__)
struct Torus64RoundToModAVX512Consts
{
  __m512d min_i64;
  __m512d max_i64;
  __m512d zero_pd;
  __m512d half;
  __m512d neg_half;
  __m512i zero;
  __m512i mantissa_mask;
  __m512i implicit_bit;
  __m512i exponent_mask;
  __m512i exponent_bias;
  __m512i sixty_four;
  __m512i shift_mask;
  __m512i shift_v;
};

inline Torus64RoundToModAVX512Consts make_torus64_round_to_mod_avx512_consts(
    uint64_t output_shift)
{
  assert(output_shift < 64);
  return Torus64RoundToModAVX512Consts{
      _mm512_set1_pd(-0x1p63),
      _mm512_set1_pd(0x1p63),
      _mm512_setzero_pd(),
      _mm512_set1_pd(0.5),
      _mm512_set1_pd(-0.5),
      _mm512_setzero_si512(),
      _mm512_set1_epi64(0x000fffffffffffffULL),
      _mm512_set1_epi64(0x0010000000000000ULL),
      _mm512_set1_epi64(0x7ffULL),
      _mm512_set1_epi64(1075LL - static_cast<long long>(output_shift)),
      _mm512_set1_epi64(64),
      _mm512_set1_epi64(63),
      _mm512_set1_epi64(static_cast<long long>(output_shift))};
}

inline __m512i torus64_round_to_mod_u64_avx512(
    __m512d x, const Torus64RoundToModAVX512Consts& c)
{
  const __mmask8 in_range =
      _mm512_cmp_pd_mask(x, c.min_i64, _CMP_GE_OQ) &
      _mm512_cmp_pd_mask(x, c.max_i64, _CMP_LT_OQ);

  __m512i in_range_value = c.zero;
  if (in_range != 0)
  {
    const __mmask8 neg = _mm512_cmp_pd_mask(x, c.zero_pd, _CMP_LT_OQ);
    const __m512d rounded = _mm512_add_pd(
        x, _mm512_mask_blend_pd(neg, c.half, c.neg_half));
    in_range_value = _mm512_cvttpd_epi64(rounded);
    in_range_value = _mm512_sllv_epi64(in_range_value, c.shift_v);
  }

  const __m512d rounded_nearest =
      _mm512_roundscale_pd(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512i bits = _mm512_castpd_si512(rounded_nearest);
  const __m512i exponent =
      _mm512_and_si512(_mm512_srli_epi64(bits, 52), c.exponent_mask);
  const __mmask8 finite_nonzero =
      _mm512_cmp_epi64_mask(exponent, c.zero, _MM_CMPINT_NE) &
      _mm512_cmp_epi64_mask(exponent, c.exponent_mask, _MM_CMPINT_NE);
  const __m512i mantissa =
      _mm512_or_si512(_mm512_and_si512(bits, c.mantissa_mask), c.implicit_bit);
  const __m512i shift = _mm512_sub_epi64(exponent, c.exponent_bias);

  const __mmask8 left_mask =
      finite_nonzero &
      _mm512_cmp_epi64_mask(shift, c.zero, _MM_CMPINT_GE) &
      _mm512_cmp_epi64_mask(shift, c.sixty_four, _MM_CMPINT_LT);
  const __mmask8 right_mask =
      finite_nonzero &
      _mm512_cmp_epi64_mask(shift, c.zero, _MM_CMPINT_LT) &
      _mm512_cmp_epi64_mask(shift, _mm512_sub_epi64(c.zero, c.sixty_four),
                            _MM_CMPINT_GT);

  __m512i value = c.zero;
  value = _mm512_mask_sllv_epi64(value, left_mask, mantissa, shift);
  const __m512i neg_shift =
      _mm512_and_si512(_mm512_sub_epi64(c.zero, shift), c.shift_mask);
  value = _mm512_mask_srlv_epi64(value, right_mask, mantissa, neg_shift);

  const __mmask8 neg_mask = _mm512_cmp_epi64_mask(bits, c.zero, _MM_CMPINT_LT);
  value = _mm512_mask_sub_epi64(value, neg_mask, c.zero, value);

  return _mm512_mask_blend_epi64(in_range, value, in_range_value);
}

struct RecoverPairModU64AVX512Consts
{
  __m512i idx_re;
  __m512i idx_im;
  __m512d scale;
  Torus64RoundToModAVX512Consts round_consts;
};

inline RecoverPairModU64AVX512Consts make_recover_pair_mod_u64_avx512_consts(
    double scale, uint64_t output_shift)
{
  return RecoverPairModU64AVX512Consts{
      _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14),
      _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15),
      _mm512_set1_pd(scale),
      make_torus64_round_to_mod_avx512_consts(output_shift)};
}

inline void recover_pair8_mod_u64_avx512(
    const fftw_complex* pair_time, std::size_t offset,
    const RecoverPairModU64AVX512Consts& c, __m512i& term0, __m512i& term1)
{
  const double* raw_ptr = reinterpret_cast<const double*>(pair_time + offset);
  const __m512d raw0 = _mm512_loadu_pd(raw_ptr);
  const __m512d raw1 = _mm512_loadu_pd(raw_ptr + 8);
  const __m512d re =
      _mm512_mul_pd(_mm512_permutex2var_pd(raw0, c.idx_re, raw1), c.scale);
  const __m512d im =
      _mm512_mul_pd(_mm512_permutex2var_pd(raw0, c.idx_im, raw1), c.scale);
  term0 = torus64_round_to_mod_u64_avx512(re, c.round_consts);
  term1 = torus64_round_to_mod_u64_avx512(im, c.round_consts);
}

inline void fill_signed_i64_as_double(double* out, const uint64_t* in,
                                      std::size_t n)
{
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8)
  {
    const __m512i x =
        _mm512_loadu_si512(reinterpret_cast<const void*>(in + i));
    _mm512_storeu_pd(out + i, _mm512_cvtepi64_pd(x));
  }
  for (; i < n; ++i) out[i] = static_cast<double>(static_cast<int64_t>(in[i]));
}

inline void fill_limb_bits_as_double(double* out, const uint64_t* in,
                                     std::size_t n, uint64_t limb,
                                     uint64_t bits)
{
  assert(bits > 0 && bits <= 52);
  const uint64_t shift = bits * limb;
  if (shift >= 64)
  {
    std::fill_n(out, n, 0.0);
    return;
  }

  const __m512i shift_v = _mm512_set1_epi64(static_cast<long long>(shift));
  const __m512i mask_v = _mm512_set1_epi64(
      static_cast<long long>((bits == 64) ? ~0ULL : ((1ULL << bits) - 1ULL)));

  std::size_t i = 0;
  for (; i + 8 <= n; i += 8)
  {
    const __m512i x =
        _mm512_loadu_si512(reinterpret_cast<const void*>(in + i));
    const __m512i limb_v = _mm512_and_si512(_mm512_srlv_epi64(x, shift_v),
                                            mask_v);
    _mm512_storeu_pd(out + i, _mm512_cvtepu64_pd(limb_v));
  }
  for (; i < n; ++i) out[i] = static_cast<double>(limb_bits(in[i], limb, bits));
}
#else
inline void fill_signed_i64_as_double(double* out, const uint64_t* in,
                                      std::size_t n)
{
  for (std::size_t i = 0; i < n; ++i)
    out[i] = static_cast<double>(static_cast<int64_t>(in[i]));
}

inline void fill_limb_bits_as_double(double* out, const uint64_t* in,
                                     std::size_t n, uint64_t limb,
                                     uint64_t bits)
{
  for (std::size_t i = 0; i < n; ++i)
    out[i] = static_cast<double>(limb_bits(in[i], limb, bits));
}
#endif

inline void fill_signed_i64_shifted_as_double(double* out, const uint64_t* in,
                                              std::size_t n,
                                              uint64_t right_shift)
{
  assert(right_shift < 64);
#if defined(__AVX512DQ__)
  const __m512i shift_v = _mm512_set1_epi64(static_cast<long long>(right_shift));
  std::size_t i = 0;
  for (; i + 8 <= n; i += 8)
  {
    const __m512i x =
        _mm512_loadu_si512(reinterpret_cast<const void*>(in + i));
    _mm512_storeu_pd(out + i, _mm512_cvtepi64_pd(_mm512_srav_epi64(x, shift_v)));
  }
  for (; i < n; ++i)
    out[i] = static_cast<double>(static_cast<int64_t>(in[i]) >> right_shift);
#else
  for (std::size_t i = 0; i < n; ++i)
    out[i] = static_cast<double>(static_cast<int64_t>(in[i]) >> right_shift);
#endif
}

#if defined(__AVX512DQ__)
bool recover_fast_round_enabled();
bool recover_skip_range_enabled();

struct RecoverPair8AVX512Consts
{
  __m512i idx_re;
  __m512i idx_im;
  __m512d scale;
  __m512d min_i64;
  __m512d max_i64;
  __m512d zero;
  __m512d half;
  __m512d neg_half;
  __m512i shifts;
  bool fast_round;
  bool skip_range;
};

struct RecoverPair4AVX512Consts
{
  __m512i idx_re;
  __m512i idx_im;
  __m512d scale;
  __m512d min_i64;
  __m512d max_i64;
  __m512d zero;
  __m512d half;
  __m512d neg_half;
  __m512i shifts;
  bool fast_round;
  bool skip_range;
};

inline RecoverPair8AVX512Consts make_recover_pair8_avx512_consts(
    double scale, uint64_t output_shift)
{
  return RecoverPair8AVX512Consts{
      _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14),
      _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15),
      _mm512_set1_pd(scale),
      _mm512_set1_pd(-0x1p63),
      _mm512_set1_pd(0x1p63),
      _mm512_setzero_pd(),
      _mm512_set1_pd(0.5),
      _mm512_set1_pd(-0.5),
      _mm512_set1_epi64(static_cast<long long>(output_shift)),
      recover_fast_round_enabled(),
      recover_skip_range_enabled()};
}

inline RecoverPair4AVX512Consts make_recover_pair4_avx512_consts(
    double scale, uint64_t output_shift)
{
  return RecoverPair4AVX512Consts{
      _mm512_setr_epi64(0, 2, 4, 6, 0, 0, 0, 0),
      _mm512_setr_epi64(1, 3, 5, 7, 0, 0, 0, 0),
      _mm512_set1_pd(scale),
      _mm512_set1_pd(-0x1p63),
      _mm512_set1_pd(0x1p63),
      _mm512_setzero_pd(),
      _mm512_set1_pd(0.5),
      _mm512_set1_pd(-0.5),
      _mm512_set1_epi64(static_cast<long long>(output_shift)),
      recover_fast_round_enabled(),
      recover_skip_range_enabled()};
}

template <bool kHasShift>
inline bool recover_pair8_avx512(const fftw_complex* pair_time,
                                 std::size_t offset,
                                 const RecoverPair8AVX512Consts& c,
                                 __m512i& term0, __m512i& term1)
{
  const double* raw_ptr = reinterpret_cast<const double*>(pair_time + offset);
  const __m512d raw0 = _mm512_loadu_pd(raw_ptr);
  const __m512d raw1 = _mm512_loadu_pd(raw_ptr + 8);
  __m512d re = _mm512_permutex2var_pd(raw0, c.idx_re, raw1);
  __m512d im = _mm512_permutex2var_pd(raw0, c.idx_im, raw1);
  re = _mm512_mul_pd(re, c.scale);
  im = _mm512_mul_pd(im, c.scale);

  if (!c.skip_range)
  {
    const __mmask8 valid_re =
        _mm512_cmp_pd_mask(re, c.min_i64, _CMP_GE_OQ) &
        _mm512_cmp_pd_mask(re, c.max_i64, _CMP_LT_OQ);
    const __mmask8 valid_im =
        _mm512_cmp_pd_mask(im, c.min_i64, _CMP_GE_OQ) &
        _mm512_cmp_pd_mask(im, c.max_i64, _CMP_LT_OQ);
    if (valid_re != 0xff || valid_im != 0xff) return false;
  }

  if (c.fast_round)
  {
    term0 = _mm512_cvt_roundpd_epi64(
        re, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    term1 = _mm512_cvt_roundpd_epi64(
        im, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  }
  else
  {
    const __mmask8 re_neg = _mm512_cmp_pd_mask(re, c.zero, _CMP_LT_OQ);
    const __mmask8 im_neg = _mm512_cmp_pd_mask(im, c.zero, _CMP_LT_OQ);
    re = _mm512_add_pd(re, _mm512_mask_blend_pd(re_neg, c.half, c.neg_half));
    im = _mm512_add_pd(im, _mm512_mask_blend_pd(im_neg, c.half, c.neg_half));
    term0 = _mm512_cvttpd_epi64(re);
    term1 = _mm512_cvttpd_epi64(im);
  }
  if constexpr (kHasShift)
  {
    term0 = _mm512_sllv_epi64(term0, c.shifts);
    term1 = _mm512_sllv_epi64(term1, c.shifts);
  }
  return true;
}

template <bool kHasShift>
inline bool recover_pair4_avx512(const fftw_complex* pair_time,
                                 std::size_t offset,
                                 const RecoverPair4AVX512Consts& c,
                                 __m256i& term0, __m256i& term1)
{
  const __m512d raw =
      _mm512_loadu_pd(reinterpret_cast<const double*>(pair_time + offset));
  __m512d re = _mm512_permutexvar_pd(c.idx_re, raw);
  __m512d im = _mm512_permutexvar_pd(c.idx_im, raw);
  re = _mm512_mul_pd(re, c.scale);
  im = _mm512_mul_pd(im, c.scale);

  if (!c.skip_range)
  {
    const __mmask8 valid_re =
        _mm512_cmp_pd_mask(re, c.min_i64, _CMP_GE_OQ) &
        _mm512_cmp_pd_mask(re, c.max_i64, _CMP_LT_OQ);
    const __mmask8 valid_im =
        _mm512_cmp_pd_mask(im, c.min_i64, _CMP_GE_OQ) &
        _mm512_cmp_pd_mask(im, c.max_i64, _CMP_LT_OQ);
    if (((valid_re & 0x0f) != 0x0f) || ((valid_im & 0x0f) != 0x0f))
      return false;
  }

  __m512i re_i;
  __m512i im_i;
  if (c.fast_round)
  {
    re_i = _mm512_cvt_roundpd_epi64(
        re, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    im_i = _mm512_cvt_roundpd_epi64(
        im, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  }
  else
  {
    const __mmask8 re_neg = _mm512_cmp_pd_mask(re, c.zero, _CMP_LT_OQ);
    const __mmask8 im_neg = _mm512_cmp_pd_mask(im, c.zero, _CMP_LT_OQ);
    re = _mm512_add_pd(re, _mm512_mask_blend_pd(re_neg, c.half, c.neg_half));
    im = _mm512_add_pd(im, _mm512_mask_blend_pd(im_neg, c.half, c.neg_half));
    re_i = _mm512_cvttpd_epi64(re);
    im_i = _mm512_cvttpd_epi64(im);
  }
  if constexpr (kHasShift)
  {
    re_i = _mm512_sllv_epi64(re_i, c.shifts);
    im_i = _mm512_sllv_epi64(im_i, c.shifts);
  }
  term0 = _mm512_castsi512_si256(re_i);
  term1 = _mm512_castsi512_si256(im_i);
  return true;
}
#endif

#if defined(__AVX512DQ__) && defined(__AVX512VL__)
struct RecoverPair4AVX2Consts
{
  __m256i idx_re;
  __m256i idx_im;
  __m256d scale;
  __m256d min_i64;
  __m256d max_i64;
  __m256d zero;
  __m256d half;
  __m256d neg_half;
  __m256i shifts;
  bool skip_range;
};

inline RecoverPair4AVX2Consts make_recover_pair4_avx2_consts(
    double scale, uint64_t output_shift)
{
  return RecoverPair4AVX2Consts{
      _mm256_setr_epi64x(0, 2, 4, 6),
      _mm256_setr_epi64x(1, 3, 5, 7),
      _mm256_set1_pd(scale),
      _mm256_set1_pd(-0x1p63),
      _mm256_set1_pd(0x1p63),
      _mm256_setzero_pd(),
      _mm256_set1_pd(0.5),
      _mm256_set1_pd(-0.5),
      _mm256_set1_epi64x(static_cast<long long>(output_shift)),
      recover_skip_range_enabled()};
}

template <bool kHasShift>
inline bool recover_pair4_avx2(const fftw_complex* pair_time,
                               std::size_t offset,
                               const RecoverPair4AVX2Consts& c,
                               __m256i& term0, __m256i& term1)
{
  const double* raw_ptr = reinterpret_cast<const double*>(pair_time + offset);
  const __m256d raw0 = _mm256_loadu_pd(raw_ptr);
  const __m256d raw1 = _mm256_loadu_pd(raw_ptr + 4);
  __m256d re = _mm256_permutex2var_pd(raw0, c.idx_re, raw1);
  __m256d im = _mm256_permutex2var_pd(raw0, c.idx_im, raw1);
  re = _mm256_mul_pd(re, c.scale);
  im = _mm256_mul_pd(im, c.scale);

  if (!c.skip_range)
  {
    const int valid_re =
        _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(re, c.min_i64, _CMP_GE_OQ),
                                         _mm256_cmp_pd(re, c.max_i64, _CMP_LT_OQ)));
    const int valid_im =
        _mm256_movemask_pd(_mm256_and_pd(_mm256_cmp_pd(im, c.min_i64, _CMP_GE_OQ),
                                         _mm256_cmp_pd(im, c.max_i64, _CMP_LT_OQ)));
    if (valid_re != 0x0f || valid_im != 0x0f) return false;
  }

  re = _mm256_add_pd(
      re, _mm256_blendv_pd(c.half, c.neg_half,
                           _mm256_cmp_pd(re, c.zero, _CMP_LT_OQ)));
  im = _mm256_add_pd(
      im, _mm256_blendv_pd(c.half, c.neg_half,
                           _mm256_cmp_pd(im, c.zero, _CMP_LT_OQ)));

  term0 = _mm256_cvttpd_epi64(re);
  term1 = _mm256_cvttpd_epi64(im);
  if constexpr (kHasShift)
  {
    term0 = _mm256_sllv_epi64(term0, c.shifts);
    term1 = _mm256_sllv_epi64(term1, c.shifts);
  }
  return true;
}
#endif

#if defined(__AVX512DQ__)
template <bool kHasShift, bool kAdd>
inline void recover_pair8_block_or_scalar_avx512(
    uint64_t* out0, uint64_t* out1, const fftw_complex* pair_time,
    std::size_t offset, std::size_t dst_idx,
    const RecoverPair8AVX512Consts& recover8_consts, double scale,
    uint64_t shift)
{
  __m512i term0;
  __m512i term1;
  if (recover_pair8_avx512<kHasShift>(pair_time, offset, recover8_consts, term0,
                                      term1))
  {
    const __m512i out0_v =
        _mm512_loadu_si512(reinterpret_cast<const void*>(out0 + dst_idx));
    const __m512i out1_v =
        _mm512_loadu_si512(reinterpret_cast<const void*>(out1 + dst_idx));
    if constexpr (kAdd)
    {
      _mm512_storeu_si512(reinterpret_cast<void*>(out0 + dst_idx),
                          _mm512_add_epi64(out0_v, term0));
      _mm512_storeu_si512(reinterpret_cast<void*>(out1 + dst_idx),
                          _mm512_add_epi64(out1_v, term1));
    }
    else
    {
      _mm512_storeu_si512(reinterpret_cast<void*>(out0 + dst_idx),
                          _mm512_sub_epi64(out0_v, term0));
      _mm512_storeu_si512(reinterpret_cast<void*>(out1 + dst_idx),
                          _mm512_sub_epi64(out1_v, term1));
    }
    return;
  }

  for (std::size_t lane = 0; lane < 8; ++lane)
  {
    const std::size_t k = offset + lane;
    const int64_t coeff0 =
        static_cast<int64_t>(std::llround(pair_time[k][0] * scale));
    const int64_t coeff1 =
        static_cast<int64_t>(std::llround(pair_time[k][1] * scale));
    const uint64_t term0_u = static_cast<uint64_t>(coeff0) << shift;
    const uint64_t term1_u = static_cast<uint64_t>(coeff1) << shift;
    if constexpr (kAdd)
    {
      out0[dst_idx + lane] += term0_u;
      out1[dst_idx + lane] += term1_u;
    }
    else
    {
      out0[dst_idx + lane] -= term0_u;
      out1[dst_idx + lane] -= term1_u;
    }
  }
}
#endif

#if defined(__AVX512F__)
inline __m512d complex_mul_4_avx512(__m512d lhs, __m512d rhs)
{
  const __m512d lhs_re = _mm512_movedup_pd(lhs);
  const __m512d lhs_im = _mm512_shuffle_pd(lhs, lhs, 0xff);
  const __m512d rhs_swap = _mm512_shuffle_pd(rhs, rhs, 0x55);
  return _mm512_fmaddsub_pd(lhs_re, rhs, _mm512_mul_pd(lhs_im, rhs_swap));
}
#endif
#if defined(__AVX2__)
inline __m256d complex_mul_2_avx2(__m256d lhs, __m256d rhs)
{
  const __m256d lhs_re = _mm256_permute_pd(lhs, 0x0);
  const __m256d lhs_im = _mm256_permute_pd(lhs, 0xf);
  const __m256d rhs_swap = _mm256_permute_pd(rhs, 0x5);
  return _mm256_fmaddsub_pd(lhs_re, rhs, _mm256_mul_pd(lhs_im, rhs_swap));
}
#endif

bool simd_pointwise_enabled()
{
  static const bool enabled = [] {
    const char* env = std::getenv("FFT64_SIMD_POINTWISE");
    if (env != nullptr) return env[0] != '0';
#if defined(__AVX512F__)
    return true;
#elif defined(__AVX2__)
    return true;
#else
    return false;
#endif
  }();
  return enabled;
}

[[maybe_unused]] bool recover_fast_round_enabled()
{
  static const bool enabled = [] {
    const char* env = std::getenv("FFT64_RECOVER_FAST_ROUND");
    return env != nullptr && env[0] == '1';
  }();
  return enabled;
}

[[maybe_unused]] bool recover_skip_range_enabled()
{
  static const bool enabled = [] {
    const char* env = std::getenv("FFT64_RECOVER_SKIP_RANGE");
    return env != nullptr && env[0] == '1';
  }();
  return enabled;
}

[[maybe_unused]] bool force_avx2_enabled()
{
  static const bool enabled = [] {
    const char* env = std::getenv("FFT64_FORCE_AVX2");
    return env != nullptr && env[0] == '1';
  }();
  return enabled;
}

inline void pack_pair_inverse_freq(fftw_complex* pair_freq,
                                   const fftw_complex* f0,
                                   const fftw_complex* f1,
                                   std::size_t fft_size,
                                   std::size_t freq_size)
{
  {
    const double ar = f0[0][0], ai = f0[0][1];
    const double br = f1[0][0], bi = f1[0][1];
    pair_freq[0][0] = ar - bi;
    pair_freq[0][1] = ai + br;
  }

  for (std::size_t k = 1; k + 1 < freq_size; ++k)
  {
    const double ar = f0[k][0], ai = f0[k][1];
    const double br = f1[k][0], bi = f1[k][1];
    pair_freq[k][0] = ar - bi;
    pair_freq[k][1] = ai + br;

    const std::size_t dst = fft_size - k;
    pair_freq[dst][0] = ar + bi;
    pair_freq[dst][1] = -ai + br;
  }

  {
    const std::size_t k = freq_size - 1;
    const double ar = f0[k][0], ai = f0[k][1];
    const double br = f1[k][0], bi = f1[k][1];
    pair_freq[k][0] = ar - bi;
    pair_freq[k][1] = ai + br;
  }
}

}  // namespace

FFTPolyMultiplier::~FFTPolyMultiplier()
{
  destroy();
}

void FFTPolyMultiplier::destroy()
{
  if (plan_a_) fftw_destroy_plan(plan_a_);
  if (plan_b_) fftw_destroy_plan(plan_b_);
  if (plan_inv_) fftw_destroy_plan(plan_inv_);
  if (plan_inv_pair_) fftw_destroy_plan(plan_inv_pair_);
  if (a_time_) fftw_free(a_time_);
  if (b_time_) fftw_free(b_time_);
  if (c_time_) fftw_free(c_time_);
  if (a_freq_) fftw_free(a_freq_);
  if (b_freq_) fftw_free(b_freq_);
  if (c_freq_) fftw_free(c_freq_);
  if (pair_freq_) fftw_free(pair_freq_);
  if (pair_time_) fftw_free(pair_time_);

  plan_a_ = nullptr;
  plan_b_ = nullptr;
  plan_inv_ = nullptr;
  plan_inv_pair_ = nullptr;
  a_time_ = nullptr;
  b_time_ = nullptr;
  c_time_ = nullptr;
  a_freq_ = nullptr;
  b_freq_ = nullptr;
  c_freq_ = nullptr;
  pair_freq_ = nullptr;
  pair_time_ = nullptr;
  n_ = 0;
  fft_size_ = 0;
  freq_size_ = 0;
}

void FFTPolyMultiplier::ensure(std::size_t n)
{
  if (n_ == n) return;
  destroy();
  assert(n > 0);
  n_ = n;
  fft_size_ = next_pow2(2 * n - 1);
  freq_size_ = fft_size_ / 2 + 1;

  a_time_ = static_cast<double*>(fftw_malloc(sizeof(double) * fft_size_));
  b_time_ = static_cast<double*>(fftw_malloc(sizeof(double) * fft_size_));
  c_time_ = static_cast<double*>(fftw_malloc(sizeof(double) * fft_size_));
  a_freq_ = static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * freq_size_));
  b_freq_ = static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * freq_size_));
  c_freq_ = static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * freq_size_));
  pair_freq_ = static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * fft_size_));
  pair_time_ = static_cast<fftw_complex*>(fftw_malloc(sizeof(fftw_complex) * fft_size_));
  assert(a_time_ && b_time_ && c_time_ && a_freq_ && b_freq_ && c_freq_ &&
         pair_freq_ && pair_time_);

  const unsigned flags =
      (std::getenv("FFT64_FFTW_ESTIMATE") != nullptr) ? FFTW_ESTIMATE
                                                       : FFTW_MEASURE;
  plan_a_ = fftw_plan_dft_r2c_1d(static_cast<int>(fft_size_), a_time_, a_freq_,
                                 flags);
  plan_b_ = fftw_plan_dft_r2c_1d(static_cast<int>(fft_size_), b_time_, b_freq_,
                                 flags);
  plan_inv_ = fftw_plan_dft_c2r_1d(static_cast<int>(fft_size_), c_freq_, c_time_,
                                   flags);
  plan_inv_pair_ = fftw_plan_dft_1d(static_cast<int>(fft_size_), pair_freq_,
                                    pair_time_, FFTW_BACKWARD, flags);
  assert(plan_a_ && plan_b_ && plan_inv_ && plan_inv_pair_);

  std::fill_n(a_time_, fft_size_, 0.0);
  std::fill_n(b_time_, fft_size_, 0.0);
  std::fill_n(c_time_, fft_size_, 0.0);
  std::memset(pair_freq_, 0, sizeof(fftw_complex) * fft_size_);
  std::memset(pair_time_, 0, sizeof(fftw_complex) * fft_size_);
}

void FFTPolyMultiplier::run_limb_conv(std::vector<uint64_t>& acc, const uint64_t* a,
                                      const uint64_t* b, uint64_t limb_a,
                                      uint64_t limb_b, RingType ring)
{
  fill_limb_bits_as_double(a_time_, a, n_, limb_a, 16);
  fill_limb_bits_as_double(b_time_, b, n_, limb_b, 16);

  fftw_execute(plan_a_);
  fftw_execute(plan_b_);
  for (std::size_t i = 0; i < freq_size_; ++i)
  {
    const double ar = a_freq_[i][0], ai = a_freq_[i][1];
    const double br = b_freq_[i][0], bi = b_freq_[i][1];
    c_freq_[i][0] = ar * br - ai * bi;
    c_freq_[i][1] = ar * bi + ai * br;
  }
  fftw_execute(plan_inv_);

  const uint64_t shift = 16 * (limb_a + limb_b);
  assert(shift < 64);
  const double scale = 1.0 / static_cast<double>(fft_size_);
  for (std::size_t k = 0; k < 2 * n_ - 1; ++k)
  {
    const uint64_t coeff = static_cast<uint64_t>(std::llround(c_time_[k] * scale));
    const uint64_t term = coeff << shift;
    if (k < n_)
    {
      acc[k] += term;
    }
    else
    {
      const std::size_t idx = k - n_;
      if (ring == RingType::Cyclic)
        acc[idx] += term;
      else
        acc[idx] -= term;
    }
  }
}

void FFTPolyMultiplier::run_signed_digit_limb_conv(std::vector<uint64_t>& acc,
                                                   const uint64_t* digit,
                                                   const uint64_t* b,
                                                   uint64_t limb_b,
                                                   RingType ring)
{
  fill_signed_i64_as_double(a_time_, digit, n_);

  fftw_execute(plan_a_);
  run_signed_digit_limb_conv_with_cached_digit(acc, b, limb_b, ring);
}

void FFTPolyMultiplier::run_signed_digit_limb_conv_with_cached_digit(
    std::vector<uint64_t>& acc, const uint64_t* b, uint64_t limb_b,
    RingType ring)
{
  fill_limb_bits_as_double(b_time_, b, n_, limb_b, 13);

  fftw_execute(plan_b_);
  for (std::size_t i = 0; i < freq_size_; ++i)
  {
    const double ar = a_freq_[i][0], ai = a_freq_[i][1];
    const double br = b_freq_[i][0], bi = b_freq_[i][1];
    c_freq_[i][0] = ar * br - ai * bi;
    c_freq_[i][1] = ar * bi + ai * br;
  }
  fftw_execute(plan_inv_);

  const uint64_t shift = 13 * limb_b;
  assert(shift < 64);
  const double scale = 1.0 / static_cast<double>(fft_size_);
  for (std::size_t k = 0; k < 2 * n_ - 1; ++k)
  {
    const int64_t coeff = static_cast<int64_t>(std::llround(c_time_[k] * scale));
    const uint64_t term = static_cast<uint64_t>(coeff) << shift;
    if (k < n_)
    {
      acc[k] += term;
    }
    else
    {
      const std::size_t idx = k - n_;
      if (ring == RingType::Cyclic)
        acc[idx] += term;
      else
        acc[idx] -= term;
    }
  }
}

void FFTPolyMultiplier::mul_mod_2_64(uint64_t* out, const uint64_t* a,
                                     const uint64_t* b, RingType ring)
{
  assert(out != nullptr && a != nullptr && b != nullptr);
  assert(n_ > 0);
  std::vector<uint64_t> acc(n_, 0);
  for (uint64_t la = 0; la < 4; ++la)
  {
    for (uint64_t lb = 0; lb + la < 4; ++lb)
      run_limb_conv(acc, a, b, la, lb, ring);
  }
  std::memcpy(out, acc.data(), sizeof(uint64_t) * n_);
}

void FFTPolyMultiplier::mul_signed_digit_mod_2_64(uint64_t* out,
                                                  const uint64_t* digit,
                                                  const uint64_t* b,
                                                  RingType ring)
{
  assert(out != nullptr && digit != nullptr && b != nullptr);
  assert(n_ > 0);
  std::vector<uint64_t> acc(n_, 0);
  for (uint64_t lb = 0; lb < 5; ++lb)
    run_signed_digit_limb_conv(acc, digit, b, lb, ring);
  std::memcpy(out, acc.data(), sizeof(uint64_t) * n_);
}

void FFTPolyMultiplier::mul_signed_digit_pair_mod_2_64(uint64_t* out0,
                                                       uint64_t* out1,
                                                       const uint64_t* digit,
                                                       const uint64_t* b0,
                                                       const uint64_t* b1,
                                                       RingType ring)
{
  assert(out0 != nullptr && out1 != nullptr && digit != nullptr && b0 != nullptr &&
         b1 != nullptr);
  assert(n_ > 0);
  fill_signed_i64_as_double(a_time_, digit, n_);
  fftw_execute(plan_a_);

  std::vector<uint64_t> acc0(n_, 0), acc1(n_, 0);
  for (uint64_t lb = 0; lb < 5; ++lb)
    run_signed_digit_limb_conv_with_cached_digit(acc0, b0, lb, ring);
  for (uint64_t lb = 0; lb < 5; ++lb)
    run_signed_digit_limb_conv_with_cached_digit(acc1, b1, lb, ring);
  std::memcpy(out0, acc0.data(), sizeof(uint64_t) * n_);
  std::memcpy(out1, acc1.data(), sizeof(uint64_t) * n_);
}

void FFTPolyMultiplier::forward_signed_poly(double* freq_interleaved,
                                            const uint64_t* digit)
{
  assert(freq_interleaved != nullptr && digit != nullptr);
  assert(n_ > 0);
  fill_signed_i64_as_double(a_time_, digit, n_);
  fftw_execute(plan_a_);
  std::memcpy(freq_interleaved, a_freq_, sizeof(fftw_complex) * freq_size_);
}

void FFTPolyMultiplier::forward_signed_poly_low64_strided(
    double* freq_interleaved, const void* digit, std::size_t stride)
{
  assert(freq_interleaved != nullptr && digit != nullptr);
  assert(stride >= sizeof(uint64_t));
  assert(n_ > 0);
  const unsigned char* p = static_cast<const unsigned char*>(digit);
  for (std::size_t i = 0; i < n_; ++i)
  {
    uint64_t x = 0;
    std::memcpy(&x, p + i * stride, sizeof(x));
    a_time_[i] = static_cast<double>(static_cast<int64_t>(x));
  }
  std::fill(a_time_ + n_, a_time_ + fft_size_, 0.0);
  fftw_execute(plan_a_);
  std::memcpy(freq_interleaved, a_freq_, sizeof(fftw_complex) * freq_size_);
}

void FFTPolyMultiplier::forward_signed_poly_shifted(double* freq_interleaved,
                                                    const uint64_t* poly,
                                                    uint64_t right_shift)
{
  assert(freq_interleaved != nullptr && poly != nullptr);
  assert(n_ > 0);
  assert(right_shift < 64);
  fill_signed_i64_shifted_as_double(a_time_, poly, n_, right_shift);
  fftw_execute(plan_a_);
  std::memcpy(freq_interleaved, a_freq_, sizeof(fftw_complex) * freq_size_);
}

void FFTPolyMultiplier::forward_limb13(double* freq_interleaved,
                                       const uint64_t* poly, uint64_t limb)
{
  assert(freq_interleaved != nullptr && poly != nullptr);
  assert(n_ > 0);
  assert(limb < 5);
  fill_limb_bits_as_double(b_time_, poly, n_, limb, 13);
  fftw_execute(plan_b_);
  std::memcpy(freq_interleaved, b_freq_, sizeof(fftw_complex) * freq_size_);
}

void FFTPolyMultiplier::forward_limb_bits(double* freq_interleaved,
                                          const uint64_t* poly, uint64_t limb,
                                          uint64_t limb_bits_)
{
  assert(freq_interleaved != nullptr && poly != nullptr);
  assert(n_ > 0);
  assert(limb_bits_ > 0 && limb_bits_ <= 52);
  fill_limb_bits_as_double(b_time_, poly, n_, limb, limb_bits_);
  fftw_execute(plan_b_);
  std::memcpy(freq_interleaved, b_freq_, sizeof(fftw_complex) * freq_size_);
}

void FFTPolyMultiplier::forward_unsigned_poly_bits(double* freq_interleaved,
                                                   const uint64_t* coeffs,
                                                   uint64_t coeff_bits)
{
  assert(freq_interleaved != nullptr && coeffs != nullptr);
  assert(n_ > 0);
  assert(coeff_bits > 0 && coeff_bits <= 52);
#if defined(__AVX512DQ__)
  {
    std::size_t i = 0;
    for (; i + 8 <= n_; i += 8)
    {
      const __m512i x =
          _mm512_loadu_si512(reinterpret_cast<const void*>(coeffs + i));
      _mm512_storeu_pd(b_time_ + i, _mm512_cvtepu64_pd(x));
    }
    for (; i < n_; ++i) b_time_[i] = static_cast<double>(coeffs[i]);
  }
#else
  for (std::size_t i = 0; i < n_; ++i) b_time_[i] = static_cast<double>(coeffs[i]);
#endif
  fftw_execute(plan_b_);
  std::memcpy(freq_interleaved, b_freq_, sizeof(fftw_complex) * freq_size_);
}

void FFTPolyMultiplier::inverse_fold_add(uint64_t* out,
                                         const double* freq_interleaved,
                                         uint64_t shift, RingType ring)
{
  assert(out != nullptr && freq_interleaved != nullptr);
  assert(n_ > 0);
  assert(shift < 64);
  std::memcpy(c_freq_, freq_interleaved, sizeof(fftw_complex) * freq_size_);
  fftw_execute(plan_inv_);

  const double scale = 1.0 / static_cast<double>(fft_size_);
  for (std::size_t k = 0; k < 2 * n_ - 1; ++k)
  {
    const int64_t coeff = static_cast<int64_t>(std::llround(c_time_[k] * scale));
    const uint64_t term = static_cast<uint64_t>(coeff) << shift;
    if (k < n_)
    {
      out[k] += term;
    }
    else
    {
      const std::size_t idx = k - n_;
      if (ring == RingType::Cyclic)
        out[idx] += term;
      else
        out[idx] -= term;
    }
  }
}

void FFTPolyMultiplier::inverse_fold_add_pair(uint64_t* out0, uint64_t* out1,
                                              const double* freq0_interleaved,
                                              const double* freq1_interleaved,
                                              uint64_t shift, RingType ring)
{
  assert(out0 != nullptr && out1 != nullptr);
  assert(freq0_interleaved != nullptr && freq1_interleaved != nullptr);
  assert(n_ > 0);
  assert(shift < 64);

  const fftw_complex* f0 =
      reinterpret_cast<const fftw_complex*>(freq0_interleaved);
  const fftw_complex* f1 =
      reinterpret_cast<const fftw_complex*>(freq1_interleaved);
  pack_pair_inverse_freq(pair_freq_, f0, f1, fft_size_, freq_size_);
  fftw_execute(plan_inv_pair_);
  const double scale = 1.0 / static_cast<double>(fft_size_);
  std::size_t k = 0;
#if defined(__AVX512DQ__)
  const bool use_avx512_recover = !force_avx2_enabled();
  const RecoverPair4AVX2Consts recover_avx2_consts =
      make_recover_pair4_avx2_consts(scale, shift);
  const RecoverPair8AVX512Consts recover8_consts =
      make_recover_pair8_avx512_consts(scale, shift);
  if (use_avx512_recover)
  {
    if (shift == 0)
    {
      for (; k + 8 <= n_; k += 8)
        recover_pair8_block_or_scalar_avx512<false, true>(
            out0, out1, pair_time_, k, k, recover8_consts, scale, shift);
    }
    else
    {
      for (; k + 8 <= n_; k += 8)
        recover_pair8_block_or_scalar_avx512<true, true>(
            out0, out1, pair_time_, k, k, recover8_consts, scale, shift);
    }
  }
  else
  {
    for (; k + 4 <= n_; k += 4)
    {
      __m256i term0, term1;
      const bool ok =
          (shift == 0)
              ? recover_pair4_avx2<false>(pair_time_, k, recover_avx2_consts,
                                           term0, term1)
              : recover_pair4_avx2<true>(pair_time_, k, recover_avx2_consts,
                                          term0, term1);
      if (!ok) break;
      const __m256i out0_v =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + k));
      const __m256i out1_v =
          _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out1 + k));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + k),
                          _mm256_add_epi64(out0_v, term0));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + k),
                          _mm256_add_epi64(out1_v, term1));
    }
  }
#endif
  for (; k < n_; ++k)
  {
    const int64_t coeff0 =
        static_cast<int64_t>(std::llround(pair_time_[k][0] * scale));
    const int64_t coeff1 =
        static_cast<int64_t>(std::llround(pair_time_[k][1] * scale));
    const uint64_t term0 = static_cast<uint64_t>(coeff0) << shift;
    const uint64_t term1 = static_cast<uint64_t>(coeff1) << shift;
    out0[k] += term0;
    out1[k] += term1;
  }

  if (ring == RingType::Cyclic)
  {
#if defined(__AVX512DQ__)
    if (use_avx512_recover)
    {
      if (shift == 0)
      {
        for (; k + 8 <= 2 * n_ - 1; k += 8)
          recover_pair8_block_or_scalar_avx512<false, true>(
              out0, out1, pair_time_, k, k - n_, recover8_consts, scale, shift);
      }
      else
      {
        for (; k + 8 <= 2 * n_ - 1; k += 8)
          recover_pair8_block_or_scalar_avx512<true, true>(
              out0, out1, pair_time_, k, k - n_, recover8_consts, scale, shift);
      }
    }
    else
    {
      for (; k + 4 <= 2 * n_ - 1; k += 4)
      {
        __m256i term0, term1;
        const bool ok =
            (shift == 0)
                ? recover_pair4_avx2<false>(pair_time_, k, recover_avx2_consts,
                                             term0, term1)
                : recover_pair4_avx2<true>(pair_time_, k, recover_avx2_consts,
                                            term0, term1);
        if (!ok) break;
        const std::size_t idx = k - n_;
        const __m256i out0_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + idx));
        const __m256i out1_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out1 + idx));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + idx),
                            _mm256_add_epi64(out0_v, term0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + idx),
                            _mm256_add_epi64(out1_v, term1));
      }
    }
#endif
    for (; k < 2 * n_ - 1; ++k)
    {
      const int64_t coeff0 =
          static_cast<int64_t>(std::llround(pair_time_[k][0] * scale));
      const int64_t coeff1 =
          static_cast<int64_t>(std::llround(pair_time_[k][1] * scale));
      const uint64_t term0 = static_cast<uint64_t>(coeff0) << shift;
      const uint64_t term1 = static_cast<uint64_t>(coeff1) << shift;
      const std::size_t idx = k - n_;
      out0[idx] += term0;
      out1[idx] += term1;
    }
  }
  else
  {
#if defined(__AVX512DQ__)
    if (use_avx512_recover)
    {
      if (shift == 0)
      {
        for (; k + 8 <= 2 * n_ - 1; k += 8)
          recover_pair8_block_or_scalar_avx512<false, false>(
              out0, out1, pair_time_, k, k - n_, recover8_consts, scale, shift);
      }
      else
      {
        for (; k + 8 <= 2 * n_ - 1; k += 8)
          recover_pair8_block_or_scalar_avx512<true, false>(
              out0, out1, pair_time_, k, k - n_, recover8_consts, scale, shift);
      }
    }
    else
    {
      for (; k + 4 <= 2 * n_ - 1; k += 4)
      {
        __m256i term0, term1;
        const bool ok =
            (shift == 0)
                ? recover_pair4_avx2<false>(pair_time_, k, recover_avx2_consts,
                                             term0, term1)
                : recover_pair4_avx2<true>(pair_time_, k, recover_avx2_consts,
                                            term0, term1);
        if (!ok) break;
        const std::size_t idx = k - n_;
        const __m256i out0_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + idx));
        const __m256i out1_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out1 + idx));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + idx),
                            _mm256_sub_epi64(out0_v, term0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + idx),
                            _mm256_sub_epi64(out1_v, term1));
      }
    }
#endif
    for (; k < 2 * n_ - 1; ++k)
    {
      const int64_t coeff0 =
          static_cast<int64_t>(std::llround(pair_time_[k][0] * scale));
      const int64_t coeff1 =
          static_cast<int64_t>(std::llround(pair_time_[k][1] * scale));
      const uint64_t term0 = static_cast<uint64_t>(coeff0) << shift;
      const uint64_t term1 = static_cast<uint64_t>(coeff1) << shift;
      const std::size_t idx = k - n_;
      out0[idx] -= term0;
      out1[idx] -= term1;
    }
  }
}

void FFTPolyMultiplier::inverse_fold_add_mod_2_64_approx(
    uint64_t* out, const double* freq_interleaved, RingType ring, uint64_t shift)
{
  assert(out != nullptr && freq_interleaved != nullptr);
  assert(n_ > 0);
  assert(shift < 64);
  std::memcpy(c_freq_, freq_interleaved, sizeof(fftw_complex) * freq_size_);
  fftw_execute(plan_inv_);
  const double scale = 1.0 / static_cast<double>(fft_size_);
  std::size_t k = 0;
#if defined(__AVX512DQ__)
  const bool use_avx512_recover = !force_avx2_enabled();
  const Torus64RoundToModAVX512Consts round_consts =
      make_torus64_round_to_mod_avx512_consts(shift);
  const __m512d scale_v = _mm512_set1_pd(scale);
  if (use_avx512_recover)
  {
    for (; k + 8 <= n_; k += 8)
    {
      const __m512d x = _mm512_mul_pd(_mm512_loadu_pd(c_time_ + k), scale_v);
      const __m512i term = torus64_round_to_mod_u64_avx512(x, round_consts);
      const __m512i out_v =
          _mm512_loadu_si512(reinterpret_cast<const void*>(out + k));
      _mm512_storeu_si512(reinterpret_cast<void*>(out + k),
                          _mm512_add_epi64(out_v, term));
    }
  }
#endif
  for (; k < n_; ++k)
  {
    const uint64_t term = torus64_mod_from_double(c_time_[k] * scale, shift);
    out[k] += term;
  }
  if (ring == RingType::Cyclic)
  {
#if defined(__AVX512DQ__)
    if (use_avx512_recover)
    {
      for (; k + 8 <= 2 * n_ - 1; k += 8)
      {
        const std::size_t idx = k - n_;
        const __m512d x = _mm512_mul_pd(_mm512_loadu_pd(c_time_ + k), scale_v);
        const __m512i term = torus64_round_to_mod_u64_avx512(x, round_consts);
        const __m512i out_v =
            _mm512_loadu_si512(reinterpret_cast<const void*>(out + idx));
        _mm512_storeu_si512(reinterpret_cast<void*>(out + idx),
                            _mm512_add_epi64(out_v, term));
      }
    }
#endif
    for (; k < 2 * n_ - 1; ++k)
    {
      const uint64_t term = torus64_mod_from_double(c_time_[k] * scale, shift);
      out[k - n_] += term;
    }
  }
  else
  {
#if defined(__AVX512DQ__)
    if (use_avx512_recover)
    {
      for (; k + 8 <= 2 * n_ - 1; k += 8)
      {
        const std::size_t idx = k - n_;
        const __m512d x = _mm512_mul_pd(_mm512_loadu_pd(c_time_ + k), scale_v);
        const __m512i term = torus64_round_to_mod_u64_avx512(x, round_consts);
        const __m512i out_v =
            _mm512_loadu_si512(reinterpret_cast<const void*>(out + idx));
        _mm512_storeu_si512(reinterpret_cast<void*>(out + idx),
                            _mm512_sub_epi64(out_v, term));
      }
    }
#endif
    for (; k < 2 * n_ - 1; ++k)
    {
      const uint64_t term = torus64_mod_from_double(c_time_[k] * scale, shift);
      out[k - n_] -= term;
    }
  }
}

void FFTPolyMultiplier::inverse_fold_add_pair_mod_2_64_approx(
    uint64_t* out0, uint64_t* out1, const double* freq0_interleaved,
    const double* freq1_interleaved, RingType ring, uint64_t shift,
    bool overwrite_initial)
{
  assert(out0 != nullptr && out1 != nullptr);
  assert(freq0_interleaved != nullptr && freq1_interleaved != nullptr);
  assert(n_ > 0);
  assert(shift < 64);

  const fftw_complex* f0 =
      reinterpret_cast<const fftw_complex*>(freq0_interleaved);
  const fftw_complex* f1 =
      reinterpret_cast<const fftw_complex*>(freq1_interleaved);
  pack_pair_inverse_freq(pair_freq_, f0, f1, fft_size_, freq_size_);
  fftw_execute(plan_inv_pair_);
  const double scale = 1.0 / static_cast<double>(fft_size_);
  std::size_t k = 0;
#if defined(__AVX512DQ__)
  const bool use_avx512_recover = !force_avx2_enabled();
  const RecoverPairModU64AVX512Consts recover_mod_u64_consts =
      make_recover_pair_mod_u64_avx512_consts(scale, shift);
  const RecoverPair8AVX512Consts recover8_consts =
      make_recover_pair8_avx512_consts(scale, shift);
  const RecoverPair4AVX2Consts recover_avx2_consts =
      make_recover_pair4_avx2_consts(scale, shift);
  if (use_avx512_recover)
  {
    for (; k + 8 <= n_; k += 8)
    {
      __m512i term0;
      __m512i term1;
      const bool ok =
          (shift == 0)
              ? recover_pair8_avx512<false>(pair_time_, k, recover8_consts,
                                             term0, term1)
              : recover_pair8_avx512<true>(pair_time_, k, recover8_consts,
                                            term0, term1);
      if (!ok)
      {
        recover_pair8_mod_u64_avx512(pair_time_, k, recover_mod_u64_consts,
                                      term0, term1);
      }
      if (overwrite_initial)
      {
        _mm512_storeu_si512(reinterpret_cast<void*>(out0 + k), term0);
        _mm512_storeu_si512(reinterpret_cast<void*>(out1 + k), term1);
      }
      else
      {
        const __m512i out0_v =
            _mm512_loadu_si512(reinterpret_cast<const void*>(out0 + k));
        const __m512i out1_v =
            _mm512_loadu_si512(reinterpret_cast<const void*>(out1 + k));
        _mm512_storeu_si512(reinterpret_cast<void*>(out0 + k),
                            _mm512_add_epi64(out0_v, term0));
        _mm512_storeu_si512(reinterpret_cast<void*>(out1 + k),
                            _mm512_add_epi64(out1_v, term1));
      }
    }
  }
  else
  {
    for (; k + 4 <= n_; k += 4)
    {
      __m256i term0, term1;
      const bool ok =
          (shift == 0)
              ? recover_pair4_avx2<false>(pair_time_, k, recover_avx2_consts,
                                           term0, term1)
              : recover_pair4_avx2<true>(pair_time_, k, recover_avx2_consts,
                                          term0, term1);
      if (!ok) break;
      if (overwrite_initial)
      {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + k), term0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + k), term1);
      }
      else
      {
        const __m256i out0_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + k));
        const __m256i out1_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out1 + k));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + k),
                            _mm256_add_epi64(out0_v, term0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + k),
                            _mm256_add_epi64(out1_v, term1));
      }
    }
  }
#endif
  for (; k < n_; ++k)
  {
    const uint64_t term0 =
        torus64_mod_from_double(pair_time_[k][0] * scale, shift);
    const uint64_t term1 =
        torus64_mod_from_double(pair_time_[k][1] * scale, shift);
    if (overwrite_initial)
    {
      out0[k] = term0;
      out1[k] = term1;
    }
    else
    {
      out0[k] += term0;
      out1[k] += term1;
    }
  }

  if (ring == RingType::Cyclic)
  {
#if defined(__AVX512DQ__)
    if (use_avx512_recover)
    {
      for (; k + 8 <= 2 * n_ - 1; k += 8)
      {
        __m512i term0;
        __m512i term1;
        const bool ok =
            (shift == 0)
                ? recover_pair8_avx512<false>(pair_time_, k, recover8_consts,
                                               term0, term1)
                : recover_pair8_avx512<true>(pair_time_, k, recover8_consts,
                                              term0, term1);
        if (!ok)
        {
          recover_pair8_mod_u64_avx512(pair_time_, k, recover_mod_u64_consts,
                                        term0, term1);
        }
        const std::size_t idx = k - n_;
        const __m512i out0_v =
            _mm512_loadu_si512(reinterpret_cast<const void*>(out0 + idx));
        const __m512i out1_v =
            _mm512_loadu_si512(reinterpret_cast<const void*>(out1 + idx));
        _mm512_storeu_si512(reinterpret_cast<void*>(out0 + idx),
                            _mm512_add_epi64(out0_v, term0));
        _mm512_storeu_si512(reinterpret_cast<void*>(out1 + idx),
                            _mm512_add_epi64(out1_v, term1));
      }
    }
    else
    {
      for (; k + 4 <= 2 * n_ - 1; k += 4)
      {
        __m256i term0, term1;
        const bool ok =
            (shift == 0)
                ? recover_pair4_avx2<false>(pair_time_, k, recover_avx2_consts,
                                             term0, term1)
                : recover_pair4_avx2<true>(pair_time_, k, recover_avx2_consts,
                                            term0, term1);
        if (!ok) break;
        const std::size_t idx = k - n_;
        const __m256i out0_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + idx));
        const __m256i out1_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out1 + idx));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + idx),
                            _mm256_add_epi64(out0_v, term0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + idx),
                            _mm256_add_epi64(out1_v, term1));
      }
    }
#endif
    for (; k < 2 * n_ - 1; ++k)
    {
      const uint64_t term0 =
          torus64_mod_from_double(pair_time_[k][0] * scale, shift);
      const uint64_t term1 =
          torus64_mod_from_double(pair_time_[k][1] * scale, shift);
      const std::size_t idx = k - n_;
      out0[idx] += term0;
      out1[idx] += term1;
    }
  }
  else
  {
#if defined(__AVX512DQ__)
    if (use_avx512_recover)
    {
      for (; k + 8 <= 2 * n_ - 1; k += 8)
      {
        __m512i term0;
        __m512i term1;
        const bool ok =
            (shift == 0)
                ? recover_pair8_avx512<false>(pair_time_, k, recover8_consts,
                                               term0, term1)
                : recover_pair8_avx512<true>(pair_time_, k, recover8_consts,
                                              term0, term1);
        if (!ok)
        {
          recover_pair8_mod_u64_avx512(pair_time_, k, recover_mod_u64_consts,
                                        term0, term1);
        }
        const std::size_t idx = k - n_;
        const __m512i out0_v =
            _mm512_loadu_si512(reinterpret_cast<const void*>(out0 + idx));
        const __m512i out1_v =
            _mm512_loadu_si512(reinterpret_cast<const void*>(out1 + idx));
        _mm512_storeu_si512(reinterpret_cast<void*>(out0 + idx),
                            _mm512_sub_epi64(out0_v, term0));
        _mm512_storeu_si512(reinterpret_cast<void*>(out1 + idx),
                            _mm512_sub_epi64(out1_v, term1));
      }
    }
    else
    {
      for (; k + 4 <= 2 * n_ - 1; k += 4)
      {
        __m256i term0, term1;
        const bool ok =
            (shift == 0)
                ? recover_pair4_avx2<false>(pair_time_, k, recover_avx2_consts,
                                             term0, term1)
                : recover_pair4_avx2<true>(pair_time_, k, recover_avx2_consts,
                                            term0, term1);
        if (!ok) break;
        const std::size_t idx = k - n_;
        const __m256i out0_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out0 + idx));
        const __m256i out1_v =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(out1 + idx));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out0 + idx),
                            _mm256_sub_epi64(out0_v, term0));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out1 + idx),
                            _mm256_sub_epi64(out1_v, term1));
      }
    }
#endif
    for (; k < 2 * n_ - 1; ++k)
    {
      const uint64_t term0 =
          torus64_mod_from_double(pair_time_[k][0] * scale, shift);
      const uint64_t term1 =
          torus64_mod_from_double(pair_time_[k][1] * scale, shift);
      const std::size_t idx = k - n_;
      out0[idx] -= term0;
      out1[idx] -= term1;
    }
  }
}

void FFTPolyMultiplier::pointwise_mul_add(double* acc_interleaved,
                                          const double* lhs_interleaved,
                                          const double* rhs_interleaved) const
{
  assert(acc_interleaved != nullptr && lhs_interleaved != nullptr &&
         rhs_interleaved != nullptr);
  std::size_t i = 0;
  const bool use_simd = simd_pointwise_enabled();
#if defined(__AVX512F__)
  if (use_simd && !force_avx2_enabled())
  {
    for (; i + 4 <= freq_size_; i += 4)
    {
      const std::size_t off = 2 * i;
      const __m512d lhs = _mm512_loadu_pd(lhs_interleaved + off);
      const __m512d rhs = _mm512_loadu_pd(rhs_interleaved + off);
      const __m512d acc = _mm512_loadu_pd(acc_interleaved + off);
      _mm512_storeu_pd(acc_interleaved + off,
                       _mm512_add_pd(acc, complex_mul_4_avx512(lhs, rhs)));
    }
  }
#endif
#if defined(__AVX2__)
  if (use_simd)
  {
    for (; i + 2 <= freq_size_; i += 2)
    {
      const std::size_t off = 2 * i;
      const __m256d lhs = _mm256_loadu_pd(lhs_interleaved + off);
      const __m256d rhs = _mm256_loadu_pd(rhs_interleaved + off);
      const __m256d acc = _mm256_loadu_pd(acc_interleaved + off);
      _mm256_storeu_pd(acc_interleaved + off,
                       _mm256_add_pd(acc, complex_mul_2_avx2(lhs, rhs)));
    }
  }
#endif
  for (; i < freq_size_; ++i)
  {
    const std::size_t off = 2 * i;
    const double ar = lhs_interleaved[off];
    const double ai = lhs_interleaved[off + 1];
    const double br = rhs_interleaved[off];
    const double bi = rhs_interleaved[off + 1];
    acc_interleaved[off] += ar * br - ai * bi;
    acc_interleaved[off + 1] += ar * bi + ai * br;
  }
}

void FFTPolyMultiplier::pointwise_mul_add_pair(
    double* acc0_interleaved, double* acc1_interleaved,
    const double* lhs_interleaved, const double* rhs0_interleaved,
    const double* rhs1_interleaved) const
{
  assert(acc0_interleaved != nullptr && acc1_interleaved != nullptr &&
         lhs_interleaved != nullptr && rhs0_interleaved != nullptr &&
         rhs1_interleaved != nullptr);
  std::size_t i = 0;
  const bool use_simd = simd_pointwise_enabled();
#if defined(__AVX512F__)
  if (use_simd && !force_avx2_enabled())
  {
    for (; i + 4 <= freq_size_; i += 4)
    {
      const std::size_t off = 2 * i;
      const __m512d lhs = _mm512_loadu_pd(lhs_interleaved + off);
      const __m512d rhs0 = _mm512_loadu_pd(rhs0_interleaved + off);
      const __m512d rhs1 = _mm512_loadu_pd(rhs1_interleaved + off);
      const __m512d acc0 = _mm512_loadu_pd(acc0_interleaved + off);
      const __m512d acc1 = _mm512_loadu_pd(acc1_interleaved + off);
      _mm512_storeu_pd(acc0_interleaved + off,
                       _mm512_add_pd(acc0, complex_mul_4_avx512(lhs, rhs0)));
      _mm512_storeu_pd(acc1_interleaved + off,
                       _mm512_add_pd(acc1, complex_mul_4_avx512(lhs, rhs1)));
    }
  }
#endif
#if defined(__AVX2__)
  if (use_simd)
  {
    for (; i + 2 <= freq_size_; i += 2)
    {
      const std::size_t off = 2 * i;
      const __m256d lhs = _mm256_loadu_pd(lhs_interleaved + off);
      const __m256d rhs0 = _mm256_loadu_pd(rhs0_interleaved + off);
      const __m256d rhs1 = _mm256_loadu_pd(rhs1_interleaved + off);
      const __m256d acc0 = _mm256_loadu_pd(acc0_interleaved + off);
      const __m256d acc1 = _mm256_loadu_pd(acc1_interleaved + off);
      _mm256_storeu_pd(acc0_interleaved + off,
                       _mm256_add_pd(acc0, complex_mul_2_avx2(lhs, rhs0)));
      _mm256_storeu_pd(acc1_interleaved + off,
                       _mm256_add_pd(acc1, complex_mul_2_avx2(lhs, rhs1)));
    }
  }
#endif
  for (; i < freq_size_; ++i)
  {
    const std::size_t off = 2 * i;
    const double ar = lhs_interleaved[off];
    const double ai = lhs_interleaved[off + 1];

    const double b0r = rhs0_interleaved[off];
    const double b0i = rhs0_interleaved[off + 1];
    acc0_interleaved[off] += ar * b0r - ai * b0i;
    acc0_interleaved[off + 1] += ar * b0i + ai * b0r;

    const double b1r = rhs1_interleaved[off];
    const double b1i = rhs1_interleaved[off + 1];
    acc1_interleaved[off] += ar * b1r - ai * b1i;
    acc1_interleaved[off + 1] += ar * b1i + ai * b1r;
  }
}
