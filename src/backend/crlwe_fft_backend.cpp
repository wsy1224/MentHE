#include "crlwe_fft_ops.h"

#include "crlwe_shape.h"
#include "fft_poly.h"
#include "gadget_decompose.h"
#include "poly_ops.h"
#include "pow2_arith.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace
{

void decompose_centered_profiled(uint64_t** out, const uint64_t* in,
                                 std::size_t n, uint64_t bits, uint64_t L,
                                 uint64_t logB)
{
  pow2::decompose_centered_64_bits(out, in, n, bits, L, logB);
}

std::size_t cache_offset(const CRLEVFFTCache& cache, uint64_t sample,
                         uint64_t component, uint64_t limb)
{
  return (((static_cast<std::size_t>(sample) * 2 + component) *
               cache.limb_count +
           limb) *
          cache.freq_size * 2);
}

bool fft_fast_approx_enabled()
{
  const char* fast = std::getenv("FFT64_FAST_APPROX");
  return fast != nullptr && fast[0] == '1';
}

bool fft_single_limb_enabled()
{
  const char* env = std::getenv("FFT64_SINGLE_LIMB");
  return env != nullptr && env[0] == '1';
}

uint64_t single_limb_max_base()
{
  const char* env = std::getenv("FFT64_SINGLE_LIMB_MAX_BASE");
  if (env != nullptr && env[0] != '\0')
    return static_cast<uint64_t>(std::stoull(env));
  return 0;
}

bool use_single_limb_spectrum(std::size_t, uint64_t logB)
{
  return fft_single_limb_enabled() && logB <= single_limb_max_base();
}

uint64_t forced_split_count()
{
  const char* env = std::getenv("FFT64_SPLIT_COUNT");
  if (env == nullptr || env[0] == '\0') return 0;
  const uint64_t count = static_cast<uint64_t>(std::stoull(env));
  if (count == 0 || count > 8)
    throw std::runtime_error("FFT64_SPLIT_COUNT must be in [1,8]");
  return count;
}

uint64_t effective_split_count(const CRLWEContext& ctx)
{
  if (ctx.fft_split_count_override != 0)
  {
    if (ctx.fft_split_count_override > 8)
      throw std::runtime_error("CRLWEContext fft split override must be in [1,8]");
    return ctx.fft_split_count_override;
  }
  return forced_split_count();
}

bool use_single_limb_spectrum(const CRLWEContext& ctx, uint64_t logB)
{
  const uint64_t forced_splits = effective_split_count(ctx);
  if (forced_splits != 0) return forced_splits == 1;
  return use_single_limb_spectrum(ctx.N, logB);
}

uint64_t limb_bits_from_split_count(uint64_t split_count)
{
  if (split_count == 1) return 64;
  const uint64_t bits = (64 + split_count - 1) / split_count;
  if (bits < 10 || bits > 32)
    throw std::runtime_error("FFT64_SPLIT_COUNT maps to unsupported limb bits");
  return bits;
}

uint64_t choose_fast_approx_limb_bits()
{
  const char* forced = std::getenv("FFT64_FAST_APPROX_BITS");
  if (forced != nullptr && forced[0] != '\0')
  {
    const uint64_t bits = static_cast<uint64_t>(std::stoull(forced));
    if ((bits < 16 || bits > 52) && bits != 64)
      throw std::runtime_error("FFT64_FAST_APPROX_BITS must be in [16,52] or 64");
    return bits;
  }
  return 32;
}

uint64_t choose_fft_limb_bits(const CRLWEContext& ctx, uint64_t logB)
{
  const std::size_t n = ctx.N;
  const uint64_t forced_splits = effective_split_count(ctx);
  if (forced_splits != 0) return limb_bits_from_split_count(forced_splits);
  if (use_single_limb_spectrum(n, logB)) return 64;
  if (fft_fast_approx_enabled()) return choose_fast_approx_limb_bits();

  const char* forced = std::getenv("FFT64_LIMB_BITS");
  if (forced != nullptr && forced[0] != '\0')
  {
    const uint64_t bits = static_cast<uint64_t>(std::stoull(forced));
    if (bits < 10 || bits > 52)
      throw std::runtime_error("FFT64_LIMB_BITS must be in [10,52]");
    return bits;
  }

  const long double max_digit =
      logB >= 64 ? 9223372036854775808.0L
                 : static_cast<long double>(1ULL << (logB - 1));
  const long double exact_bound = 562949953421312.0L;  // 2^49 safety margin.
  for (uint64_t bits = 32; bits >= 10; --bits)
  {
    const long double max_limb =
        static_cast<long double>((1ULL << bits) - 1ULL);
    if (static_cast<long double>(n) * max_digit * max_limb < exact_bound)
      return bits;
  }
  return 10;
}

bool cache_uses_approximate_inverse(const CRLWEContext& ctx, uint64_t logB)
{
  return fft_fast_approx_enabled() || choose_fft_limb_bits(ctx, logB) == 64;
}

uint64_t cache_limb_shift(const CRLEVFFTCache& cache, uint64_t limb)
{
  return cache.single_limb ? 0 : cache.limb_bits * limb;
}

const CRLEVFFTCache& ensure_crlev_fft_cache(const CRLEV& lev, CRLWEContext& ctx)
{
  if (lev.fft_cache && lev.fft_cache->N == ctx.N &&
      lev.fft_cache->fft_size == ctx.poly.fft().fft_size() &&
      lev.fft_cache->freq_size == ctx.poly.fft().freq_size() &&
      lev.fft_cache->L == lev.L && lev.fft_cache->logB == lev.logB &&
      lev.fft_cache->limb_bits == choose_fft_limb_bits(ctx, lev.logB) &&
      lev.fft_cache->split_count == lev.fft_cache->limb_count &&
      lev.fft_cache->single_limb == use_single_limb_spectrum(ctx, lev.logB) &&
      lev.fft_cache->approximate ==
          cache_uses_approximate_inverse(ctx, lev.logB))
    return *lev.fft_cache;

  if (lev.L != lev.samples.size())
    throw std::runtime_error("CRLEV has no usable coefficient-domain samples for "
                             "FFT cache rebuild: L=" +
                             std::to_string(lev.L) +
                             " samples=" + std::to_string(lev.samples.size()));

  auto cache = std::make_shared<CRLEVFFTCache>();
  cache->N = ctx.N;
  cache->fft_size = ctx.poly.fft().fft_size();
  cache->freq_size = ctx.poly.fft().freq_size();
  cache->L = lev.L;
  cache->logB = lev.logB;
  cache->limb_bits = choose_fft_limb_bits(ctx, lev.logB);
  cache->single_limb = use_single_limb_spectrum(ctx, lev.logB);
  cache->approximate = cache_uses_approximate_inverse(ctx, lev.logB);
  cache->limb_count =
      cache->single_limb ? 1 : (64 + cache->limb_bits - 1) / cache->limb_bits;
  cache->split_count = cache->limb_count;
  cache->output_shift = 0;
  cache->spectra.assign(static_cast<std::size_t>(lev.L) * 2 *
                            cache->limb_count * cache->freq_size * 2,
                        0.0);

  for (uint64_t j = 0; j < lev.L; ++j)
  {
    assert(lev.samples[j].a.size() == ctx.N && lev.samples[j].b.size() == ctx.N);
    for (uint64_t limb = 0; limb < cache->limb_count; ++limb)
    {
      if (cache->single_limb)
      {
        ctx.poly.fft().forward_signed_poly(
            cache->spectra.data() + cache_offset(*cache, j, 0, limb),
            lev.samples[j].a.data());
        ctx.poly.fft().forward_signed_poly(
            cache->spectra.data() + cache_offset(*cache, j, 1, limb),
            lev.samples[j].b.data());
      }
      else if (cache->approximate && cache->limb_bits == 64)
      {
        ctx.poly.fft().forward_signed_poly(
            cache->spectra.data() + cache_offset(*cache, j, 0, limb),
            lev.samples[j].a.data());
        ctx.poly.fft().forward_signed_poly(
            cache->spectra.data() + cache_offset(*cache, j, 1, limb),
            lev.samples[j].b.data());
      }
      else
      {
        ctx.poly.fft().forward_limb_bits(
            cache->spectra.data() + cache_offset(*cache, j, 0, limb),
            lev.samples[j].a.data(), limb, cache->limb_bits);
        ctx.poly.fft().forward_limb_bits(
            cache->spectra.data() + cache_offset(*cache, j, 1, limb),
            lev.samples[j].b.data(), limb, cache->limb_bits);
      }
    }
  }

  lev.fft_cache = std::move(cache);
  return *lev.fft_cache;
}

struct PolyMulCRLEVWorkspace
{
  std::size_t N = 0;
  uint64_t L = 0;
  uint64_t L_secondary = 0;
  std::size_t freq_size = 0;
  std::vector<std::vector<uint64_t>> digits;
  std::vector<std::vector<uint64_t>> digits_secondary;
  std::vector<uint64_t*> digit_ptrs;
  std::vector<uint64_t*> digit_secondary_ptrs;
  std::vector<double> digit_freqs;
  std::vector<double> digit_secondary_freqs;
  std::vector<double> acc_a;
  std::vector<double> acc_b;
  std::vector<double> extra_limb_freqs;

  void ensure(std::size_t n, uint64_t l, std::size_t freq)
  {
    if (N == n && L == l && freq_size == freq) return;
    N = n;
    L = l;
    L_secondary = 0;
    freq_size = freq;
    digits.assign(L, std::vector<uint64_t>(N));
    digit_ptrs.resize(L);
    for (uint64_t i = 0; i < L; ++i) digit_ptrs[i] = digits[i].data();
    digit_freqs.assign(static_cast<std::size_t>(L) * freq_size * 2, 0.0);
    acc_a.assign(freq_size * 2, 0.0);
    acc_b.assign(freq_size * 2, 0.0);
  }

  void ensure_secondary(uint64_t l)
  {
    if (L_secondary == l && digits_secondary.size() == l) return;
    L_secondary = l;
    digits_secondary.assign(L_secondary, std::vector<uint64_t>(N));
    digit_secondary_ptrs.resize(L_secondary);
    for (uint64_t i = 0; i < L_secondary; ++i)
      digit_secondary_ptrs[i] = digits_secondary[i].data();
    digit_secondary_freqs.assign(static_cast<std::size_t>(L_secondary) *
                                     freq_size * 2,
                                 0.0);
  }

  void ensure_extra_limbs(uint64_t limb_count)
  {
    const std::size_t need =
        static_cast<std::size_t>(limb_count) * freq_size * 2;
    if (extra_limb_freqs.size() != need) extra_limb_freqs.assign(need, 0.0);
  }
};

thread_local PolyMulCRLEVWorkspace g_poly_mul_crlev_ws;

struct CRLWERLKWorkspace
{
  std::size_t N = 0;
  std::size_t freq_size = 0;
  uint64_t limb_count = 0;
  std::vector<uint64_t> temp_a;
  std::vector<double> temp_b_limb_freqs;

  void ensure(std::size_t n, std::size_t freq, uint64_t limbs)
  {
    if (N == n && freq_size == freq && limb_count == limbs) return;
    N = n;
    freq_size = freq;
    limb_count = limbs;
    temp_a.assign(N, 0);
    temp_b_limb_freqs.assign(static_cast<std::size_t>(limb_count) *
                                 freq_size * 2,
                             0.0);
  }
};

thread_local CRLWERLKWorkspace g_crlwe_rlk_ws;

double* digit_freq_ptr(PolyMulCRLEVWorkspace& ws, uint64_t j)
{
  return ws.digit_freqs.data() + static_cast<std::size_t>(j) * ws.freq_size * 2;
}

double* digit_secondary_freq_ptr(PolyMulCRLEVWorkspace& ws, uint64_t j)
{
  return ws.digit_secondary_freqs.data() +
         static_cast<std::size_t>(j) * ws.freq_size * 2;
}

double* extra_limb_freq_ptr(PolyMulCRLEVWorkspace& ws, uint64_t limb)
{
  return ws.extra_limb_freqs.data() +
         static_cast<std::size_t>(limb) * ws.freq_size * 2;
}

bool fused_pointwise_enabled()
{
  static const bool enabled = [] {
    const char* env = std::getenv("FFT64_FUSED_POINTWISE");
    if (env != nullptr) return env[0] != '0';
#if defined(__AVX512F__) || defined(__AVX2__)
    return true;
#else
    return false;
#endif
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

bool delayed_rlk_freq_add_enabled()
{
  static const bool enabled = [] {
    const char* env = std::getenv("FFT64_DELAYED_RLK");
    return env != nullptr && env[0] == '1';
  }();
  return enabled;
}

bool drop_scheme_switch_coeffs_enabled()
{
  const char* env = std::getenv("FFT64_DROP_SCHEME_SWITCH_COEFFS");
  return env != nullptr && env[0] == '1';
}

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

template <uint64_t FixedL>
void pointwise_accumulate_crlev_limb_impl(double* acc_a, double* acc_b,
                                          const double* digit_freqs,
                                          uint64_t runtime_L,
                                          const CRLEVFFTCache& cache,
                                          uint64_t limb)
{
  const std::size_t freq_size = cache.freq_size;
  const std::size_t freq_stride = freq_size * 2;
  const double* spectra = cache.spectra.data();
  std::size_t i = 0;

#if defined(__AVX512F__)
  if (!force_avx2_enabled())
  {
    for (; i + 4 <= freq_size; i += 4)
    {
      const std::size_t off = i * 2;
      __m512d acc_a_v = _mm512_loadu_pd(acc_a + off);
      __m512d acc_b_v = _mm512_loadu_pd(acc_b + off);
      auto add_digit = [&](uint64_t j) {
        const __m512d d = _mm512_loadu_pd(digit_freqs + j * freq_stride + off);
        const __m512d ka =
            _mm512_loadu_pd(spectra + cache_offset(cache, j, 0, limb) + off);
        const __m512d kb =
            _mm512_loadu_pd(spectra + cache_offset(cache, j, 1, limb) + off);
        acc_a_v = _mm512_add_pd(acc_a_v, complex_mul_4_avx512(d, ka));
        acc_b_v = _mm512_add_pd(acc_b_v, complex_mul_4_avx512(d, kb));
      };
      if constexpr (FixedL == 0)
      {
        for (uint64_t j = 0; j < runtime_L; ++j) add_digit(j);
      }
      else
      {
        if constexpr (FixedL >= 1) add_digit(0);
        if constexpr (FixedL >= 2) add_digit(1);
        if constexpr (FixedL >= 3) add_digit(2);
        if constexpr (FixedL >= 4) add_digit(3);
        if constexpr (FixedL >= 5) add_digit(4);
      }
      _mm512_storeu_pd(acc_a + off, acc_a_v);
      _mm512_storeu_pd(acc_b + off, acc_b_v);
    }
  }
#endif
#if defined(__AVX2__)
  for (; i + 2 <= freq_size; i += 2)
  {
    const std::size_t off = i * 2;
    __m256d acc_a_v = _mm256_loadu_pd(acc_a + off);
    __m256d acc_b_v = _mm256_loadu_pd(acc_b + off);
    auto add_digit = [&](uint64_t j) {
      const __m256d d = _mm256_loadu_pd(digit_freqs + j * freq_stride + off);
      const __m256d ka =
          _mm256_loadu_pd(spectra + cache_offset(cache, j, 0, limb) + off);
      const __m256d kb =
          _mm256_loadu_pd(spectra + cache_offset(cache, j, 1, limb) + off);
      acc_a_v = _mm256_add_pd(acc_a_v, complex_mul_2_avx2(d, ka));
      acc_b_v = _mm256_add_pd(acc_b_v, complex_mul_2_avx2(d, kb));
    };
    if constexpr (FixedL == 0)
    {
      for (uint64_t j = 0; j < runtime_L; ++j) add_digit(j);
    }
    else
    {
      if constexpr (FixedL >= 1) add_digit(0);
      if constexpr (FixedL >= 2) add_digit(1);
      if constexpr (FixedL >= 3) add_digit(2);
      if constexpr (FixedL >= 4) add_digit(3);
      if constexpr (FixedL >= 5) add_digit(4);
    }
    _mm256_storeu_pd(acc_a + off, acc_a_v);
    _mm256_storeu_pd(acc_b + off, acc_b_v);
  }
#endif

  for (; i < freq_size; ++i)
  {
    const std::size_t off = i * 2;
    double a_re = acc_a[off];
    double a_im = acc_a[off + 1];
    double b_re = acc_b[off];
    double b_im = acc_b[off + 1];
    auto add_digit = [&](uint64_t j) {
      const double* d = digit_freqs + j * freq_stride + off;
      const double dr = d[0];
      const double di = d[1];
      const double* ka = spectra + cache_offset(cache, j, 0, limb) + off;
      const double* kb = spectra + cache_offset(cache, j, 1, limb) + off;
      a_re += dr * ka[0] - di * ka[1];
      a_im += dr * ka[1] + di * ka[0];
      b_re += dr * kb[0] - di * kb[1];
      b_im += dr * kb[1] + di * kb[0];
    };
    if constexpr (FixedL == 0)
    {
      for (uint64_t j = 0; j < runtime_L; ++j) add_digit(j);
    }
    else
    {
      if constexpr (FixedL >= 1) add_digit(0);
      if constexpr (FixedL >= 2) add_digit(1);
      if constexpr (FixedL >= 3) add_digit(2);
      if constexpr (FixedL >= 4) add_digit(3);
      if constexpr (FixedL >= 5) add_digit(4);
    }
    acc_a[off] = a_re;
    acc_a[off + 1] = a_im;
    acc_b[off] = b_re;
    acc_b[off + 1] = b_im;
  }
}

void pointwise_accumulate_crlev_limb(double* acc_a, double* acc_b,
                                     const double* digit_freqs, uint64_t L,
                                     const CRLEVFFTCache& cache,
                                     uint64_t limb)
{
  switch (L)
  {
    case 1:
      pointwise_accumulate_crlev_limb_impl<1>(acc_a, acc_b, digit_freqs, L,
                                              cache, limb);
      return;
    case 2:
      pointwise_accumulate_crlev_limb_impl<2>(acc_a, acc_b, digit_freqs, L,
                                              cache, limb);
      return;
    case 3:
      pointwise_accumulate_crlev_limb_impl<3>(acc_a, acc_b, digit_freqs, L,
                                              cache, limb);
      return;
    case 4:
      pointwise_accumulate_crlev_limb_impl<4>(acc_a, acc_b, digit_freqs, L,
                                              cache, limb);
      return;
    case 5:
      pointwise_accumulate_crlev_limb_impl<5>(acc_a, acc_b, digit_freqs, L,
                                              cache, limb);
      return;
    default:
      pointwise_accumulate_crlev_limb_impl<0>(acc_a, acc_b, digit_freqs, L,
                                              cache, limb);
      return;
  }
}

}  // namespace


bool crlwe_drop_scheme_switch_coeffs_enabled()
{
  return drop_scheme_switch_coeffs_enabled();
}

void crlev_precompute_fft(const CRLEV& lev, CRLWEContext& ctx)
{
  (void)ensure_crlev_fft_cache(lev, ctx);
}

void crgsw_precompute_fft(const CRGSW& gsw, CRLWEContext& ctx)
{
  crlev_precompute_fft(gsw.a, ctx);
  crlev_precompute_fft(gsw.b, ctx);
}

void crlev_precompute_fft_with_split(const CRLEV& lev, CRLWEContext& ctx,
                                     uint64_t split_count)
{
  if (split_count == 0)
  {
    crlev_precompute_fft(lev, ctx);
    return;
  }
  const uint64_t old = ctx.fft_split_count_override;
  ctx.fft_split_count_override = split_count;
  crlev_drop_fft_cache(lev);
  crlev_precompute_fft(lev, ctx);
  ctx.fft_split_count_override = old;
}

void crgsw_precompute_fft_with_split(const CRGSW& gsw, CRLWEContext& ctx,
                                     uint64_t split_count)
{
  crlev_precompute_fft_with_split(gsw.a, ctx, split_count);
  crlev_precompute_fft_with_split(gsw.b, ctx, split_count);
}

void crlev_drop_coefficients(CRLEV& lev)
{
  if (!lev.fft_cache)
    throw std::runtime_error("cannot drop CRLEV coefficients before FFT cache exists");
  lev.samples.clear();
  lev.samples.shrink_to_fit();
}

void crgsw_drop_coefficients(CRGSW& gsw)
{
  crlev_drop_coefficients(gsw.a);
  crlev_drop_coefficients(gsw.b);
}

void crlev_drop_fft_cache(const CRLEV& lev)
{
  lev.fft_cache.reset();
}

void crgsw_drop_fft_cache(const CRGSW& gsw)
{
  crlev_drop_fft_cache(gsw.a);
  crlev_drop_fft_cache(gsw.b);
}

bool crlev_has_fft_cache(const CRLEV& lev, CRLWEContext& ctx)
{
  return lev.fft_cache && lev.fft_cache->N == ctx.N &&
         lev.fft_cache->fft_size == ctx.poly.fft().fft_size() &&
         lev.fft_cache->freq_size == ctx.poly.fft().freq_size() &&
         lev.fft_cache->L == lev.L && lev.fft_cache->logB == lev.logB &&
         lev.fft_cache->limb_bits == choose_fft_limb_bits(ctx, lev.logB) &&
         lev.fft_cache->split_count == lev.fft_cache->limb_count &&
         lev.fft_cache->single_limb == use_single_limb_spectrum(ctx, lev.logB) &&
         lev.fft_cache->approximate ==
             cache_uses_approximate_inverse(ctx, lev.logB);
}

void crlwe_poly_mul_crlev_fft_to(CRLWE_FFT& out,
                                 const std::vector<uint64_t>& poly,
                                 const CRLEV& lev, CRLWEContext& ctx)
{
  assert(poly.size() == ctx.N);

  const CRLEVFFTCache& cache = ensure_crlev_fft_cache(lev, ctx);
  PolyFFTParams params;
  params.N = ctx.N;
  params.fft_size = cache.fft_size;
  params.freq_size = cache.freq_size;
  params.logq = ctx.logq;
  params.limbs.limb_bits = cache.limb_bits;
  params.limbs.split_count = cache.limb_count;
  params.limbs.output_shift = cache.output_shift;
  params.limbs.approximate = cache.approximate;
  params.limbs.single_limb = cache.single_limb;
  out.a.reset(params, PolyFFTState::ProductBeforeWrap);
  out.b.reset(params, PolyFFTState::ProductBeforeWrap);
  out.wrapped = false;

  g_poly_mul_crlev_ws.ensure(ctx.N, lev.L, cache.freq_size);
  PolyMulCRLEVWorkspace& ws = g_poly_mul_crlev_ws;
  decompose_centered_profiled(ws.digit_ptrs.data(), poly.data(), ctx.N,
                              ctx.logq, lev.L, lev.logB);
  for (uint64_t j = 0; j < lev.L; ++j)
    ctx.poly.fft().forward_signed_poly(digit_freq_ptr(ws, j), ws.digits[j].data());

  for (uint64_t limb = 0; limb < cache.limb_count; ++limb)
  {
    double* acc_a = out.a.split_ptr(limb);
    double* acc_b = out.b.split_ptr(limb);
    std::fill(acc_a, acc_a + cache.freq_size * 2, 0.0);
    std::fill(acc_b, acc_b + cache.freq_size * 2, 0.0);
    if (fused_pointwise_enabled())
    {
      pointwise_accumulate_crlev_limb(acc_a, acc_b, ws.digit_freqs.data(),
                                      lev.L, cache, limb);
    }
    else
    {
      for (uint64_t j = 0; j < lev.L; ++j)
      {
        const double* d = digit_freq_ptr(ws, j);
        ctx.poly.fft().pointwise_mul_add_pair(
            acc_a, acc_b, d,
            cache.spectra.data() + cache_offset(cache, j, 0, limb),
            cache.spectra.data() + cache_offset(cache, j, 1, limb));
      }
    }
  }

}

CRLWE_FFT crlwe_poly_mul_crlev_fft(const std::vector<uint64_t>& poly,
                                   const CRLEV& lev, CRLWEContext& ctx)
{
  CRLWE_FFT out;
  crlwe_poly_mul_crlev_fft_to(out, poly, lev, ctx);
  return out;
}

void crlwe_fft_wrap_to_coeff_to(CRLWECiphertext& out, const CRLWE_FFT& in,
                                CRLWEContext& ctx)
{
  Poly64 a = poly_fft_wrap_to_poly(in.a, ctx.poly, RingType::Cyclic);
  Poly64 b = poly_fft_wrap_to_poly(in.b, ctx.poly, RingType::Cyclic);
  out.a = std::move(a.coeffs);
  out.b = std::move(b.coeffs);
}

CRLWECiphertext crlwe_fft_wrap_to_coeff(const CRLWE_FFT& in,
                                        CRLWEContext& ctx)
{
  CRLWECiphertext out;
  crlwe_fft_wrap_to_coeff_to(out, in, ctx);
  return out;
}

void crlwe_poly_mul_crlev_addto(CRLWECiphertext& out,
                                const std::vector<uint64_t>& poly,
                                const CRLEV& lev, CRLWEContext& ctx)
{
  assert(poly.size() == ctx.N);
  assert(out.a.size() == ctx.N && out.b.size() == ctx.N);
  const CRLEVFFTCache& cache = ensure_crlev_fft_cache(lev, ctx);
  g_poly_mul_crlev_ws.ensure(ctx.N, lev.L, cache.freq_size);
  PolyMulCRLEVWorkspace& ws = g_poly_mul_crlev_ws;

  decompose_centered_profiled(ws.digit_ptrs.data(), poly.data(), ctx.N,
                              ctx.logq, lev.L, lev.logB);
  for (uint64_t j = 0; j < lev.L; ++j)
    ctx.poly.fft().forward_signed_poly(digit_freq_ptr(ws, j), ws.digits[j].data());

  for (uint64_t limb = 0; limb < cache.limb_count; ++limb)
  {
    std::fill(ws.acc_a.begin(), ws.acc_a.end(), 0.0);
    std::fill(ws.acc_b.begin(), ws.acc_b.end(), 0.0);
    if (fused_pointwise_enabled())
    {
      pointwise_accumulate_crlev_limb(ws.acc_a.data(), ws.acc_b.data(),
                                      ws.digit_freqs.data(), lev.L, cache,
                                      limb);
    }
    else
    {
      for (uint64_t j = 0; j < lev.L; ++j)
      {
        const double* d = digit_freq_ptr(ws, j);
        ctx.poly.fft().pointwise_mul_add_pair(
            ws.acc_a.data(), ws.acc_b.data(), d,
            cache.spectra.data() + cache_offset(cache, j, 0, limb),
            cache.spectra.data() + cache_offset(cache, j, 1, limb));
      }
    }
    if (cache.approximate)
    {
      ctx.poly.fft().inverse_fold_add_pair_mod_2_64_approx(
          out.a.data(), out.b.data(), ws.acc_a.data(), ws.acc_b.data(),
          RingType::Cyclic, cache_limb_shift(cache, limb));
    }
    else
    {
      ctx.poly.fft().inverse_fold_add_pair(out.a.data(), out.b.data(), ws.acc_a.data(),
                                    ws.acc_b.data(), cache_limb_shift(cache, limb),
                                    RingType::Cyclic);
    }
  }
}

CRLWECiphertext crlwe_poly_mul_crlev(const std::vector<uint64_t>& poly,
                                     const CRLEV& lev, CRLWEContext& ctx)
{
  CRLWECiphertext out;
  out.a.assign(ctx.N, 0);
  out.b.assign(ctx.N, 0);
  crlwe_poly_mul_crlev_addto(out, poly, lev, ctx);
  return out;
}

CRLWECiphertext crlwe_poly_mul_crlev_pair(const std::vector<uint64_t>& poly0,
                                          const CRLEV& lev0,
                                          const std::vector<uint64_t>& poly1,
                                          const CRLEV& lev1, CRLWEContext& ctx)
{
  CRLWECiphertext out;
  crlwe_poly_mul_crlev_pair_to(out, poly0, lev0, poly1, lev1, ctx);
  return out;
}

void crlwe_poly_mul_crlev_pair_to(CRLWECiphertext& out,
                                  const std::vector<uint64_t>& poly0,
                                  const CRLEV& lev0,
                                  const std::vector<uint64_t>& poly1,
                                  const CRLEV& lev1, CRLWEContext& ctx)
{
  assert(poly0.size() == ctx.N && poly1.size() == ctx.N);
  const CRLEVFFTCache& cache0 = ensure_crlev_fft_cache(lev0, ctx);
  const CRLEVFFTCache& cache1 = ensure_crlev_fft_cache(lev1, ctx);
  assert(cache0.freq_size == cache1.freq_size);
  const bool same_limb_shape = cache0.limb_bits == cache1.limb_bits &&
                               cache0.limb_count == cache1.limb_count;
  const bool mixed_single_split =
      !same_limb_shape && cache0.approximate && cache1.approximate &&
      ((cache0.single_limb && cache0.limb_count == 1 &&
        !cache1.single_limb) ||
       (cache1.single_limb && cache1.limb_count == 1 &&
        !cache0.single_limb));
  if (!same_limb_shape && !mixed_single_split)
  {
    CRLWECiphertext tmp = crlwe_poly_mul_crlev(poly0, lev0, ctx);
    crlwe_poly_mul_crlev_addto(tmp, poly1, lev1, ctx);
    out = std::move(tmp);
    return;
  }
  g_poly_mul_crlev_ws.ensure(ctx.N, lev0.L, cache0.freq_size);
  g_poly_mul_crlev_ws.ensure_secondary(lev1.L);
  PolyMulCRLEVWorkspace& ws = g_poly_mul_crlev_ws;

  decompose_centered_profiled(ws.digit_ptrs.data(), poly0.data(), ctx.N,
                              ctx.logq, lev0.L, lev0.logB);
  for (uint64_t j = 0; j < lev0.L; ++j)
    ctx.poly.fft().forward_signed_poly(digit_freq_ptr(ws, j), ws.digits[j].data());

  decompose_centered_profiled(ws.digit_secondary_ptrs.data(), poly1.data(),
                              ctx.N, ctx.logq, lev1.L, lev1.logB);
  for (uint64_t j = 0; j < lev1.L; ++j)
    ctx.poly.fft().forward_signed_poly(digit_secondary_freq_ptr(ws, j),
                                ws.digits_secondary[j].data());

  crlwe_ensure_shape(out, ctx.N);
  crlwe_zero_inplace(out);
  const uint64_t out_limb_count =
      std::max(cache0.limb_count, cache1.limb_count);
  for (uint64_t limb = 0; limb < out_limb_count; ++limb)
  {
    std::fill(ws.acc_a.begin(), ws.acc_a.end(), 0.0);
    std::fill(ws.acc_b.begin(), ws.acc_b.end(), 0.0);
    if (fused_pointwise_enabled())
    {
      if (limb < cache0.limb_count)
        pointwise_accumulate_crlev_limb(ws.acc_a.data(), ws.acc_b.data(),
                                        ws.digit_freqs.data(), lev0.L, cache0,
                                        limb);
      if (limb < cache1.limb_count)
        pointwise_accumulate_crlev_limb(ws.acc_a.data(), ws.acc_b.data(),
                                        ws.digit_secondary_freqs.data(), lev1.L,
                                        cache1, limb);
    }
    else
    {
      if (limb < cache0.limb_count)
      {
        for (uint64_t j = 0; j < lev0.L; ++j)
        {
          const double* d = digit_freq_ptr(ws, j);
          ctx.poly.fft().pointwise_mul_add_pair(
              ws.acc_a.data(), ws.acc_b.data(), d,
              cache0.spectra.data() + cache_offset(cache0, j, 0, limb),
              cache0.spectra.data() + cache_offset(cache0, j, 1, limb));
        }
      }
      if (limb < cache1.limb_count)
      {
        for (uint64_t j = 0; j < lev1.L; ++j)
        {
          const double* d = digit_secondary_freq_ptr(ws, j);
          ctx.poly.fft().pointwise_mul_add_pair(
              ws.acc_a.data(), ws.acc_b.data(), d,
              cache1.spectra.data() + cache_offset(cache1, j, 0, limb),
            cache1.spectra.data() + cache_offset(cache1, j, 1, limb));
        }
      }
    }
    uint64_t inverse_shift = 0;
    bool have_shift = false;
    if (limb < cache0.limb_count)
    {
      inverse_shift = cache_limb_shift(cache0, limb);
      have_shift = true;
    }
    if (limb < cache1.limb_count)
    {
      const uint64_t shift1 = cache_limb_shift(cache1, limb);
      if (have_shift && shift1 != inverse_shift)
        throw std::runtime_error("mixed FFT cache limb shifts do not match");
      inverse_shift = shift1;
      have_shift = true;
    }
    assert(have_shift);
    const bool approximate_inverse = cache0.approximate || cache1.approximate;
    if (approximate_inverse)
    {
      ctx.poly.fft().inverse_fold_add_pair_mod_2_64_approx(
          out.a.data(), out.b.data(), ws.acc_a.data(), ws.acc_b.data(),
          RingType::Cyclic, inverse_shift);
    }
    else
    {
      ctx.poly.fft().inverse_fold_add_pair(out.a.data(), out.b.data(), ws.acc_a.data(),
                                    ws.acc_b.data(), inverse_shift,
                                    RingType::Cyclic);
    }
  }
}

void crlwe_poly_mul_crlev_a_to_b_freq(
    std::vector<uint64_t>& out_a, const std::vector<uint64_t>& poly,
    const CRLEV& lev, CRLWEContext& ctx, std::vector<double>& out_b_limb_freqs,
    uint64_t& out_limb_bits, uint64_t& out_limb_count)
{
  assert(poly.size() == ctx.N);
  const CRLEVFFTCache& cache = ensure_crlev_fft_cache(lev, ctx);
  g_poly_mul_crlev_ws.ensure(ctx.N, lev.L, cache.freq_size);
  PolyMulCRLEVWorkspace& ws = g_poly_mul_crlev_ws;
  ws.ensure_extra_limbs(cache.limb_count);
  std::fill(ws.extra_limb_freqs.begin(), ws.extra_limb_freqs.end(), 0.0);

  decompose_centered_profiled(ws.digit_ptrs.data(), poly.data(), ctx.N,
                              ctx.logq, lev.L, lev.logB);
  for (uint64_t j = 0; j < lev.L; ++j)
    ctx.poly.fft().forward_signed_poly(digit_freq_ptr(ws, j), ws.digits[j].data());

  out_a.assign(ctx.N, 0);
  for (uint64_t limb = 0; limb < cache.limb_count; ++limb)
  {
    std::fill(ws.acc_a.begin(), ws.acc_a.end(), 0.0);
    std::fill(ws.acc_b.begin(), ws.acc_b.end(), 0.0);
    if (fused_pointwise_enabled())
    {
      pointwise_accumulate_crlev_limb(ws.acc_a.data(), ws.acc_b.data(),
                                      ws.digit_freqs.data(), lev.L, cache,
                                      limb);
    }
    else
    {
      for (uint64_t j = 0; j < lev.L; ++j)
      {
        const double* d = digit_freq_ptr(ws, j);
        ctx.poly.fft().pointwise_mul_add_pair(
            ws.acc_a.data(), ws.acc_b.data(), d,
            cache.spectra.data() + cache_offset(cache, j, 0, limb),
            cache.spectra.data() + cache_offset(cache, j, 1, limb));
      }
    }
    std::memcpy(extra_limb_freq_ptr(ws, limb), ws.acc_b.data(),
                sizeof(double) * cache.freq_size * 2);
    if (cache.approximate)
    {
      ctx.poly.fft().inverse_fold_add_mod_2_64_approx(
          out_a.data(), ws.acc_a.data(), RingType::Cyclic,
          cache_limb_shift(cache, limb));
    }
    else
    {
      ctx.poly.fft().inverse_fold_add(out_a.data(), ws.acc_a.data(),
                               cache_limb_shift(cache, limb), RingType::Cyclic);
    }
  }

  out_b_limb_freqs = ws.extra_limb_freqs;
  out_limb_bits = cache.limb_bits;
  out_limb_count = cache.limb_count;
}

void crlwe_poly_mul_crlev_pair_to_with_extra_a_freq(
    CRLWECiphertext& out, const std::vector<uint64_t>& poly0, const CRLEV& lev0,
    const std::vector<uint64_t>& poly1, const CRLEV& lev1,
    const std::vector<double>& extra_a_limb_freqs, uint64_t extra_limb_bits,
    uint64_t extra_limb_count, CRLWEContext& ctx)
{
  assert(poly0.size() == ctx.N && poly1.size() == ctx.N);
  const CRLEVFFTCache& cache0 = ensure_crlev_fft_cache(lev0, ctx);
  const CRLEVFFTCache& cache1 = ensure_crlev_fft_cache(lev1, ctx);
  assert(cache0.freq_size == cache1.freq_size);
  assert(cache0.limb_bits == cache1.limb_bits);
  assert(cache0.limb_count == cache1.limb_count);
  assert(extra_limb_bits == cache0.limb_bits);
  assert(extra_limb_count == cache0.limb_count);
  assert(extra_a_limb_freqs.size() ==
         static_cast<std::size_t>(cache0.limb_count) * cache0.freq_size * 2);

  g_poly_mul_crlev_ws.ensure(ctx.N, lev0.L, cache0.freq_size);
  g_poly_mul_crlev_ws.ensure_secondary(lev1.L);
  PolyMulCRLEVWorkspace& ws = g_poly_mul_crlev_ws;

  decompose_centered_profiled(ws.digit_ptrs.data(), poly0.data(), ctx.N,
                              ctx.logq, lev0.L, lev0.logB);
  for (uint64_t j = 0; j < lev0.L; ++j)
    ctx.poly.fft().forward_signed_poly(digit_freq_ptr(ws, j), ws.digits[j].data());

  decompose_centered_profiled(ws.digit_secondary_ptrs.data(), poly1.data(),
                              ctx.N, ctx.logq, lev1.L, lev1.logB);
  for (uint64_t j = 0; j < lev1.L; ++j)
    ctx.poly.fft().forward_signed_poly(digit_secondary_freq_ptr(ws, j),
                                ws.digits_secondary[j].data());

  crlwe_ensure_shape(out, ctx.N);
  crlwe_zero_inplace(out);
  for (uint64_t limb = 0; limb < cache0.limb_count; ++limb)
  {
    std::fill(ws.acc_a.begin(), ws.acc_a.end(), 0.0);
    std::fill(ws.acc_b.begin(), ws.acc_b.end(), 0.0);
    if (fused_pointwise_enabled())
    {
      pointwise_accumulate_crlev_limb(ws.acc_a.data(), ws.acc_b.data(),
                                      ws.digit_freqs.data(), lev0.L, cache0,
                                      limb);
      pointwise_accumulate_crlev_limb(ws.acc_a.data(), ws.acc_b.data(),
                                      ws.digit_secondary_freqs.data(), lev1.L,
                                      cache1, limb);
    }
    else
    {
      for (uint64_t j = 0; j < lev0.L; ++j)
      {
        const double* d = digit_freq_ptr(ws, j);
        ctx.poly.fft().pointwise_mul_add_pair(
            ws.acc_a.data(), ws.acc_b.data(), d,
            cache0.spectra.data() + cache_offset(cache0, j, 0, limb),
            cache0.spectra.data() + cache_offset(cache0, j, 1, limb));
      }
      for (uint64_t j = 0; j < lev1.L; ++j)
      {
        const double* d = digit_secondary_freq_ptr(ws, j);
        ctx.poly.fft().pointwise_mul_add_pair(
            ws.acc_a.data(), ws.acc_b.data(), d,
            cache1.spectra.data() + cache_offset(cache1, j, 0, limb),
            cache1.spectra.data() + cache_offset(cache1, j, 1, limb));
      }
    }

    const double* extra =
        extra_a_limb_freqs.data() +
        static_cast<std::size_t>(limb) * cache0.freq_size * 2;
    for (std::size_t i = 0; i < cache0.freq_size * 2; ++i)
      ws.acc_a[i] += extra[i];

    if (cache0.approximate)
    {
      ctx.poly.fft().inverse_fold_add_pair_mod_2_64_approx(
          out.a.data(), out.b.data(), ws.acc_a.data(), ws.acc_b.data(),
          RingType::Cyclic, cache_limb_shift(cache0, limb));
    }
    else
    {
      ctx.poly.fft().inverse_fold_add_pair(out.a.data(), out.b.data(), ws.acc_a.data(),
                                    ws.acc_b.data(), cache_limb_shift(cache0, limb),
                                    RingType::Cyclic);
    }
  }
}

CRLWECiphertext crlwe_external_product(const CRLWECiphertext& in,
                                       const CRGSW& gsw, CRLWEContext& ctx)
{
  CRLWECiphertext out;
  crlwe_external_product_to(out, in, gsw, ctx);
  return out;
}

void crlwe_external_product_to(CRLWECiphertext& out, const CRLWECiphertext& in,
                               const CRGSW& gsw, CRLWEContext& ctx)
{
  assert(gsw.L == gsw.a.L && gsw.L == gsw.b.L);
  assert(gsw.logB == gsw.a.logB && gsw.logB == gsw.b.logB);

  crlwe_poly_mul_crlev_pair_to(out, in.a, gsw.a, in.b, gsw.b, ctx);
}

CRLWECiphertext crlwe_mul_rgsw_fft(const CRLWECiphertext& in,
                                   const RGSW_FFT& gsw_fft, CRLWEContext& ctx)
{
  assert(gsw_fft.a != nullptr && gsw_fft.b != nullptr);
  CRGSW view;
  view.L = gsw_fft.L;
  view.logB = gsw_fft.logB;
  view.a.L = gsw_fft.a->L;
  view.a.logB = gsw_fft.a->logB;
  view.a.fft_cache = gsw_fft.a;
  view.b.L = gsw_fft.b->L;
  view.b.logB = gsw_fft.b->logB;
  view.b.fft_cache = gsw_fft.b;
  return crlwe_external_product(in, view, ctx);
}

CRLWECiphertext crlwe_mul_crlev_with_rlk(const CRLWECiphertext& in,
                                         const CRLEV& lev, const CRLEV& rlk,
                                         CRLWEContext& ctx)
{
  CRLWECiphertext out;
  crlwe_mul_crlev_with_rlk_to(out, in, lev, rlk, ctx);
  return out;
}

void crlwe_mul_crlev_with_rlk_to(CRLWECiphertext& out,
                                 const CRLWECiphertext& in, const CRLEV& lev,
                                 const CRLEV& rlk, CRLWEContext& ctx)
{
  assert(in.a.size() == ctx.N && in.b.size() == ctx.N);

  if (delayed_rlk_freq_add_enabled())
  {
    const CRLEVFFTCache& lev_cache = ensure_crlev_fft_cache(lev, ctx);
    const CRLEVFFTCache& rlk_cache = ensure_crlev_fft_cache(rlk, ctx);
    if (lev_cache.freq_size == rlk_cache.freq_size &&
        lev_cache.limb_bits == rlk_cache.limb_bits &&
        lev_cache.limb_count == rlk_cache.limb_count &&
        lev_cache.approximate == rlk_cache.approximate)
    {
      g_crlwe_rlk_ws.ensure(ctx.N, lev_cache.freq_size, lev_cache.limb_count);
      CRLWERLKWorkspace& ws = g_crlwe_rlk_ws;
      uint64_t temp_limb_bits = 0;
      uint64_t temp_limb_count = 0;
      crlwe_poly_mul_crlev_a_to_b_freq(ws.temp_a, in.a, lev, ctx,
                                       ws.temp_b_limb_freqs, temp_limb_bits,
                                       temp_limb_count);
      crlwe_poly_mul_crlev_pair_to_with_extra_a_freq(
          out, ws.temp_a, rlk, in.b, lev, ws.temp_b_limb_freqs, temp_limb_bits,
          temp_limb_count, ctx);
      return;
    }
  }

  CRLWECiphertext temp;
  temp.a.assign(ctx.N, 0);
  temp.b.assign(ctx.N, 0);
  crlwe_poly_mul_crlev_addto(temp, in.a, lev, ctx);
  crlwe_poly_mul_crlev_pair_to(out, temp.a, rlk, in.b, lev, ctx);
  for (std::size_t i = 0; i < ctx.N; ++i)
    out.a[i] = pow2::add64(out.a[i], temp.b[i], ctx.logq);
}

CRLEV crlev_mul_crgsw(const CRLEV& in, const CRGSW& gsw, CRLWEContext& ctx)
{
  CRLEV out;
  crlev_mul_crgsw_to(out, in, gsw, ctx);
  return out;
}

void crlev_mul_crgsw_to(CRLEV& out, const CRLEV& in, const CRGSW& gsw,
                        CRLWEContext& ctx)
{
  crlev_ensure_shape(out, ctx.N, in.L, in.logB);
  crlev_drop_fft_cache(out);
  for (uint64_t i = 0; i < in.L; ++i)
    crlwe_external_product_to(out.samples[i], in.samples[i], gsw, ctx);
  crlev_precompute_fft(out, ctx);
}

CRLEV crlev_mul_crlev_with_rlk(const CRLEV& in, const CRLEV& lev,
                               const CRLEV& rlk, CRLWEContext& ctx)
{
  CRLEV out;
  crlev_mul_crlev_with_rlk_to(out, in, lev, rlk, ctx);
  return out;
}

void crlev_mul_crlev_with_rlk_to(CRLEV& out, const CRLEV& in,
                                 const CRLEV& lev, const CRLEV& rlk,
                                 CRLWEContext& ctx)
{
  crlev_ensure_shape(out, ctx.N, in.L, in.logB);
  crlev_drop_fft_cache(out);
  for (uint64_t i = 0; i < in.L; ++i)
    crlwe_mul_crlev_with_rlk_to(out.samples[i], in.samples[i], lev, rlk, ctx);
  crlev_precompute_fft(out, ctx);
}
