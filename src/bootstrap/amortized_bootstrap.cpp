#include "amortized_bootstrap.h"

#include "crlwe_fft_ops.h"
#include "crlwe_frontend.h"
#include "crlwe_keygen.h"
#include "crlwe_keyswitch.h"
#include "crlwe_shape.h"
#include "incomplete_ntt.h"
#include "gadget_decompose.h"
#include "number_theory.h"
#include "poly_ops.h"
#include "pow2_arith.h"
#include "random.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <numeric>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace
{

using U128 = pow2::U128;

std::vector<uint64_t> fft128_limb_widths();
std::vector<uint64_t> make_limb_shifts(const std::vector<uint64_t>& widths);

uint64_t& stage0_q0_bits_ref()
{
  static uint64_t bits = 128;
  return bits;
}

uint64_t stage0_q0_bits()
{
  return stage0_q0_bits_ref();
}

void set_stage0_q0_bits(uint64_t bits)
{
  if (bits < 65 || bits > 128)
    throw std::runtime_error("stage0_q0_bits must be in [65,128]");
  stage0_q0_bits_ref() = bits;
}

U128 u128_from_torus64_signed(uint64_t x)
{
  return U128{x, (x >> 63) != 0 ? ~0ULL : 0};
}

U128 lshr_u128(U128 x, uint64_t shift)
{
  if (shift >= 128) return U128{0, 0};
  if (shift == 0) return x;
  if (shift >= 64) return U128{x.hi >> (shift - 64), 0};
  return U128{(x.lo >> shift) | (x.hi << (64 - shift)), x.hi >> shift};
}

U128 random_u128_top_aligned(uint64_t bits)
{
  assert(bits > 0 && bits <= 128);
  U128 x{rnd::uniform_u64(), rnd::uniform_u64()};
  if (bits == 128) return x;
  const uint64_t pad = 128 - bits;
  return pow2::shl128(lshr_u128(x, pad), pad);
}

U128 shl_u64_to_u128(uint64_t x, uint64_t shift)
{
  return pow2::shl128(U128{x, 0}, shift);
}

inline U128 add_shifted_u64(U128 acc, uint64_t x, uint64_t shift)
{
  if (shift >= 128) return acc;
  U128 term;
  if (shift == 0)
  {
    term = U128{x, 0};
  }
  else if (shift >= 64)
  {
    term = U128{0, x << (shift - 64)};
  }
  else
  {
    term = U128{x << shift, x >> (64 - shift)};
  }
  return pow2::add128(acc, term);
}

inline U128 add_shifted_i64_mod128(U128 acc, uint64_t x, uint64_t shift)
{
  if (shift >= 128) return acc;
  const U128 signed_x = (x >> 63) != 0 ? U128{x, ~0ULL} : U128{x, 0};
  return pow2::add128(acc, pow2::shl128(signed_x, shift));
}

inline U128 mul128_u64(U128 a, uint64_t b)
{
  const unsigned __int128 lo_prod =
      static_cast<unsigned __int128>(a.lo) * b;
  return U128{static_cast<uint64_t>(lo_prod),
              static_cast<uint64_t>(lo_prod >> 64) + a.hi * b};
}

inline U128 mul128_scalar(U128 a, U128 scalar)
{
  return scalar.hi == 0 ? mul128_u64(a, scalar.lo)
                        : pow2::mul128(a, scalar);
}

inline void add_shifted_i64_mod128_to(U128* out, const uint64_t* in,
                                      std::size_t n, uint64_t shift)
{
  if (shift >= 128) return;
  if (shift == 0)
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      const uint64_t x = in[i];
      const uint64_t sign = uint64_t(0) - (x >> 63);
      const uint64_t old_lo = out[i].lo;
      out[i].lo = old_lo + x;
      out[i].hi += sign + static_cast<uint64_t>(out[i].lo < old_lo);
    }
    return;
  }
  if (shift == 64)
  {
    for (std::size_t i = 0; i < n; ++i) out[i].hi += in[i];
    return;
  }
  if (shift > 64)
  {
    const uint64_t left = shift - 64;
    for (std::size_t i = 0; i < n; ++i) out[i].hi += in[i] << left;
    return;
  }

  const uint64_t right = 64 - shift;
  for (std::size_t i = 0; i < n; ++i)
  {
    const uint64_t x = in[i];
    const uint64_t sign = uint64_t(0) - (x >> 63);
    const uint64_t term_lo = x << shift;
    const uint64_t term_hi = (sign << shift) | (x >> right);
    const uint64_t old_lo = out[i].lo;
    out[i].lo = old_lo + term_lo;
    out[i].hi += term_hi + static_cast<uint64_t>(out[i].lo < old_lo);
  }
}

inline U128 shifted_i64_mod128(uint64_t x, uint64_t shift)
{
  if (shift >= 128) return U128{0, 0};
  const uint64_t sign = uint64_t(0) - (x >> 63);
  if (shift == 0) return U128{x, sign};
  if (shift == 64) return U128{0, x};
  if (shift > 64) return U128{0, x << (shift - 64)};

  const uint64_t right = 64 - shift;
  return U128{x << shift, (sign << shift) | (x >> right)};
}

inline void set_shifted_i64_mod128_to(U128* out, const uint64_t* in,
                                      std::size_t n, uint64_t shift)
{
  if (shift >= 128)
  {
    std::fill_n(out, n, U128{0, 0});
    return;
  }
  if (shift == 0)
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      const uint64_t x = in[i];
      out[i] = U128{x, uint64_t(0) - (x >> 63)};
    }
    return;
  }
  if (shift == 64)
  {
    for (std::size_t i = 0; i < n; ++i) out[i] = U128{0, in[i]};
    return;
  }
  if (shift > 64)
  {
    const uint64_t left = shift - 64;
    for (std::size_t i = 0; i < n; ++i) out[i] = U128{0, in[i] << left};
    return;
  }

  const uint64_t right = 64 - shift;
  for (std::size_t i = 0; i < n; ++i)
  {
    const uint64_t x = in[i];
    const uint64_t sign = uint64_t(0) - (x >> 63);
    out[i] = U128{x << shift, (sign << shift) | (x >> right)};
  }
}

inline void set_neg_shifted_i64_mod128_to(U128* out, const uint64_t* in,
                                          std::size_t n, uint64_t shift)
{
  if (shift >= 128)
  {
    std::fill_n(out, n, U128{0, 0});
    return;
  }
  if (shift == 0)
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      const uint64_t x = in[i];
      const uint64_t sign = uint64_t(0) - (x >> 63);
      out[i] = U128{uint64_t(0) - x,
                    uint64_t(0) - sign - static_cast<uint64_t>(x != 0)};
    }
    return;
  }
  if (shift == 64)
  {
    for (std::size_t i = 0; i < n; ++i) out[i] = U128{0, uint64_t(0) - in[i]};
    return;
  }
  if (shift > 64)
  {
    const uint64_t left = shift - 64;
    for (std::size_t i = 0; i < n; ++i)
      out[i] = U128{0, uint64_t(0) - (in[i] << left)};
    return;
  }

  const uint64_t right = 64 - shift;
  for (std::size_t i = 0; i < n; ++i)
  {
    const uint64_t x = in[i];
    const uint64_t sign = uint64_t(0) - (x >> 63);
    const uint64_t term_lo = x << shift;
    const uint64_t term_hi = (sign << shift) | (x >> right);
    out[i] = U128{uint64_t(0) - term_lo,
                  uint64_t(0) - term_hi -
                      static_cast<uint64_t>(term_lo != 0)};
  }
}

inline void sub_shifted_i64_mod128_to(U128* out, const uint64_t* in,
                                      std::size_t n, uint64_t shift)
{
  if (shift >= 128) return;
  if (shift == 0)
  {
    for (std::size_t i = 0; i < n; ++i)
    {
      const uint64_t x = in[i];
      const uint64_t sign = uint64_t(0) - (x >> 63);
      const uint64_t old_lo = out[i].lo;
      out[i].lo = old_lo - x;
      out[i].hi -= sign + static_cast<uint64_t>(old_lo < x);
    }
    return;
  }
  if (shift == 64)
  {
    for (std::size_t i = 0; i < n; ++i) out[i].hi -= in[i];
    return;
  }
  if (shift > 64)
  {
    const uint64_t left = shift - 64;
    for (std::size_t i = 0; i < n; ++i) out[i].hi -= in[i] << left;
    return;
  }

  const uint64_t right = 64 - shift;
  for (std::size_t i = 0; i < n; ++i)
  {
    const uint64_t x = in[i];
    const uint64_t sign = uint64_t(0) - (x >> 63);
    const uint64_t term_lo = x << shift;
    const uint64_t term_hi = (sign << shift) | (x >> right);
    const uint64_t old_lo = out[i].lo;
    out[i].lo = old_lo - term_lo;
    out[i].hi -= term_hi + static_cast<uint64_t>(old_lo < term_lo);
  }
}

uint64_t high64(U128 x)
{
  return x.hi;
}

uint64_t limb_bits128_at_shift(U128 x, uint64_t shift, uint64_t bits)
{
  assert(bits > 0 && bits <= 52);
  if (shift >= 128) return 0;
  const unsigned __int128 v =
      (static_cast<unsigned __int128>(x.hi) << 64) | x.lo;
  const unsigned __int128 mask = (static_cast<unsigned __int128>(1) << bits) - 1;
  return static_cast<uint64_t>((v >> shift) & mask);
}

struct BootstrapProfile
{
  static constexpr std::size_t kStageCount = 4;
  uint64_t stage_calls[kStageCount] = {0, 0, 0, 0};
  double stage_wall_ms[kStageCount] = {0.0, 0.0, 0.0, 0.0};
};

thread_local int g_profile_stage = -1;

BootstrapProfile& boot_profile()
{
  static BootstrapProfile profile;
  return profile;
}

double ms_between(const std::chrono::high_resolution_clock::time_point& start,
                  const std::chrono::high_resolution_clock::time_point& end)
{
  return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
             end - start)
      .count();
}

int current_profile_stage()
{
  return (g_profile_stage >= 0 &&
          g_profile_stage < static_cast<int>(BootstrapProfile::kStageCount))
             ? g_profile_stage
             : -1;
}

[[maybe_unused]] bool force_avx2_enabled()
{
  static const bool enabled = [] {
    const char* env = std::getenv("FFT64_FORCE_AVX2");
    return env != nullptr && env[0] == '1';
  }();
  return enabled;
}

#if defined(__AVX512F__)
inline __m512d complex_mul_4_avx512(__m512d lhs, __m512d rhs)
{
  const __m512d lhs_re = _mm512_movedup_pd(lhs);
  const __m512d lhs_im = _mm512_shuffle_pd(lhs, lhs, 0xff);
  const __m512d rhs_swap = _mm512_shuffle_pd(rhs, rhs, 0x55);
  return _mm512_fmaddsub_pd(lhs_re, rhs, _mm512_mul_pd(lhs_im, rhs_swap));
}

inline void complex_mul_add_pair_4_avx512(__m512d lhs, __m512d rhs0,
                                          __m512d rhs1, __m512d& acc0,
                                          __m512d& acc1)
{
  const __m512d lhs_re = _mm512_movedup_pd(lhs);
  const __m512d lhs_im = _mm512_shuffle_pd(lhs, lhs, 0xff);
  const __m512d rhs0_swap = _mm512_shuffle_pd(rhs0, rhs0, 0x55);
  const __m512d rhs1_swap = _mm512_shuffle_pd(rhs1, rhs1, 0x55);
  acc0 = _mm512_add_pd(
      acc0, _mm512_fmaddsub_pd(lhs_re, rhs0,
                               _mm512_mul_pd(lhs_im, rhs0_swap)));
  acc1 = _mm512_add_pd(
      acc1, _mm512_fmaddsub_pd(lhs_re, rhs1,
                               _mm512_mul_pd(lhs_im, rhs1_swap)));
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

inline void complex_mul_add_pair_2_avx2(__m256d lhs, __m256d rhs0,
                                        __m256d rhs1, __m256d& acc0,
                                        __m256d& acc1)
{
  const __m256d lhs_re = _mm256_permute_pd(lhs, 0x0);
  const __m256d lhs_im = _mm256_permute_pd(lhs, 0xf);
  const __m256d rhs0_swap = _mm256_permute_pd(rhs0, 0x5);
  const __m256d rhs1_swap = _mm256_permute_pd(rhs1, 0x5);
  acc0 = _mm256_add_pd(
      acc0, _mm256_fmaddsub_pd(lhs_re, rhs0,
                               _mm256_mul_pd(lhs_im, rhs0_swap)));
  acc1 = _mm256_add_pd(
      acc1, _mm256_fmaddsub_pd(lhs_re, rhs1,
                               _mm256_mul_pd(lhs_im, rhs1_swap)));
}
#endif

struct ScopedProfileStage
{
  int old_stage = -1;
  int stage = -1;
  std::chrono::high_resolution_clock::time_point start;

  explicit ScopedProfileStage(int stage_)
  {
    old_stage = g_profile_stage;
    g_profile_stage = stage_;
    stage = current_profile_stage();
    start = std::chrono::high_resolution_clock::now();
  }

  ~ScopedProfileStage()
  {
    BootstrapProfile& p = boot_profile();
    p.stage_calls[stage] += 1;
    p.stage_wall_ms[stage] +=
        ms_between(start, std::chrono::high_resolution_clock::now());
    g_profile_stage = old_stage;
  }
};

struct ScopedCRLWESplitOverride
{
  CRLWEContext& ctx;
  uint64_t old = 0;

  ScopedCRLWESplitOverride(CRLWEContext& ctx_, uint64_t split_count)
      : ctx(ctx_), old(ctx_.fft_split_count_override)
  {
    if (split_count != 0) ctx.fft_split_count_override = split_count;
  }

  ~ScopedCRLWESplitOverride() { ctx.fft_split_count_override = old; }
};

void crlwe128_ensure_shape(CRLWE128Ciphertext& ct, std::size_t n)
{
  if (ct.a.size() != n) ct.a.resize(n);
  if (ct.b.size() != n) ct.b.resize(n);
}

void crlwe128_zero_inplace(CRLWE128Ciphertext& ct)
{
  std::fill(ct.a.begin(), ct.a.end(), U128{0, 0});
  std::fill(ct.b.begin(), ct.b.end(), U128{0, 0});
}

void crlev128_ensure_shape(CRLEV128& lev, std::size_t n, uint64_t L,
                           uint64_t logB)
{
  lev.L = L;
  lev.logB = logB;
  lev.samples.resize(L);
  for (CRLWE128Ciphertext& sample : lev.samples) crlwe128_ensure_shape(sample, n);
}

void poly_mul_cyclic_u128_secret_fft_to(std::vector<U128>& out,
                                        const std::vector<U128>& lhs,
                                        const CRLWEKey& key)
{
  assert(key.ctx != nullptr);
  CRLWEContext& ctx = *key.ctx;
  assert(lhs.size() == ctx.N);
  assert(key.z.size() == ctx.N);
  assert(key.z_fft.params.N == ctx.N);
  assert(key.z_fft.params.freq_size == ctx.poly.freq_size());
  assert(!key.z_fft.spectra.empty());

  const std::vector<uint64_t> widths = fft128_limb_widths();
  const std::vector<uint64_t> shifts = make_limb_shifts(widths);
  const std::size_t freq_words = ctx.poly.freq_size() * 2;

  out.assign(ctx.N, U128{0, 0});
  std::vector<uint64_t> limb(ctx.N);
  std::vector<uint64_t> folded(ctx.N);
  std::vector<double> limb_freq(freq_words);
  std::vector<double> product_freq(freq_words);

  for (std::size_t limb_idx = 0; limb_idx < widths.size(); ++limb_idx)
  {
    const uint64_t shift = shifts[limb_idx];
    const uint64_t bits = widths[limb_idx];
    for (std::size_t i = 0; i < ctx.N; ++i)
      limb[i] = limb_bits128_at_shift(lhs[i], shift, bits);

    ctx.poly.fft().forward_unsigned_poly_bits(limb_freq.data(), limb.data(), bits);
    std::fill(product_freq.begin(), product_freq.end(), 0.0);
    ctx.poly.fft().pointwise_mul_add(product_freq.data(), limb_freq.data(),
                                     key.z_fft.split_ptr(0));

    std::fill(folded.begin(), folded.end(), 0);
    ctx.poly.fft().inverse_fold_add_mod_2_64_approx(
        folded.data(), product_freq.data(), RingType::Cyclic);
    add_shifted_i64_mod128_to(out.data(), folded.data(), ctx.N, shift);
  }
}

void poly_mul_cyclic_u128_secret_to(std::vector<U128>& out,
                                    const std::vector<U128>& lhs,
                                    const CRLWEKey& key)
{
  poly_mul_cyclic_u128_secret_fft_to(out, lhs, key);
}

void poly_automorphism_cyclic_u128_to(std::vector<U128>& out,
                                      const std::vector<U128>& in, uint64_t t)
{
  const std::size_t n = in.size();
  assert(n > 0);
  if (out.size() != n) out.resize(n);
  t %= n;
  assert(t != 0);
  if (std::gcd<uint64_t>(t, static_cast<uint64_t>(n)) != 1)
    std::fill(out.begin(), out.end(), U128{0, 0});
  for (std::size_t i = 0; i < n; ++i) out[(i * t) % n] = in[i];
}

void crlwe128_add_plain_inplace(CRLWE128Ciphertext& ct,
                                const std::vector<U128>& msg)
{
  assert(ct.b.size() == msg.size());
  for (std::size_t i = 0; i < msg.size(); ++i)
    ct.b[i] = pow2::add128(ct.b[i], msg[i]);
}

CRLWE128Ciphertext crlwe128_encrypt_poly(const std::vector<U128>& message,
                                         CRLWEKey& key)
{
  assert(key.ctx != nullptr);
  CRLWEContext& ctx = *key.ctx;
  assert(message.size() == ctx.N);
  CRLWE128Ciphertext ct;
  ct.a.resize(ctx.N);
  ct.b.assign(ctx.N, U128{0, 0});
  for (U128& x : ct.a) x = random_u128_top_aligned(stage0_q0_bits());
  poly_mul_cyclic_u128_secret_to(ct.b, ct.a, key);
  crlwe128_add_plain_inplace(ct, message);
  return ct;
}

std::vector<U128> kdm_plain128_for_monomial(CRLWEKey& key, U128 u,
                                            uint64_t power)
{
  CRLWEContext& ctx = *key.ctx;
  std::vector<U128> out(ctx.N, U128{0, 0});
  for (std::size_t i = 0; i < ctx.N; ++i)
  {
    if (key.z[i] == 0) continue;
    const std::size_t dst = (i + power) % ctx.N;
    if (key.z[i] == 1)
      out[dst] = pow2::sub128(out[dst], u);
    else if (key.z[i] == ~0ULL)
      out[dst] = pow2::add128(out[dst], u);
    else
      out[dst] = pow2::sub128(out[dst], pow2::mul128(U128{key.z[i], 0}, u));
  }
  return out;
}

CRLWE128Ciphertext crlwe128_encrypt_monomial(U128 u, uint64_t power,
                                             CRLWEKey& key)
{
  CRLWEContext& ctx = *key.ctx;
  std::vector<U128> msg(ctx.N, U128{0, 0});
  msg[power % ctx.N] = u;
  return crlwe128_encrypt_poly(msg, key);
}

CRGSW128 crgsw128_encrypt_monomial(uint64_t power, uint64_t L, uint64_t logB,
                                   CRLWEKey& key)
{
  assert(L > 0 && logB > 0 && L * logB <= stage0_q0_bits());
  CRLWEContext& ctx = *key.ctx;
  const uint64_t ignore = 128 - L * logB;
  CRGSW128 gsw;
  gsw.L = L;
  gsw.logB = logB;
  gsw.a.L = gsw.b.L = L;
  gsw.a.logB = gsw.b.logB = logB;
  gsw.a.samples.reserve(L);
  gsw.b.samples.reserve(L);
  for (uint64_t j = 0; j < L; ++j)
  {
    const U128 u = shl_u64_to_u128(1, ignore + j * logB);
    gsw.a.samples.push_back(crlwe128_encrypt_poly(
        kdm_plain128_for_monomial(key, u, power), key));
    gsw.b.samples.push_back(crlwe128_encrypt_monomial(u, power, key));
  }
  (void)ctx;
  return gsw;
}

std::vector<CRGSW128> cr_bsk128_keygen(const std::vector<uint64_t>& s,
                                       uint64_t L, uint64_t logB,
                                       CRLWEKey& key)
{
  std::vector<CRGSW128> out;
  out.reserve(s.size());
  for (uint64_t si : s)
    out.push_back(crgsw128_encrypt_monomial(si % key.ctx->N, L, logB, key));
  return out;
}

std::size_t cache128_offset(const CRLEV128FFTCache& cache, uint64_t sample,
                            uint64_t component, uint64_t limb)
{
  return (((static_cast<std::size_t>(sample) * 2 + component) *
               cache.limb_count +
           limb) *
          cache.freq_size * 2);
}

void fft_forward_u128_limb_at_shift(FFTPolyMultiplier& fft, double* out,
                                    const std::vector<U128>& in,
                                    uint64_t shift, uint64_t limb_bits,
                                    std::vector<uint64_t>& tmp)
{
  if (tmp.size() != in.size()) tmp.resize(in.size());
  for (std::size_t i = 0; i < in.size(); ++i)
    tmp[i] = limb_bits128_at_shift(in[i], shift, limb_bits);
  fft.forward_unsigned_poly_bits(out, tmp.data(), limb_bits);
}

uint64_t fft128_limb_bits()
{
  static const uint64_t bits = [] {
    if (const char* env = std::getenv("FFT128_LIMB_BITS"))
    {
      const uint64_t forced = std::strtoull(env, nullptr, 10);
      if (forced >= 10 && forced <= 52) return forced;
    }
    return uint64_t{19};
  }();
  return bits;
}

std::vector<uint64_t> parse_fft128_limb_plan()
{
  const char* env = std::getenv("FFT128_LIMB_PLAN");
  if (env == nullptr || env[0] == '\0') return {};

  std::vector<uint64_t> widths;
  std::stringstream ss(env);
  std::string item;
  uint64_t total = 0;
  while (std::getline(ss, item, ','))
  {
    if (item.empty()) throw std::runtime_error("empty FFT128_LIMB_PLAN item");
    const uint64_t bits = static_cast<uint64_t>(std::stoull(item));
    if (bits < 10 || bits > 52)
      throw std::runtime_error("FFT128_LIMB_PLAN widths must be in [10,52]");
    widths.push_back(bits);
    total += bits;
    if (total > stage0_q0_bits())
      throw std::runtime_error("FFT128_LIMB_PLAN exceeds stage0_q0_bits");
  }
  if (widths.empty() || total != stage0_q0_bits())
    throw std::runtime_error("FFT128_LIMB_PLAN must sum to stage0_q0_bits");
  return widths;
}

std::vector<uint64_t> fft128_limb_widths()
{
  std::vector<uint64_t> plan = parse_fft128_limb_plan();
  if (!plan.empty()) return plan;

  const uint64_t bits = fft128_limb_bits();
  const uint64_t q0_bits = stage0_q0_bits();
  const uint64_t count = (q0_bits + bits - 1) / bits;
  std::vector<uint64_t> uniform(count, bits);
  const uint64_t used_before_last = bits * (count - 1);
  uniform.back() = q0_bits - used_before_last;
  return uniform;
}

std::vector<uint64_t> make_limb_shifts(const std::vector<uint64_t>& widths)
{
  std::vector<uint64_t> shifts(widths.size(), 0);
  uint64_t total = 0;
  for (uint64_t width : widths) total += width;
  const uint64_t low_padding = 128 - total;
  uint64_t shift = low_padding;
  for (std::size_t i = 0; i < widths.size(); ++i)
  {
    shifts[i] = shift;
    shift += widths[i];
  }
  return shifts;
}

const CRLEV128FFTCache& ensure_crlev128_fft_cache(const CRLEV128& lev,
                                                  CRLWEContext& ctx)
{
  const std::vector<uint64_t> limb_widths = fft128_limb_widths();
  const std::vector<uint64_t> limb_shifts = make_limb_shifts(limb_widths);
  const uint64_t limb_bits = fft128_limb_bits();
  const uint64_t limb_count = static_cast<uint64_t>(limb_widths.size());
  if (lev.fft_cache && lev.fft_cache->N == ctx.N &&
      lev.fft_cache->fft_size == ctx.poly.fft().fft_size() &&
      lev.fft_cache->freq_size == ctx.poly.fft().freq_size() &&
      lev.fft_cache->L == lev.L && lev.fft_cache->logB == lev.logB &&
      lev.fft_cache->limb_count == limb_count &&
      lev.fft_cache->limb_bit_widths == limb_widths &&
      lev.fft_cache->limb_shifts == limb_shifts)
    return *lev.fft_cache;
  auto cache = std::make_shared<CRLEV128FFTCache>();
  cache->N = ctx.N;
  cache->fft_size = ctx.poly.fft().fft_size();
  cache->freq_size = ctx.poly.fft().freq_size();
  cache->L = lev.L;
  cache->logB = lev.logB;
  cache->limb_bits = limb_bits;
  cache->limb_count = limb_count;
  cache->limb_bit_widths = limb_widths;
  cache->limb_shifts = limb_shifts;
  cache->spectra.assign(static_cast<std::size_t>(lev.L) * 2 *
                            cache->limb_count * cache->freq_size * 2,
                        0.0);
  std::vector<uint64_t> tmp(ctx.N);
  for (uint64_t j = 0; j < lev.L; ++j)
  {
    assert(lev.samples[j].a.size() == ctx.N && lev.samples[j].b.size() == ctx.N);
    for (uint64_t limb = 0; limb < cache->limb_count; ++limb)
    {
      const uint64_t shift = cache->limb_shifts[limb];
      const uint64_t bits = cache->limb_bit_widths[limb];
      fft_forward_u128_limb_at_shift(
          ctx.poly.fft(),
          cache->spectra.data() + cache128_offset(*cache, j, 0, limb),
          lev.samples[j].a, shift, bits, tmp);
      fft_forward_u128_limb_at_shift(
          ctx.poly.fft(),
          cache->spectra.data() + cache128_offset(*cache, j, 1, limb),
          lev.samples[j].b, shift, bits, tmp);
    }
  }
  lev.fft_cache = std::move(cache);
  return *lev.fft_cache;
}

void crgsw128_precompute_fft(const CRGSW128& gsw, CRLWEContext& ctx)
{
  (void)ensure_crlev128_fft_cache(gsw.a, ctx);
  (void)ensure_crlev128_fft_cache(gsw.b, ctx);
}

void crlev128_precompute_fft(const CRLEV128& lev, CRLWEContext& ctx)
{
  (void)ensure_crlev128_fft_cache(lev, ctx);
}

void crlev128_drop_coefficients(CRLEV128& lev)
{
  std::vector<CRLWE128Ciphertext>().swap(lev.samples);
}

void crgsw128_drop_a_coefficients(CRGSW128& gsw)
{
  crlev128_drop_coefficients(gsw.a);
}

void crlev128_drop_fft_cache(const CRLEV128& lev)
{
  if (!lev.fft_cache) return;
  lev.fft_cache.reset();
}

void crlev128_assign_trivial_gadget(CRLEV128& out, CRLWEContext& ctx,
                                    uint64_t L, uint64_t logB)
{
  assert(L > 0 && logB > 0 && L * logB <= stage0_q0_bits());
  crlev128_ensure_shape(out, ctx.N, L, logB);
  crlev128_drop_fft_cache(out);
  const uint64_t ignore = 128 - L * logB;
  for (uint64_t j = 0; j < L; ++j)
  {
    crlwe128_zero_inplace(out.samples[j]);
    out.samples[j].b[0] = shl_u64_to_u128(1, ignore + j * logB);
  }
}

void decompose_centered_128_low64_into(uint64_t** out, const U128* in,
                                       std::size_t n, uint64_t L,
                                       uint64_t logB)
{
  assert(L * logB <= stage0_q0_bits());
  pow2::decompose_centered_128_low64(out, in, n, L, logB);
}

struct CRLWE128MulWorkspace
{
  std::size_t N = 0;
  std::size_t freq_size = 0;
  uint64_t L = 0;
  uint64_t L_secondary = 0;
  uint64_t trivial_in_L = 0;
  uint64_t trivial_in_logB = 0;
  uint64_t trivial_gsw_L = 0;
  uint64_t trivial_gsw_logB = 0;
  std::vector<std::vector<uint64_t>> digits;
  std::vector<std::vector<uint64_t>> digits_secondary;
  std::vector<uint64_t*> digit_ptrs;
  std::vector<uint64_t*> digit_secondary_ptrs;
  std::vector<U128> trivial_digits;
  std::vector<U128*> trivial_digit_ptrs;
  std::vector<U128> trivial_digit_table;
  std::vector<double> digit_freqs;
  std::vector<double> digit_secondary_freqs;
  std::vector<double> acc_a;
  std::vector<double> acc_b;
  std::vector<uint64_t> folded_a;
  std::vector<uint64_t> folded_b;

  void ensure(std::size_t n, uint64_t l, std::size_t freq)
  {
    if (N == n && L == l && freq_size == freq) return;
    N = n;
    L = l;
    L_secondary = 0;
    freq_size = freq;
    digits.assign(L, std::vector<uint64_t>(N));
    digit_ptrs.resize(L);
    for (uint64_t j = 0; j < L; ++j) digit_ptrs[j] = digits[j].data();
    digit_freqs.assign(static_cast<std::size_t>(L) * freq_size * 2, 0.0);
    acc_a.assign(freq_size * 2, 0.0);
    acc_b.assign(freq_size * 2, 0.0);
    folded_a.assign(N, 0);
    folded_b.assign(N, 0);
  }

  void ensure_secondary(uint64_t l)
  {
    if (L_secondary == l && digits_secondary.size() == l) return;
    L_secondary = l;
    digits_secondary.assign(L_secondary, std::vector<uint64_t>(N));
    digit_secondary_ptrs.resize(L_secondary);
    for (uint64_t j = 0; j < L_secondary; ++j)
      digit_secondary_ptrs[j] = digits_secondary[j].data();
    digit_secondary_freqs.assign(static_cast<std::size_t>(L_secondary) *
                                     freq_size * 2,
                                 0.0);
  }

  void ensure_trivial_digit_table(uint64_t in_l, uint64_t in_logb,
                                  uint64_t gsw_l, uint64_t gsw_logb)
  {
    if (trivial_in_L == in_l && trivial_in_logB == in_logb &&
        trivial_gsw_L == gsw_l && trivial_gsw_logB == gsw_logb &&
        trivial_digit_table.size() ==
            static_cast<std::size_t>(in_l) * gsw_l)
      return;

    trivial_in_L = in_l;
    trivial_in_logB = in_logb;
    trivial_gsw_L = gsw_l;
    trivial_gsw_logB = gsw_logb;
    trivial_digits.assign(gsw_l, U128{0, 0});
    trivial_digit_ptrs.resize(gsw_l);
    for (uint64_t j = 0; j < gsw_l; ++j)
      trivial_digit_ptrs[j] = &trivial_digits[j];
    trivial_digit_table.assign(static_cast<std::size_t>(in_l) * gsw_l,
                               U128{0, 0});

    const uint64_t in_ignore = 128 - in_l * in_logb;
    for (uint64_t gadget_index = 0; gadget_index < in_l; ++gadget_index)
    {
      std::fill(trivial_digits.begin(), trivial_digits.end(), U128{0, 0});
      const uint64_t shift = in_ignore + gadget_index * in_logb;
      const U128 scalar = shl_u64_to_u128(1, shift);
      pow2::decompose_centered_128(trivial_digit_ptrs.data(), &scalar, 1,
                                   gsw_l, gsw_logb);
      std::copy(trivial_digits.begin(), trivial_digits.end(),
                trivial_digit_table.begin() +
                    static_cast<std::size_t>(gadget_index) * gsw_l);
    }
  }

  const U128* trivial_digit_row(uint64_t gadget_index) const
  {
    return trivial_digit_table.data() +
           static_cast<std::size_t>(gadget_index) * trivial_gsw_L;
  }
};

thread_local CRLWE128MulWorkspace g_crlwe128_mul_ws;

void forward_u128_digits(CRLWEContext& ctx,
                         const std::vector<std::vector<uint64_t>>& digits,
                         std::vector<double>& freqs)
{
  const std::size_t freq_words = ctx.poly.fft().freq_size() * 2;
  for (std::size_t j = 0; j < digits.size(); ++j)
    ctx.poly.fft().forward_signed_poly(freqs.data() + j * freq_words,
                                       digits[j].data());
}

void pointwise_compute_crlev128_limb(double* acc_a, double* acc_b,
                                     const double* digit_freqs, uint64_t L,
                                     const CRLEV128FFTCache& cache,
                                     uint64_t limb)
{
  const std::size_t freq_size = cache.freq_size;
  const std::size_t freq_stride = cache.freq_size * 2;
  const double* spectra = cache.spectra.data();

  if (L == 3)
  {
    const double* d0 = digit_freqs;
    const double* d1 = digit_freqs + freq_stride;
    const double* d2 = digit_freqs + 2 * freq_stride;
    const double* ka0 = spectra + cache128_offset(cache, 0, 0, limb);
    const double* kb0 = spectra + cache128_offset(cache, 0, 1, limb);
    const double* ka1 = spectra + cache128_offset(cache, 1, 0, limb);
    const double* kb1 = spectra + cache128_offset(cache, 1, 1, limb);
    const double* ka2 = spectra + cache128_offset(cache, 2, 0, limb);
    const double* kb2 = spectra + cache128_offset(cache, 2, 1, limb);
    std::size_t i = 0;

#if defined(__AVX512F__)
    if (!force_avx2_enabled())
    {
      for (; i + 4 <= freq_size; i += 4)
      {
        const std::size_t off = i * 2;
        __m512d acc_a_v = _mm512_setzero_pd();
        __m512d acc_b_v = _mm512_setzero_pd();
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d0 + off), _mm512_loadu_pd(ka0 + off),
            _mm512_loadu_pd(kb0 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d1 + off), _mm512_loadu_pd(ka1 + off),
            _mm512_loadu_pd(kb1 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d2 + off), _mm512_loadu_pd(ka2 + off),
            _mm512_loadu_pd(kb2 + off), acc_a_v, acc_b_v);
        _mm512_storeu_pd(acc_a + off, acc_a_v);
        _mm512_storeu_pd(acc_b + off, acc_b_v);
      }
    }
#endif

#if defined(__AVX2__)
    for (; i + 2 <= freq_size; i += 2)
    {
      const std::size_t off = i * 2;
      __m256d acc_a_v = _mm256_setzero_pd();
      __m256d acc_b_v = _mm256_setzero_pd();
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d0 + off), _mm256_loadu_pd(ka0 + off),
          _mm256_loadu_pd(kb0 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d1 + off), _mm256_loadu_pd(ka1 + off),
          _mm256_loadu_pd(kb1 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d2 + off), _mm256_loadu_pd(ka2 + off),
          _mm256_loadu_pd(kb2 + off), acc_a_v, acc_b_v);
      _mm256_storeu_pd(acc_a + off, acc_a_v);
      _mm256_storeu_pd(acc_b + off, acc_b_v);
    }
#endif

    for (; i < freq_size; ++i)
    {
      const std::size_t off = i * 2;
      double a_re = 0.0;
      double a_im = 0.0;
      double b_re = 0.0;
      double b_im = 0.0;
#define FFT128_COMPUTE_L3(D, KA, KB)    \
      do                                \
      {                                 \
        const double dr = (D)[off];     \
        const double di = (D)[off + 1]; \
        a_re += dr * (KA)[off] - di * (KA)[off + 1];      \
        a_im += dr * (KA)[off + 1] + di * (KA)[off];      \
        b_re += dr * (KB)[off] - di * (KB)[off + 1];      \
        b_im += dr * (KB)[off + 1] + di * (KB)[off];      \
      } while (false)
      FFT128_COMPUTE_L3(d0, ka0, kb0);
      FFT128_COMPUTE_L3(d1, ka1, kb1);
      FFT128_COMPUTE_L3(d2, ka2, kb2);
#undef FFT128_COMPUTE_L3
      acc_a[off] = a_re;
      acc_a[off + 1] = a_im;
      acc_b[off] = b_re;
      acc_b[off + 1] = b_im;
    }
    return;
  }

  if (L == 4)
  {
    const double* d0 = digit_freqs;
    const double* d1 = digit_freqs + freq_stride;
    const double* d2 = digit_freqs + 2 * freq_stride;
    const double* d3 = digit_freqs + 3 * freq_stride;
    const double* ka0 = spectra + cache128_offset(cache, 0, 0, limb);
    const double* kb0 = spectra + cache128_offset(cache, 0, 1, limb);
    const double* ka1 = spectra + cache128_offset(cache, 1, 0, limb);
    const double* kb1 = spectra + cache128_offset(cache, 1, 1, limb);
    const double* ka2 = spectra + cache128_offset(cache, 2, 0, limb);
    const double* kb2 = spectra + cache128_offset(cache, 2, 1, limb);
    const double* ka3 = spectra + cache128_offset(cache, 3, 0, limb);
    const double* kb3 = spectra + cache128_offset(cache, 3, 1, limb);
    std::size_t i = 0;

#if defined(__AVX512F__)
    if (!force_avx2_enabled())
    {
      for (; i + 4 <= freq_size; i += 4)
      {
        const std::size_t off = i * 2;
        __m512d acc_a_v = _mm512_setzero_pd();
        __m512d acc_b_v = _mm512_setzero_pd();
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d0 + off), _mm512_loadu_pd(ka0 + off),
            _mm512_loadu_pd(kb0 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d1 + off), _mm512_loadu_pd(ka1 + off),
            _mm512_loadu_pd(kb1 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d2 + off), _mm512_loadu_pd(ka2 + off),
            _mm512_loadu_pd(kb2 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d3 + off), _mm512_loadu_pd(ka3 + off),
            _mm512_loadu_pd(kb3 + off), acc_a_v, acc_b_v);
        _mm512_storeu_pd(acc_a + off, acc_a_v);
        _mm512_storeu_pd(acc_b + off, acc_b_v);
      }
    }
#endif

#if defined(__AVX2__)
    for (; i + 2 <= freq_size; i += 2)
    {
      const std::size_t off = i * 2;
      __m256d acc_a_v = _mm256_setzero_pd();
      __m256d acc_b_v = _mm256_setzero_pd();
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d0 + off), _mm256_loadu_pd(ka0 + off),
          _mm256_loadu_pd(kb0 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d1 + off), _mm256_loadu_pd(ka1 + off),
          _mm256_loadu_pd(kb1 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d2 + off), _mm256_loadu_pd(ka2 + off),
          _mm256_loadu_pd(kb2 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d3 + off), _mm256_loadu_pd(ka3 + off),
          _mm256_loadu_pd(kb3 + off), acc_a_v, acc_b_v);
      _mm256_storeu_pd(acc_a + off, acc_a_v);
      _mm256_storeu_pd(acc_b + off, acc_b_v);
    }
#endif

    for (; i < freq_size; ++i)
    {
      const std::size_t off = i * 2;
      double a_re = 0.0;
      double a_im = 0.0;
      double b_re = 0.0;
      double b_im = 0.0;
#define FFT128_COMPUTE_L4(D, KA, KB)    \
      do                                \
      {                                 \
        const double dr = (D)[off];     \
        const double di = (D)[off + 1]; \
        a_re += dr * (KA)[off] - di * (KA)[off + 1];      \
        a_im += dr * (KA)[off + 1] + di * (KA)[off];      \
        b_re += dr * (KB)[off] - di * (KB)[off + 1];      \
        b_im += dr * (KB)[off + 1] + di * (KB)[off];      \
      } while (false)
      FFT128_COMPUTE_L4(d0, ka0, kb0);
      FFT128_COMPUTE_L4(d1, ka1, kb1);
      FFT128_COMPUTE_L4(d2, ka2, kb2);
      FFT128_COMPUTE_L4(d3, ka3, kb3);
#undef FFT128_COMPUTE_L4
      acc_a[off] = a_re;
      acc_a[off + 1] = a_im;
      acc_b[off] = b_re;
      acc_b[off + 1] = b_im;
    }
    return;
  }

  std::size_t i = 0;

#if defined(__AVX512F__)
  if (!force_avx2_enabled())
  {
    for (; i + 4 <= freq_size; i += 4)
    {
      const std::size_t off = i * 2;
      __m512d acc_a_v = _mm512_setzero_pd();
      __m512d acc_b_v = _mm512_setzero_pd();
      for (uint64_t j = 0; j < L; ++j)
      {
        const __m512d d = _mm512_loadu_pd(digit_freqs + j * freq_stride + off);
        const __m512d ka =
            _mm512_loadu_pd(spectra + cache128_offset(cache, j, 0, limb) + off);
        const __m512d kb =
            _mm512_loadu_pd(spectra + cache128_offset(cache, j, 1, limb) + off);
        acc_a_v = _mm512_add_pd(acc_a_v, complex_mul_4_avx512(d, ka));
        acc_b_v = _mm512_add_pd(acc_b_v, complex_mul_4_avx512(d, kb));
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
    __m256d acc_a_v = _mm256_setzero_pd();
    __m256d acc_b_v = _mm256_setzero_pd();
    for (uint64_t j = 0; j < L; ++j)
    {
      const __m256d d = _mm256_loadu_pd(digit_freqs + j * freq_stride + off);
      const __m256d ka =
          _mm256_loadu_pd(spectra + cache128_offset(cache, j, 0, limb) + off);
      const __m256d kb =
          _mm256_loadu_pd(spectra + cache128_offset(cache, j, 1, limb) + off);
      acc_a_v = _mm256_add_pd(acc_a_v, complex_mul_2_avx2(d, ka));
      acc_b_v = _mm256_add_pd(acc_b_v, complex_mul_2_avx2(d, kb));
    }
    _mm256_storeu_pd(acc_a + off, acc_a_v);
    _mm256_storeu_pd(acc_b + off, acc_b_v);
  }
#endif

  for (; i < freq_size; ++i)
  {
    const std::size_t off = i * 2;
    double a_re = 0.0;
    double a_im = 0.0;
    double b_re = 0.0;
    double b_im = 0.0;
    for (uint64_t j = 0; j < L; ++j)
    {
      const double* d = digit_freqs + j * freq_stride + off;
      const double dr = d[0];
      const double di = d[1];
      const double* ka = spectra + cache128_offset(cache, j, 0, limb) + off;
      const double* kb = spectra + cache128_offset(cache, j, 1, limb) + off;
      a_re += dr * ka[0] - di * ka[1];
      a_im += dr * ka[1] + di * ka[0];
      b_re += dr * kb[0] - di * kb[1];
      b_im += dr * kb[1] + di * kb[0];
    }
    acc_a[off] = a_re;
    acc_a[off + 1] = a_im;
    acc_b[off] = b_re;
    acc_b[off + 1] = b_im;
  }
}

void pointwise_compute_crlev128_pair_limb(
    double* acc_a, double* acc_b, const double* digit_freqs0, uint64_t L0,
    const CRLEV128FFTCache& cache0, const double* digit_freqs1, uint64_t L1,
    const CRLEV128FFTCache& cache1, uint64_t limb)
{
  const std::size_t freq_size = cache0.freq_size;
  const std::size_t freq_stride0 = cache0.freq_size * 2;
  const std::size_t freq_stride1 = cache1.freq_size * 2;
  const double* spectra0 = cache0.spectra.data();
  const double* spectra1 = cache1.spectra.data();

  if (L0 == 3 && L1 == 3)
  {
    const double* d00 = digit_freqs0;
    const double* d01 = digit_freqs0 + freq_stride0;
    const double* d02 = digit_freqs0 + 2 * freq_stride0;
    const double* d10 = digit_freqs1;
    const double* d11 = digit_freqs1 + freq_stride1;
    const double* d12 = digit_freqs1 + 2 * freq_stride1;
    const double* ka00 = spectra0 + cache128_offset(cache0, 0, 0, limb);
    const double* kb00 = spectra0 + cache128_offset(cache0, 0, 1, limb);
    const double* ka01 = spectra0 + cache128_offset(cache0, 1, 0, limb);
    const double* kb01 = spectra0 + cache128_offset(cache0, 1, 1, limb);
    const double* ka02 = spectra0 + cache128_offset(cache0, 2, 0, limb);
    const double* kb02 = spectra0 + cache128_offset(cache0, 2, 1, limb);
    const double* ka10 = spectra1 + cache128_offset(cache1, 0, 0, limb);
    const double* kb10 = spectra1 + cache128_offset(cache1, 0, 1, limb);
    const double* ka11 = spectra1 + cache128_offset(cache1, 1, 0, limb);
    const double* kb11 = spectra1 + cache128_offset(cache1, 1, 1, limb);
    const double* ka12 = spectra1 + cache128_offset(cache1, 2, 0, limb);
    const double* kb12 = spectra1 + cache128_offset(cache1, 2, 1, limb);
    std::size_t i = 0;

#if defined(__AVX512F__)
    if (!force_avx2_enabled())
    {
      for (; i + 4 <= freq_size; i += 4)
      {
        const std::size_t off = i * 2;
        __m512d acc_a_v = _mm512_setzero_pd();
        __m512d acc_b_v = _mm512_setzero_pd();
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d00 + off), _mm512_loadu_pd(ka00 + off),
            _mm512_loadu_pd(kb00 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d01 + off), _mm512_loadu_pd(ka01 + off),
            _mm512_loadu_pd(kb01 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d02 + off), _mm512_loadu_pd(ka02 + off),
            _mm512_loadu_pd(kb02 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d10 + off), _mm512_loadu_pd(ka10 + off),
            _mm512_loadu_pd(kb10 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d11 + off), _mm512_loadu_pd(ka11 + off),
            _mm512_loadu_pd(kb11 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d12 + off), _mm512_loadu_pd(ka12 + off),
            _mm512_loadu_pd(kb12 + off), acc_a_v, acc_b_v);
        _mm512_storeu_pd(acc_a + off, acc_a_v);
        _mm512_storeu_pd(acc_b + off, acc_b_v);
      }
    }
#endif

#if defined(__AVX2__)
    for (; i + 2 <= freq_size; i += 2)
    {
      const std::size_t off = i * 2;
      __m256d acc_a_v = _mm256_setzero_pd();
      __m256d acc_b_v = _mm256_setzero_pd();
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d00 + off), _mm256_loadu_pd(ka00 + off),
          _mm256_loadu_pd(kb00 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d01 + off), _mm256_loadu_pd(ka01 + off),
          _mm256_loadu_pd(kb01 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d02 + off), _mm256_loadu_pd(ka02 + off),
          _mm256_loadu_pd(kb02 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d10 + off), _mm256_loadu_pd(ka10 + off),
          _mm256_loadu_pd(kb10 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d11 + off), _mm256_loadu_pd(ka11 + off),
          _mm256_loadu_pd(kb11 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d12 + off), _mm256_loadu_pd(ka12 + off),
          _mm256_loadu_pd(kb12 + off), acc_a_v, acc_b_v);
      _mm256_storeu_pd(acc_a + off, acc_a_v);
      _mm256_storeu_pd(acc_b + off, acc_b_v);
    }
#endif

    for (; i < freq_size; ++i)
    {
      const std::size_t off = i * 2;
      double a_re = 0.0;
      double a_im = 0.0;
      double b_re = 0.0;
      double b_im = 0.0;
#define FFT128_PAIR_L3(D, KA, KB)       \
      do                                \
      {                                 \
        const double dr = (D)[off];     \
        const double di = (D)[off + 1]; \
        a_re += dr * (KA)[off] - di * (KA)[off + 1];      \
        a_im += dr * (KA)[off + 1] + di * (KA)[off];      \
        b_re += dr * (KB)[off] - di * (KB)[off + 1];      \
        b_im += dr * (KB)[off + 1] + di * (KB)[off];      \
      } while (false)
      FFT128_PAIR_L3(d00, ka00, kb00);
      FFT128_PAIR_L3(d01, ka01, kb01);
      FFT128_PAIR_L3(d02, ka02, kb02);
      FFT128_PAIR_L3(d10, ka10, kb10);
      FFT128_PAIR_L3(d11, ka11, kb11);
      FFT128_PAIR_L3(d12, ka12, kb12);
#undef FFT128_PAIR_L3
      acc_a[off] = a_re;
      acc_a[off + 1] = a_im;
      acc_b[off] = b_re;
      acc_b[off + 1] = b_im;
    }
    return;
  }

  if (L0 == 4 && L1 == 4)
  {
    const double* d00 = digit_freqs0;
    const double* d01 = digit_freqs0 + freq_stride0;
    const double* d02 = digit_freqs0 + 2 * freq_stride0;
    const double* d03 = digit_freqs0 + 3 * freq_stride0;
    const double* d10 = digit_freqs1;
    const double* d11 = digit_freqs1 + freq_stride1;
    const double* d12 = digit_freqs1 + 2 * freq_stride1;
    const double* d13 = digit_freqs1 + 3 * freq_stride1;
    const double* ka00 = spectra0 + cache128_offset(cache0, 0, 0, limb);
    const double* kb00 = spectra0 + cache128_offset(cache0, 0, 1, limb);
    const double* ka01 = spectra0 + cache128_offset(cache0, 1, 0, limb);
    const double* kb01 = spectra0 + cache128_offset(cache0, 1, 1, limb);
    const double* ka02 = spectra0 + cache128_offset(cache0, 2, 0, limb);
    const double* kb02 = spectra0 + cache128_offset(cache0, 2, 1, limb);
    const double* ka03 = spectra0 + cache128_offset(cache0, 3, 0, limb);
    const double* kb03 = spectra0 + cache128_offset(cache0, 3, 1, limb);
    const double* ka10 = spectra1 + cache128_offset(cache1, 0, 0, limb);
    const double* kb10 = spectra1 + cache128_offset(cache1, 0, 1, limb);
    const double* ka11 = spectra1 + cache128_offset(cache1, 1, 0, limb);
    const double* kb11 = spectra1 + cache128_offset(cache1, 1, 1, limb);
    const double* ka12 = spectra1 + cache128_offset(cache1, 2, 0, limb);
    const double* kb12 = spectra1 + cache128_offset(cache1, 2, 1, limb);
    const double* ka13 = spectra1 + cache128_offset(cache1, 3, 0, limb);
    const double* kb13 = spectra1 + cache128_offset(cache1, 3, 1, limb);
    std::size_t i = 0;

#if defined(__AVX512F__)
    if (!force_avx2_enabled())
    {
      for (; i + 4 <= freq_size; i += 4)
      {
        const std::size_t off = i * 2;
        __m512d acc_a_v = _mm512_setzero_pd();
        __m512d acc_b_v = _mm512_setzero_pd();
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d00 + off), _mm512_loadu_pd(ka00 + off),
            _mm512_loadu_pd(kb00 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d01 + off), _mm512_loadu_pd(ka01 + off),
            _mm512_loadu_pd(kb01 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d02 + off), _mm512_loadu_pd(ka02 + off),
            _mm512_loadu_pd(kb02 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d03 + off), _mm512_loadu_pd(ka03 + off),
            _mm512_loadu_pd(kb03 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d10 + off), _mm512_loadu_pd(ka10 + off),
            _mm512_loadu_pd(kb10 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d11 + off), _mm512_loadu_pd(ka11 + off),
            _mm512_loadu_pd(kb11 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d12 + off), _mm512_loadu_pd(ka12 + off),
            _mm512_loadu_pd(kb12 + off), acc_a_v, acc_b_v);
        complex_mul_add_pair_4_avx512(
            _mm512_loadu_pd(d13 + off), _mm512_loadu_pd(ka13 + off),
            _mm512_loadu_pd(kb13 + off), acc_a_v, acc_b_v);
        _mm512_storeu_pd(acc_a + off, acc_a_v);
        _mm512_storeu_pd(acc_b + off, acc_b_v);
      }
    }
#endif

#if defined(__AVX2__)
    for (; i + 2 <= freq_size; i += 2)
    {
      const std::size_t off = i * 2;
      __m256d acc_a_v = _mm256_setzero_pd();
      __m256d acc_b_v = _mm256_setzero_pd();
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d00 + off), _mm256_loadu_pd(ka00 + off),
          _mm256_loadu_pd(kb00 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d01 + off), _mm256_loadu_pd(ka01 + off),
          _mm256_loadu_pd(kb01 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d02 + off), _mm256_loadu_pd(ka02 + off),
          _mm256_loadu_pd(kb02 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d03 + off), _mm256_loadu_pd(ka03 + off),
          _mm256_loadu_pd(kb03 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d10 + off), _mm256_loadu_pd(ka10 + off),
          _mm256_loadu_pd(kb10 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d11 + off), _mm256_loadu_pd(ka11 + off),
          _mm256_loadu_pd(kb11 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d12 + off), _mm256_loadu_pd(ka12 + off),
          _mm256_loadu_pd(kb12 + off), acc_a_v, acc_b_v);
      complex_mul_add_pair_2_avx2(
          _mm256_loadu_pd(d13 + off), _mm256_loadu_pd(ka13 + off),
          _mm256_loadu_pd(kb13 + off), acc_a_v, acc_b_v);
      _mm256_storeu_pd(acc_a + off, acc_a_v);
      _mm256_storeu_pd(acc_b + off, acc_b_v);
    }
#endif

    for (; i < freq_size; ++i)
    {
      const std::size_t off = i * 2;
      double a_re = 0.0;
      double a_im = 0.0;
      double b_re = 0.0;
      double b_im = 0.0;
#define FFT128_PAIR_L4(D, KA, KB)       \
      do                                \
      {                                 \
        const double dr = (D)[off];     \
        const double di = (D)[off + 1]; \
        a_re += dr * (KA)[off] - di * (KA)[off + 1];      \
        a_im += dr * (KA)[off + 1] + di * (KA)[off];      \
        b_re += dr * (KB)[off] - di * (KB)[off + 1];      \
        b_im += dr * (KB)[off + 1] + di * (KB)[off];      \
      } while (false)
      FFT128_PAIR_L4(d00, ka00, kb00);
      FFT128_PAIR_L4(d01, ka01, kb01);
      FFT128_PAIR_L4(d02, ka02, kb02);
      FFT128_PAIR_L4(d03, ka03, kb03);
      FFT128_PAIR_L4(d10, ka10, kb10);
      FFT128_PAIR_L4(d11, ka11, kb11);
      FFT128_PAIR_L4(d12, ka12, kb12);
      FFT128_PAIR_L4(d13, ka13, kb13);
#undef FFT128_PAIR_L4
      acc_a[off] = a_re;
      acc_a[off + 1] = a_im;
      acc_b[off] = b_re;
      acc_b[off + 1] = b_im;
    }
    return;
  }

  std::size_t i = 0;

#if defined(__AVX512F__)
  if (!force_avx2_enabled())
  {
    for (; i + 4 <= freq_size; i += 4)
    {
      const std::size_t off = i * 2;
      __m512d acc_a_v = _mm512_setzero_pd();
      __m512d acc_b_v = _mm512_setzero_pd();
      for (uint64_t j = 0; j < L0; ++j)
      {
        const __m512d d =
            _mm512_loadu_pd(digit_freqs0 + j * freq_stride0 + off);
        const __m512d ka = _mm512_loadu_pd(
            spectra0 + cache128_offset(cache0, j, 0, limb) + off);
        const __m512d kb = _mm512_loadu_pd(
            spectra0 + cache128_offset(cache0, j, 1, limb) + off);
        acc_a_v = _mm512_add_pd(acc_a_v, complex_mul_4_avx512(d, ka));
        acc_b_v = _mm512_add_pd(acc_b_v, complex_mul_4_avx512(d, kb));
      }
      for (uint64_t j = 0; j < L1; ++j)
      {
        const __m512d d =
            _mm512_loadu_pd(digit_freqs1 + j * freq_stride1 + off);
        const __m512d ka = _mm512_loadu_pd(
            spectra1 + cache128_offset(cache1, j, 0, limb) + off);
        const __m512d kb = _mm512_loadu_pd(
            spectra1 + cache128_offset(cache1, j, 1, limb) + off);
        acc_a_v = _mm512_add_pd(acc_a_v, complex_mul_4_avx512(d, ka));
        acc_b_v = _mm512_add_pd(acc_b_v, complex_mul_4_avx512(d, kb));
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
    __m256d acc_a_v = _mm256_setzero_pd();
    __m256d acc_b_v = _mm256_setzero_pd();
    for (uint64_t j = 0; j < L0; ++j)
    {
      const __m256d d = _mm256_loadu_pd(digit_freqs0 + j * freq_stride0 + off);
      const __m256d ka =
          _mm256_loadu_pd(spectra0 + cache128_offset(cache0, j, 0, limb) + off);
      const __m256d kb =
          _mm256_loadu_pd(spectra0 + cache128_offset(cache0, j, 1, limb) + off);
      acc_a_v = _mm256_add_pd(acc_a_v, complex_mul_2_avx2(d, ka));
      acc_b_v = _mm256_add_pd(acc_b_v, complex_mul_2_avx2(d, kb));
    }
    for (uint64_t j = 0; j < L1; ++j)
    {
      const __m256d d = _mm256_loadu_pd(digit_freqs1 + j * freq_stride1 + off);
      const __m256d ka =
          _mm256_loadu_pd(spectra1 + cache128_offset(cache1, j, 0, limb) + off);
      const __m256d kb =
          _mm256_loadu_pd(spectra1 + cache128_offset(cache1, j, 1, limb) + off);
      acc_a_v = _mm256_add_pd(acc_a_v, complex_mul_2_avx2(d, ka));
      acc_b_v = _mm256_add_pd(acc_b_v, complex_mul_2_avx2(d, kb));
    }
    _mm256_storeu_pd(acc_a + off, acc_a_v);
    _mm256_storeu_pd(acc_b + off, acc_b_v);
  }
#endif

  for (; i < freq_size; ++i)
  {
    const std::size_t off = i * 2;
    double a_re = 0.0;
    double a_im = 0.0;
    double b_re = 0.0;
    double b_im = 0.0;
    for (uint64_t j = 0; j < L0; ++j)
    {
      const double* d = digit_freqs0 + j * freq_stride0 + off;
      const double dr = d[0];
      const double di = d[1];
      const double* ka = spectra0 + cache128_offset(cache0, j, 0, limb) + off;
      const double* kb = spectra0 + cache128_offset(cache0, j, 1, limb) + off;
      a_re += dr * ka[0] - di * ka[1];
      a_im += dr * ka[1] + di * ka[0];
      b_re += dr * kb[0] - di * kb[1];
      b_im += dr * kb[1] + di * kb[0];
    }
    for (uint64_t j = 0; j < L1; ++j)
    {
      const double* d = digit_freqs1 + j * freq_stride1 + off;
      const double dr = d[0];
      const double di = d[1];
      const double* ka = spectra1 + cache128_offset(cache1, j, 0, limb) + off;
      const double* kb = spectra1 + cache128_offset(cache1, j, 1, limb) + off;
      a_re += dr * ka[0] - di * ka[1];
      a_im += dr * ka[1] + di * ka[0];
      b_re += dr * kb[0] - di * kb[1];
      b_im += dr * kb[1] + di * kb[0];
    }
    acc_a[off] = a_re;
    acc_a[off + 1] = a_im;
    acc_b[off] = b_re;
    acc_b[off + 1] = b_im;
  }
}

void crlwe128_poly_mul_crlev_pair_to(CRLWE128Ciphertext& out,
                                     const std::vector<U128>& poly0,
                                     const CRLEV128& lev0,
                                     const std::vector<U128>& poly1,
                                     const CRLEV128& lev1,
                                     CRLWEContext& ctx)
{
  assert(poly0.size() == ctx.N && poly1.size() == ctx.N);
  const CRLEV128FFTCache& cache0 = ensure_crlev128_fft_cache(lev0, ctx);
  const CRLEV128FFTCache& cache1 = ensure_crlev128_fft_cache(lev1, ctx);
  assert(cache0.freq_size == cache1.freq_size);
  assert(cache0.limb_bits == cache1.limb_bits);
  assert(cache0.limb_count == cache1.limb_count);

  g_crlwe128_mul_ws.ensure(ctx.N, lev0.L, cache0.freq_size);
  g_crlwe128_mul_ws.ensure_secondary(lev1.L);
  CRLWE128MulWorkspace& ws = g_crlwe128_mul_ws;

  decompose_centered_128_low64_into(ws.digit_ptrs.data(), poly0.data(), ctx.N,
                                    lev0.L, lev0.logB);
  forward_u128_digits(ctx, ws.digits, ws.digit_freqs);

  decompose_centered_128_low64_into(ws.digit_secondary_ptrs.data(),
                                    poly1.data(), ctx.N, lev1.L, lev1.logB);
  forward_u128_digits(ctx, ws.digits_secondary, ws.digit_secondary_freqs);

  for (uint64_t limb = 0; limb < cache0.limb_count; ++limb)
  {
    pointwise_compute_crlev128_pair_limb(
        ws.acc_a.data(), ws.acc_b.data(), ws.digit_freqs.data(), lev0.L,
        cache0, ws.digit_secondary_freqs.data(), lev1.L, cache1, limb);
    ctx.poly.fft().inverse_fold_add_pair_mod_2_64_approx(
        ws.folded_a.data(), ws.folded_b.data(), ws.acc_a.data(),
        ws.acc_b.data(), RingType::Cyclic, 0, true);
    const uint64_t shift = cache0.limb_shifts[limb];
    if (limb == 0)
    {
      crlwe128_ensure_shape(out, ctx.N);
      set_shifted_i64_mod128_to(out.a.data(), ws.folded_a.data(), ctx.N,
                                shift);
      set_shifted_i64_mod128_to(out.b.data(), ws.folded_b.data(), ctx.N,
                                shift);
    }
    else
    {
      add_shifted_i64_mod128_to(out.a.data(), ws.folded_a.data(), ctx.N,
                                shift);
      add_shifted_i64_mod128_to(out.b.data(), ws.folded_b.data(), ctx.N,
                                shift);
    }
  }
}

void crlwe128_external_product_to(CRLWE128Ciphertext& out,
                                  const CRLWE128Ciphertext& in,
                                  const CRGSW128& gsw, CRLWEContext& ctx)
{
  assert(gsw.L == gsw.a.L && gsw.L == gsw.b.L);
  assert(gsw.logB == gsw.a.logB && gsw.logB == gsw.b.logB);
  crlwe128_poly_mul_crlev_pair_to(out, in.a, gsw.a, in.b, gsw.b, ctx);
}

void crlwe128_trivial_gadget_mul_crgsw_to(CRLWE128Ciphertext& out,
                                          uint64_t gadget_index,
                                          uint64_t in_L, uint64_t in_logB,
                                          const CRGSW128& gsw,
                                          CRLWEContext& ctx)
{
  assert(gadget_index < in_L);
  assert(gsw.L > 0 && gsw.logB > 0);
  crlwe128_ensure_shape(out, ctx.N);
  crlwe128_zero_inplace(out);
  CRLWE128MulWorkspace& ws = g_crlwe128_mul_ws;
  ws.ensure_trivial_digit_table(in_L, in_logB, gsw.L, gsw.logB);
  const U128* digits = ws.trivial_digit_row(gadget_index);
  for (uint64_t j = 0; j < gsw.L; ++j)
  {
    const U128 digit = digits[j];
    if (digit.lo == 0 && digit.hi == 0) continue;
    const CRLWE128Ciphertext& src = gsw.b.samples[j];
    for (std::size_t i = 0; i < ctx.N; ++i)
    {
      out.a[i] = pow2::add128(out.a[i], mul128_scalar(src.a[i], digit));
      out.b[i] = pow2::add128(out.b[i], mul128_scalar(src.b[i], digit));
    }
  }
}

void crlev128_mul_crgsw_to(CRLEV128& out, const CRLEV128& in,
                           const CRGSW128& gsw, CRLWEContext& ctx)
{
  crlev128_ensure_shape(out, ctx.N, in.L, in.logB);
  crlev128_drop_fft_cache(out);
  for (uint64_t i = 0; i < in.L; ++i)
    crlwe128_external_product_to(out.samples[i], in.samples[i], gsw, ctx);
}

void crlev128_trivial_gadget_mul_crgsw_to(CRLEV128& out, uint64_t in_L,
                                          uint64_t in_logB,
                                          const CRGSW128& gsw,
                                          CRLWEContext& ctx)
{
  if (gsw.b.samples.size() < gsw.L)
  {
    CRLEV128 in;
    crlev128_assign_trivial_gadget(in, ctx, in_L, in_logB);
    crlev128_mul_crgsw_to(out, in, gsw, ctx);
    return;
  }
  crlev128_ensure_shape(out, ctx.N, in_L, in_logB);
  crlev128_drop_fft_cache(out);
  for (uint64_t i = 0; i < in_L; ++i)
    crlwe128_trivial_gadget_mul_crgsw_to(out.samples[i], i, in_L, in_logB,
                                         gsw, ctx);
}

CRLEV128 crlev128_encrypt_poly(const std::vector<U128>& message, uint64_t L,
                               uint64_t logB, CRLWEKey& key)
{
  assert(key.ctx != nullptr);
  CRLWEContext& ctx = *key.ctx;
  assert(message.size() == ctx.N);
  assert(L > 0 && logB > 0 && L * logB <= 128);
  const uint64_t ignore = 128 - L * logB;
  CRLEV128 out;
  out.L = L;
  out.logB = logB;
  out.samples.reserve(L);
  for (uint64_t j = 0; j < L; ++j)
  {
    const uint64_t shift = ignore + j * logB;
    std::vector<U128> scaled(ctx.N);
    for (std::size_t i = 0; i < ctx.N; ++i)
      scaled[i] = pow2::shl128(message[i], shift);
    out.samples.push_back(crlwe128_encrypt_poly(scaled, key));
  }
  return out;
}

void crlwe128_poly_mul_crlev_subfrom_to(CRLWE128Ciphertext& out,
                                        const std::vector<U128>& poly,
                                        const CRLEV128& lev, CRLWEContext& ctx)
{
  assert(poly.size() == ctx.N);
  const CRLEV128FFTCache& cache = ensure_crlev128_fft_cache(lev, ctx);
  g_crlwe128_mul_ws.ensure(ctx.N, lev.L, cache.freq_size);
  CRLWE128MulWorkspace& ws = g_crlwe128_mul_ws;
  decompose_centered_128_low64_into(ws.digit_ptrs.data(), poly.data(), ctx.N,
                                    lev.L, lev.logB);
  forward_u128_digits(ctx, ws.digits, ws.digit_freqs);

  for (uint64_t limb = 0; limb < cache.limb_count; ++limb)
  {
    pointwise_compute_crlev128_limb(ws.acc_a.data(), ws.acc_b.data(),
                                    ws.digit_freqs.data(), lev.L, cache, limb);
    ctx.poly.fft().inverse_fold_add_pair_mod_2_64_approx(
        ws.folded_a.data(), ws.folded_b.data(), ws.acc_a.data(),
        ws.acc_b.data(), RingType::Cyclic, 0, true);
    const uint64_t shift = cache.limb_shifts[limb];
    if (limb == 0)
      set_neg_shifted_i64_mod128_to(out.a.data(), ws.folded_a.data(), ctx.N,
                                    shift);
    else
      sub_shifted_i64_mod128_to(out.a.data(), ws.folded_a.data(), ctx.N,
                                shift);
    sub_shifted_i64_mod128_to(out.b.data(), ws.folded_b.data(), ctx.N, shift);
  }
}

CRLEV128 crlwe128_make_rlk(CRLWEKey& key, uint64_t L, uint64_t logB)
{
  std::vector<U128> z2_128(key.ctx->N, U128{0, 0});
  std::vector<uint64_t> z2 = poly_mul_ring(key.z, key.z, key.ctx->poly,
                                           RingType::Cyclic);
  for (std::size_t i = 0; i < z2.size(); ++i)
    z2_128[i] = u128_from_torus64_signed(z2[i]);
  return crlev128_encrypt_poly(z2_128, L, logB, key);
}

CRLEV128 crlwe128_make_atk(CRLWEKey& key, uint64_t t, uint64_t L,
                           uint64_t logB)
{
  std::vector<uint64_t> zt = poly_automorphism_cyclic(key.z, t);
  std::vector<U128> zt_128(key.ctx->N, U128{0, 0});
  for (std::size_t i = 0; i < zt.size(); ++i)
    zt_128[i] = u128_from_torus64_signed(zt[i]);
  return crlev128_encrypt_poly(zt_128, L, logB, key);
}

struct HomAuto128Workspace
{
  std::size_t N = 0;
  CRLWE128Ciphertext perm;
  CRLWE128Ciphertext switch_temp;

  void ensure(std::size_t n)
  {
    if (N == n) return;
    N = n;
    crlwe128_ensure_shape(perm, n);
    crlwe128_ensure_shape(switch_temp, n);
  }
};

thread_local HomAuto128Workspace g_homauto128_ws;

void crlwe128_keyswitch_to(CRLWE128Ciphertext& out,
                           const CRLWE128Ciphertext& in, const CRLEV128& ksk,
                           CRLWEContext& ctx, bool direct_subtract)
{
  (void)direct_subtract;
  crlwe128_ensure_shape(out, ctx.N);
  std::copy(in.b.begin(), in.b.end(), out.b.begin());
  std::fill(out.a.begin(), out.a.end(), U128{0, 0});
  crlwe128_poly_mul_crlev_subfrom_to(out, in.a, ksk, ctx);
}

void crlwe128_homauto_to(CRLWE128Ciphertext& out,
                         const CRLWE128Ciphertext& in, uint64_t t,
                         const CRLEV128& atk, CRLWEContext& ctx)
{
  t %= ctx.N;
  if (t == 1)
  {
    out = in;
    return;
  }
  g_homauto128_ws.ensure(ctx.N);
  CRLWE128Ciphertext& perm = g_homauto128_ws.perm;
  poly_automorphism_cyclic_u128_to(perm.a, in.a, t);
  poly_automorphism_cyclic_u128_to(perm.b, in.b, t);
  crlwe128_keyswitch_to(out, perm, atk, ctx, true);
}

void crlev128_homauto_to(CRLEV128& out, const CRLEV128& in, uint64_t t,
                         const CRLEV128& atk, CRLWEContext& ctx)
{
  t %= ctx.N;
  crlev128_ensure_shape(out, ctx.N, in.L, in.logB);
  crlev128_drop_fft_cache(out);
  if (t == 1)
  {
    out = in;
    return;
  }
  for (uint64_t j = 0; j < in.L; ++j)
    crlwe128_homauto_to(out.samples[j], in.samples[j], t, atk, ctx);
}

void crlwe128_scheme_switch_drop64_to(CRLWECiphertext& out,
                                      const CRLWE128Ciphertext& in,
                                      const CRLEV128& rlk, CRLWEContext& ctx)
{
  g_homauto128_ws.ensure(ctx.N);
  CRLWE128Ciphertext& temp = g_homauto128_ws.switch_temp;

  const CRLEV128FFTCache& cache = ensure_crlev128_fft_cache(rlk, ctx);
  g_crlwe128_mul_ws.ensure(ctx.N, rlk.L, cache.freq_size);
  CRLWE128MulWorkspace& ws = g_crlwe128_mul_ws;
  decompose_centered_128_low64_into(ws.digit_ptrs.data(), in.a.data(), ctx.N,
                                    rlk.L, rlk.logB);
  forward_u128_digits(ctx, ws.digits, ws.digit_freqs);
  for (uint64_t limb = 0; limb < cache.limb_count; ++limb)
  {
    pointwise_compute_crlev128_limb(ws.acc_a.data(), ws.acc_b.data(),
                                    ws.digit_freqs.data(), rlk.L, cache, limb);
    ctx.poly.fft().inverse_fold_add_pair_mod_2_64_approx(
        ws.folded_a.data(), ws.folded_b.data(), ws.acc_a.data(),
        ws.acc_b.data(), RingType::Cyclic, 0, true);
    const uint64_t shift = cache.limb_shifts[limb];
    if (limb == 0)
    {
      crlwe128_ensure_shape(temp, ctx.N);
      set_shifted_i64_mod128_to(temp.a.data(), ws.folded_a.data(), ctx.N,
                                shift);
      set_shifted_i64_mod128_to(temp.b.data(), ws.folded_b.data(), ctx.N,
                                shift);
    }
    else
    {
      add_shifted_i64_mod128_to(temp.a.data(), ws.folded_a.data(), ctx.N,
                                shift);
      add_shifted_i64_mod128_to(temp.b.data(), ws.folded_b.data(), ctx.N,
                                shift);
    }
  }

  crlwe_ensure_shape(out, ctx.N);
  for (std::size_t i = 0; i < ctx.N; ++i)
  {
    out.a[i] = high64(pow2::add128(temp.a[i], in.b[i]));
    out.b[i] = high64(temp.b[i]);
  }
}


void scheme_switch_layer1_128_to_gsw64(AmortizedBootstrapContext& ctx,
                                       std::vector<CRGSW>& out,
                                       const std::vector<CRLEV128>& in)
{
  out.resize(in.size());
  CRLWEContext& cr_ctx = *ctx.cr_key.ctx;
  const uint64_t out_L = ctx.boot.L1;
  const uint64_t out_logB = ctx.boot.base_bit1;
  for (std::size_t i = 0; i < in.size(); ++i)
  {
    if (in[i].L != out_L || in[i].logB != out_logB)
      throw std::runtime_error(
          "rho=3 stage0 output CRLEV128 shape must match layer1 gadget");
    out[i].L = out_L;
    out[i].logB = out_logB;
    crlev_ensure_shape(out[i].a, cr_ctx.N, out_L, out_logB);
    crlev_ensure_shape(out[i].b, cr_ctx.N, out_L, out_logB);
    crlev_drop_fft_cache(out[i].a);
    crlev_drop_fft_cache(out[i].b);
    for (uint64_t j = 0; j < out_L; ++j)
    {
      crlwe128_scheme_switch_drop64_to(out[i].a.samples[j], in[i].samples[j],
                                       ctx.rho3.rlk128_to64, cr_ctx);
      for (std::size_t k = 0; k < cr_ctx.N; ++k)
      {
        out[i].b.samples[j].a[k] = high64(in[i].samples[j].a[k]);
        out[i].b.samples[j].b[k] = high64(in[i].samples[j].b[k]);
      }
    }
    crgsw_precompute_fft_with_split(out[i], cr_ctx,
                                    ctx.boot.layer2_fft_split_count);
    if (crlwe_drop_scheme_switch_coeffs_enabled()) crgsw_drop_coefficients(out[i]);
  }
}

std::vector<uint64_t> secret_modN_to_pow2(const std::vector<uint64_t>& s,
                                          uint64_t N, uint64_t logq)
{
  std::vector<uint64_t> out(s.size(), 0);
  for (std::size_t i = 0; i < s.size(); ++i)
  {
    const uint64_t si = s[i] % N;
    if (si == N - 1)
      out[i] = pow2::neg64(1, logq);
    else
      out[i] = si & pow2::mask64(logq);
  }
  return out;
}

void crlev_assign_trivial_gadget(CRLEV& out, CRLWEContext& ctx, uint64_t L,
                                 uint64_t logB)
{
  crlev_ensure_shape(out, ctx.N, L, logB);
  out.fft_cache.reset();
  const uint64_t ignore = ctx.logq - L * logB;
  for (uint64_t j = 0; j < L; ++j)
  {
    crlwe_zero_inplace(out.samples[j]);
    out.samples[j].b[0] = pow2::shl64(1, ignore + j * logB, ctx.logq);
  }
}

void crlev_mul_crgsw_to_impl(CRLEV& out, const CRLEV& in, const CRGSW& gsw,
                              CRLWEContext& ctx)
{
  crlev_ensure_shape(out, ctx.N, in.L, in.logB);
  out.fft_cache.reset();
  for (uint64_t i = 0; i < in.L; ++i)
    crlwe_external_product_to(out.samples[i], in.samples[i], gsw, ctx);
}

void crlwe_trivial_gadget_mul_crgsw_to(CRLWECiphertext& out,
                                       uint64_t gadget_index, uint64_t in_L,
                                       uint64_t in_logB, const CRGSW& gsw,
                                       CRLWEContext& ctx)
{
  assert(gadget_index < in_L);
  assert(gsw.L > 0 && gsw.logB > 0);
  const uint64_t in_ignore = ctx.logq - in_L * in_logB;
  const uint64_t shift = in_ignore + gadget_index * in_logB;
  crlwe_ensure_shape(out, ctx.N);
  crlwe_zero_inplace(out);
  const uint64_t scalar = pow2::shl64(1, shift, ctx.logq);
  std::vector<uint64_t> digits(gsw.L, 0);
  std::vector<uint64_t*> digit_ptrs(gsw.L);
  for (uint64_t j = 0; j < gsw.L; ++j) digit_ptrs[j] = &digits[j];
  pow2::decompose_centered_64(digit_ptrs.data(), &scalar, 1, gsw.L,
                              gsw.logB);
  for (uint64_t j = 0; j < gsw.L; ++j)
  {
    const uint64_t digit = digits[j];
    if (digit == 0) continue;
    const CRLWECiphertext& src = gsw.b.samples[j];
    for (std::size_t i = 0; i < ctx.N; ++i)
    {
      out.a[i] = pow2::add64(out.a[i], pow2::mul64(src.a[i], digit, ctx.logq),
                             ctx.logq);
      out.b[i] = pow2::add64(out.b[i], pow2::mul64(src.b[i], digit, ctx.logq),
                             ctx.logq);
    }
  }
}

void crlev_trivial_gadget_mul_crgsw_to_impl(CRLEV& out, uint64_t in_L,
                                             uint64_t in_logB,
                                             const CRGSW& gsw,
                                             CRLWEContext& ctx)
{
  if (gsw.b.samples.size() < gsw.L)
  {
    CRLEV in;
    crlev_assign_trivial_gadget(in, ctx, in_L, in_logB);
    crlev_mul_crgsw_to_impl(out, in, gsw, ctx);
    return;
  }
  crlev_ensure_shape(out, ctx.N, in_L, in_logB);
  out.fft_cache.reset();
  for (uint64_t i = 0; i < in_L; ++i)
    crlwe_trivial_gadget_mul_crgsw_to(out.samples[i], i, in_L, in_logB, gsw,
                                      ctx);
}

void rebuild_crgsw_fft_for_layer(std::vector<CRGSW>& gsws, CRLWEContext& ctx,
                                 uint64_t split_count)
{
  if (split_count == 0) return;
  for (CRGSW& gsw : gsws)
  {
    const bool a_ready = gsw.a.fft_cache &&
                         gsw.a.fft_cache->split_count == split_count;
    const bool b_ready = gsw.b.fft_cache &&
                         gsw.b.fft_cache->split_count == split_count;
    if (a_ready && b_ready) continue;
    crgsw_precompute_fft_with_split(gsw, ctx, split_count);
  }
}

struct HomAutoWorkspace
{
  std::size_t N = 0;
  CRLWECiphertext perm;
  CRLWECiphertext ks;

  void ensure(std::size_t n)
  {
    if (N == n) return;
    N = n;
    crlwe_ensure_shape(perm, n);
    crlwe_ensure_shape(ks, n);
  }
};

thread_local HomAutoWorkspace g_homauto_ws;

void crlwe_keyswitch_auto_to_impl(CRLWECiphertext& out,
                                   const CRLWECiphertext& in, const CRLEV& atk,
                                   CRLWEContext& ctx)
{
  g_homauto_ws.ensure(ctx.N);
  crlwe_ensure_shape(out, ctx.N);
  CRLWECiphertext& ks = g_homauto_ws.ks;
  crlwe_zero_inplace(ks);
  crlwe_poly_mul_crlev_addto(ks, in.a, atk, ctx);
  for (std::size_t i = 0; i < ctx.N; ++i)
  {
    out.a[i] = pow2::neg64(ks.a[i], ctx.logq);
    out.b[i] = pow2::sub64(in.b[i], ks.b[i], ctx.logq);
  }
}

void crlwe_homauto_to_impl(CRLWECiphertext& out, const CRLWECiphertext& in,
                            uint64_t t, const CRLEV& atk, CRLWEContext& ctx)
{
  t %= ctx.N;
  if (t == 1)
  {
    out = in;
    return;
  }
  g_homauto_ws.ensure(ctx.N);
  CRLWECiphertext& perm = g_homauto_ws.perm;
  poly_automorphism_cyclic_to(perm.a, in.a, t);
  poly_automorphism_cyclic_to(perm.b, in.b, t);
  crlwe_keyswitch_auto_to_impl(out, perm, atk, ctx);
}

void crlev_homauto_to_impl(CRLEV& out, const CRLEV& in, uint64_t t,
                            const CRLEV& atk, CRLWEContext& ctx)
{
  t %= ctx.N;
  crlev_ensure_shape(out, ctx.N, in.L, in.logB);
  out.fft_cache.reset();
  if (t == 1)
  {
    out = in;
    return;
  }
  for (uint64_t i = 0; i < in.L; ++i)
    crlwe_homauto_to_impl(out.samples[i], in.samples[i], t, atk, ctx);
}

CRLEV& lookup_atk(std::unordered_map<uint64_t, CRLEV>& table, uint64_t t,
                  uint64_t N)
{
  t %= N;
  assert(t != 0);
  assert(t != 1);
  auto it = table.find(t);
  if (it == table.end())
    throw std::runtime_error("ATK key not found for t=" + std::to_string(t) +
                             " mod N=" + std::to_string(N));
  return it->second;
}

CRLEV128& lookup_atk128(std::unordered_map<uint64_t, CRLEV128>& table,
                        uint64_t t, uint64_t N)
{
  t %= N;
  assert(t != 0);
  assert(t != 1);
  auto it = table.find(t);
  if (it == table.end())
    throw std::runtime_error("128-bit ATK key not found for t=" +
                             std::to_string(t) + " mod N=" +
                             std::to_string(N));
  return it->second;
}

struct WeightGroup
{
  uint64_t w = 0;
  std::vector<uint64_t> idx;
};

std::vector<WeightGroup> build_weight_groups(const std::vector<uint64_t>& weights,
                                             uint64_t count, uint64_t N)
{
  std::vector<WeightGroup> groups;
  groups.reserve(count);
  assert(count <= weights.size());
  for (uint64_t i = 0; i < count; ++i)
  {
    const uint64_t wi = weights[i] % N;
    if (wi == 0) continue;

    bool found = false;
    for (WeightGroup& g : groups)
    {
      if (g.w == wi)
      {
        g.idx.push_back(i);
        found = true;
        break;
      }
    }
    if (!found) groups.push_back(WeightGroup{wi, std::vector<uint64_t>{i}});
  }
  return groups;
}

struct InvTable
{
  uint64_t N = 0;
  std::vector<uint64_t> inv;

  void ensure(uint64_t n)
  {
    if (N == n) return;
    N = n;
    inv.assign(N, 0);
    if (N <= 2) return;
    inv[1] = 1;
    for (uint64_t x = 2; x < N; ++x) inv[x] = nt::inv_mod(x, N);
  }

  uint64_t get(uint64_t x) const
  {
    x %= N;
    assert(x != 0);
    return inv[x];
  }
};

thread_local InvTable g_invN;

uint64_t inv_mod_cached(uint64_t x, uint64_t N)
{
  g_invN.ensure(N);
  return g_invN.get(x);
}

std::vector<uint64_t> compute_t_chain_cached(
    const std::vector<WeightGroup>& groups, uint64_t N)
{
  std::vector<uint64_t> t(groups.size(), 0);
  if (groups.empty()) return t;
  g_invN.ensure(N);
  for (std::size_t k = 0; k + 1 < groups.size(); ++k)
  {
    t[k] = nt::mul_mod(groups[k].w, g_invN.get(groups[k + 1].w), N);
    assert(t[k] != 0);
  }
  t.back() = groups.back().w % N;
  assert(t.back() != 0);
  return t;
}

struct WeightScratch
{
  std::vector<uint64_t> idx;
  std::vector<uint64_t> wvals;
};

thread_local WeightScratch g_weight_scratch;

struct PreboundWeightStep
{
  uint64_t idx = 0;
  uint64_t t = 1;
  const CRLEV* atk = nullptr;
};

struct Stage2RowPlan
{
  std::vector<uint64_t> weights;
  std::vector<PreboundWeightStep> chain;
  uint64_t desired_lut_alpha = 1;
  uint64_t stage_lut_alpha = 1;
  uint64_t lut_beta = 1;
  std::vector<uint64_t> lut_test_vector;
};

void collect_nonzero_weights(const std::vector<uint64_t>& weights,
                             uint64_t count, uint64_t N, WeightScratch& ws)
{
  ws.idx.clear();
  ws.wvals.clear();
  ws.idx.reserve(count);
  ws.wvals.reserve(count);
  for (uint64_t i = 0; i < count; ++i)
  {
    const uint64_t wi = weights[i] % N;
    if (wi == 0) continue;
    ws.idx.push_back(i);
    ws.wvals.push_back(wi);
  }
}

struct StagePrefixToken
{
  enum Kind : uint8_t
  {
    Mul,
    Auto
  };

  Kind kind = Mul;
  uint64_t value = 0;

  bool operator==(const StagePrefixToken& other) const
  {
    return kind == other.kind && value == other.value;
  }
};

struct StagePrefixTrieNode
{
  std::vector<std::pair<StagePrefixToken, uint64_t>> children;
  std::vector<uint64_t> leaves;
};

std::vector<StagePrefixToken> make_stage_prefix_chain(
    const std::vector<uint64_t>& weights, uint64_t N)
{
  std::vector<StagePrefixToken> chain;
  WeightScratch scratch;
  collect_nonzero_weights(weights, weights.size(), N, scratch);
  if (scratch.idx.empty()) return chain;

  chain.push_back(StagePrefixToken{StagePrefixToken::Mul, scratch.idx[0]});
  for (std::size_t i = 0; i + 1 < scratch.idx.size(); ++i)
  {
    const uint64_t t =
        nt::mul_mod(scratch.wvals[i], inv_mod_cached(scratch.wvals[i + 1], N),
                    N);
    if (t != 1) chain.push_back(StagePrefixToken{StagePrefixToken::Auto, t});
    chain.push_back(StagePrefixToken{StagePrefixToken::Mul, scratch.idx[i + 1]});
  }
  if (scratch.wvals.back() != 1)
    chain.push_back(StagePrefixToken{StagePrefixToken::Auto,
                                     scratch.wvals.back()});
  return chain;
}

uint64_t stage_prefix_child(std::vector<StagePrefixTrieNode>& trie,
                            uint64_t node, const StagePrefixToken& token)
{
  for (const auto& child : trie[node].children)
    if (child.first == token) return child.second;

  const uint64_t child = static_cast<uint64_t>(trie.size());
  trie[node].children.push_back({token, child});
  trie.push_back(StagePrefixTrieNode{});
  return child;
}

std::vector<StagePrefixTrieNode> make_stage_prefix_trie(
    const std::vector<std::vector<uint64_t>>& weights, uint64_t N,
    uint64_t& naive_mul, uint64_t& naive_auto, uint64_t& shared_mul,
    uint64_t& shared_auto)
{
  naive_mul = naive_auto = shared_mul = shared_auto = 0;
  std::vector<StagePrefixTrieNode> trie(1);
  for (uint64_t row = 0; row < weights.size(); ++row)
  {
    const std::vector<StagePrefixToken> chain =
        make_stage_prefix_chain(weights[row], N);
    uint64_t node = 0;
    for (const StagePrefixToken& token : chain)
    {
      if (token.kind == StagePrefixToken::Mul)
        ++naive_mul;
      else
        ++naive_auto;
      node = stage_prefix_child(trie, node, token);
    }
    trie[node].leaves.push_back(row);
  }

  for (const StagePrefixTrieNode& node : trie)
  {
    for (const auto& child : node.children)
    {
      if (child.first.kind == StagePrefixToken::Mul)
        ++shared_mul;
      else
        ++shared_auto;
    }
  }
  return trie;
}

std::vector<uint64_t> bitrev_table(uint64_t g);

std::vector<uint64_t> compute_layer2_atk_list(uint64_t g, uint64_t rou_2g,
                                              uint64_t N)
{
  rou_2g %= N;
  assert(g > 0 && nt::is_power_of_two(g));
  assert(rou_2g != 0);
  const uint64_t w = nt::inv_mod(rou_2g, N);
  const uint64_t omega = nt::mul_mod(w, w, N);
  const uint64_t inv_g = nt::inv_mod(g % N, N);

  std::vector<uint8_t> seen(N, 0);
  std::vector<uint64_t> out;
  out.reserve(2 * g);
  auto add = [&](uint64_t t) {
    t %= N;
    if (t == 0 || t == 1) return;
    if (!seen[t])
    {
      seen[t] = 1;
      out.push_back(t);
    }
  };

  for (uint64_t e = 0; e < 2 * g; ++e)
    add(nt::mul_mod(inv_g, nt::pow_mod(w, e, N), N));
  for (uint64_t e = 0; e < g; ++e) add(nt::pow_mod(omega, e, N));
  return out;
}

void apply_inverse_intt_matrix_stage(std::vector<std::vector<uint64_t>>& matrix,
                                     uint64_t stage, uint64_t rou_2g,
                                     uint64_t N)
{
  const uint64_t g = static_cast<uint64_t>(matrix.size());
  assert(g > 0 && nt::is_power_of_two(g));
  const uint64_t g_log = nt::log2_power_of_two(g);
  assert(stage < g_log);
  const uint64_t i = g_log - 1 - stage;
  const uint64_t d = 1ULL << stage;
  const std::vector<uint64_t> ws = [&] {
    std::vector<uint64_t> out(g);
    uint64_t x = 1 % N;
    for (uint64_t k = 0; k < g; ++k)
    {
      out[k] = x;
      x = nt::mul_mod(x, rou_2g, N);
    }
    return out;
  }();

  for (uint64_t j = 0; j < (1ULL << i); ++j)
  {
    const uint64_t phi_idx = nt::bit_reverse((1ULL << i) + j, g_log);
    const uint64_t phi_inv = nt::inv_mod(ws[phi_idx], N);
    for (uint64_t u = j * 2 * d; u < j * 2 * d + d; ++u)
    {
      const std::vector<uint64_t> lo = matrix[u];
      const std::vector<uint64_t> hi = matrix[u + d];
      for (uint64_t col = 0; col < g; ++col)
      {
        matrix[u][col] = nt::add_mod(lo[col], hi[col], N);
        matrix[u + d][col] =
            nt::mul_mod(phi_inv, nt::sub_mod(lo[col], hi[col], N), N);
      }
    }
  }
}

std::vector<std::vector<uint64_t>> identity_matrix_mod(uint64_t size,
                                                       uint64_t N)
{
  std::vector<std::vector<uint64_t>> matrix(size,
                                            std::vector<uint64_t>(size, 0));
  for (uint64_t i = 0; i < size; ++i) matrix[i][i] = 1 % N;
  return matrix;
}

void prune_zero_weights(std::vector<std::vector<uint64_t>>& matrix, uint64_t N)
{
  for (std::vector<uint64_t>& row : matrix)
    for (uint64_t& x : row) x %= N;
}

void scale_matrix_inplace(std::vector<std::vector<uint64_t>>& matrix,
                          uint64_t scalar, uint64_t N)
{
  for (std::vector<uint64_t>& row : matrix)
    for (uint64_t& x : row) x = nt::mul_mod(x, scalar, N);
}

void compute_three_layer_intt_matrices(
    uint64_t g, uint64_t rou_2g, uint64_t N, uint64_t first_stage_log,
    std::vector<std::vector<uint64_t>>& first,
    std::vector<std::vector<uint64_t>>& second)
{
  assert(g > 0 && nt::is_power_of_two(g));
  const uint64_t g_log = nt::log2_power_of_two(g);
  assert(first_stage_log > 0 && first_stage_log < g_log);

  first = identity_matrix_mod(g, N);
  for (uint64_t stage = 0; stage < first_stage_log; ++stage)
    apply_inverse_intt_matrix_stage(first, stage, rou_2g, N);
  prune_zero_weights(first, N);

  second = identity_matrix_mod(g, N);
  for (uint64_t stage = first_stage_log; stage < g_log; ++stage)
    apply_inverse_intt_matrix_stage(second, stage, rou_2g, N);
  scale_matrix_inplace(second, nt::inv_mod(g % N, N), N);
  prune_zero_weights(second, N);
}

std::vector<uint64_t> compute_stage_atk_list_from_matrix(
    const std::vector<std::vector<uint64_t>>& weight_matrix, uint64_t N)
{
  std::vector<uint8_t> seen(N, 0);
  std::vector<uint64_t> out;
  auto add = [&](uint64_t t) {
    t %= N;
    if (t == 0 || t == 1 || seen[t]) return;
    seen[t] = 1;
    out.push_back(t);
  };

  for (const std::vector<uint64_t>& row : weight_matrix)
  {
    std::vector<WeightGroup> groups = build_weight_groups(row, row.size(), N);
    std::vector<uint64_t> t_chain = compute_t_chain_cached(groups, N);
    for (uint64_t t : t_chain) add(t);
  }
  return out;
}

uint64_t first_nonzero_weight(const std::vector<uint64_t>& weights, uint64_t N)
{
  for (uint64_t w : weights)
  {
    w %= N;
    if (w != 0) return w;
  }
  return 1 % N;
}

CRLEV blindrotation_rlev_by_rgsw_next_gadget(
    AmortizedBootstrapContext& ctx, const std::vector<const CRGSW*>& enc,
    const std::vector<uint64_t>& weights)
{
  CRLWEContext& cr_ctx = *ctx.cr_key.ctx;
  const uint64_t N = ctx.N;
  CRLEV acc;
  CRLEV tmp;
  crlev_assign_trivial_gadget(acc, cr_ctx, ctx.boot.L1, ctx.boot.base_bit1);
  WeightScratch& ws = g_weight_scratch;
  collect_nonzero_weights(weights, enc.size(), N, ws);
  if (ws.idx.empty()) return acc;
  crlev_trivial_gadget_mul_crgsw_to_impl(tmp, ctx.boot.L1,
                                          ctx.boot.base_bit1,
                                          *enc[ws.idx[0]], cr_ctx);
  std::swap(acc, tmp);
  for (std::size_t i = 0; i + 1 < ws.idx.size(); ++i)
  {
    const uint64_t t =
        nt::mul_mod(ws.wvals[i], inv_mod_cached(ws.wvals[i + 1], N), N);
    if (t != 1)
    {
      auto& atk_l1 =
          ctx.boot.use_three_layer ? ctx.rho3.atk_l1_64
                                            : ctx.rho2.atk_l1;
      CRLEV& atk = lookup_atk(atk_l1, t, ctx.N);
      crlev_homauto_to_impl(tmp, acc, t, atk, cr_ctx);
      std::swap(acc, tmp);
    }
    crlev_mul_crgsw_to_impl(tmp, acc, *enc[ws.idx[i + 1]], cr_ctx);
    std::swap(acc, tmp);
  }
  const uint64_t t_last = ws.wvals.back();
  if (t_last != 1)
  {
    auto& atk_l1 =
        ctx.boot.use_three_layer ? ctx.rho3.atk_l1_64
                                          : ctx.rho2.atk_l1;
    CRLEV& atk = lookup_atk(atk_l1, t_last, ctx.N);
    crlev_homauto_to_impl(tmp, acc, t_last, atk, cr_ctx);
    std::swap(acc, tmp);
  }
  return acc;
}

thread_local CRLEV128 g_blindrotation128_tmp;

void blindrotation_rlev128_by_rgsw128_next_gadget_to(
    CRLEV128& acc, AmortizedBootstrapContext& ctx,
    const std::vector<const CRGSW128*>& enc,
    const std::vector<uint64_t>& weights)
{
  CRLWEContext& cr_ctx = *ctx.cr_key.ctx;
  const uint64_t N = ctx.N;
  CRLEV128& tmp = g_blindrotation128_tmp;
  crlev128_assign_trivial_gadget(acc, cr_ctx, ctx.boot.L1, ctx.boot.base_bit1);
  WeightScratch& ws = g_weight_scratch;
  collect_nonzero_weights(weights, enc.size(), N, ws);
  if (ws.idx.empty()) return;
  crlev128_trivial_gadget_mul_crgsw_to(tmp, ctx.boot.L1,
                                       ctx.boot.base_bit1, *enc[ws.idx[0]],
                                       cr_ctx);
  std::swap(acc, tmp);
  for (std::size_t i = 0; i + 1 < ws.idx.size(); ++i)
  {
    const uint64_t t =
        nt::mul_mod(ws.wvals[i], inv_mod_cached(ws.wvals[i + 1], N), N);
    if (t != 1)
    {
      CRLEV128& atk = lookup_atk128(ctx.rho3.atk_l1_128, t, N);
      crlev128_homauto_to(tmp, acc, t, atk, cr_ctx);
      std::swap(acc, tmp);
    }
    crlev128_mul_crgsw_to(tmp, acc, *enc[ws.idx[i + 1]], cr_ctx);
    std::swap(acc, tmp);
  }
  const uint64_t t_last = ws.wvals.back();
  if (t_last != 1)
  {
    CRLEV128& atk = lookup_atk128(ctx.rho3.atk_l1_128, t_last, N);
    crlev128_homauto_to(tmp, acc, t_last, atk, cr_ctx);
    std::swap(acc, tmp);
  }
}

CRLEV blindrotation_rlev_by_rgsw_with_gadget(
    CRLWEContext& cr_ctx, uint64_t N, uint64_t gadget_L, uint64_t gadget_logB,
    std::unordered_map<uint64_t, CRLEV>& atk_table,
    const std::vector<const CRGSW*>& enc, const std::vector<uint64_t>& weights)
{
  CRLEV acc;
  CRLEV tmp;
  crlev_assign_trivial_gadget(acc, cr_ctx, gadget_L, gadget_logB);
  WeightScratch& ws = g_weight_scratch;
  collect_nonzero_weights(weights, enc.size(), N, ws);
  if (ws.idx.empty()) return acc;
  crlev_trivial_gadget_mul_crgsw_to_impl(tmp, gadget_L, gadget_logB,
                                          *enc[ws.idx[0]], cr_ctx);
  std::swap(acc, tmp);
  for (std::size_t i = 0; i + 1 < ws.idx.size(); ++i)
  {
    const uint64_t t =
        nt::mul_mod(ws.wvals[i], inv_mod_cached(ws.wvals[i + 1], N), N);
    if (t != 1)
    {
      CRLEV& atk = lookup_atk(atk_table, t, N);
      crlev_homauto_to_impl(tmp, acc, t, atk, cr_ctx);
      std::swap(acc, tmp);
    }
    crlev_mul_crgsw_to_impl(tmp, acc, *enc[ws.idx[i + 1]], cr_ctx);
    std::swap(acc, tmp);
  }
  const uint64_t t_last = ws.wvals.back();
  if (t_last != 1)
  {
    CRLEV& atk = lookup_atk(atk_table, t_last, N);
    crlev_homauto_to_impl(tmp, acc, t_last, atk, cr_ctx);
    std::swap(acc, tmp);
  }
  return acc;
}

void stage_prefix_assign(CRLEV& dst, const CRLEV& src, CRLWEContext& cr_ctx,
                         uint64_t gadget_L, uint64_t gadget_logB)
{
  crlev_ensure_shape(dst, cr_ctx.N, gadget_L, gadget_logB);
  dst = src;
}

void eval_stage_prefix_trie_to(
    std::vector<CRLEV>& out, CRLWEContext& cr_ctx, uint64_t N,
    uint64_t gadget_L, uint64_t gadget_logB,
    std::unordered_map<uint64_t, CRLEV>& atk_table,
    const std::vector<const CRGSW*>& enc,
    const std::vector<StagePrefixTrieNode>& trie, uint64_t node,
    const CRLEV* acc, std::vector<CRLEV>& tmp_stack, uint64_t depth)
{
  for (uint64_t row : trie[node].leaves)
  {
    if (acc == nullptr)
      crlev_assign_trivial_gadget(out[row], cr_ctx, gadget_L, gadget_logB);
    else
      stage_prefix_assign(out[row], *acc, cr_ctx, gadget_L, gadget_logB);
  }

  for (const auto& child : trie[node].children)
  {
    assert(depth < tmp_stack.size());
    CRLEV& next = tmp_stack[depth];
    const StagePrefixToken& token = child.first;
    if (token.kind == StagePrefixToken::Mul)
    {
      if (acc == nullptr)
        crlev_trivial_gadget_mul_crgsw_to_impl(next, gadget_L, gadget_logB,
                                                *enc[token.value], cr_ctx);
      else
        crlev_mul_crgsw_to_impl(next, *acc, *enc[token.value], cr_ctx);
    }
    else
    {
      assert(acc != nullptr);
      CRLEV& atk = lookup_atk(atk_table, token.value, N);
      crlev_homauto_to_impl(next, *acc, token.value, atk, cr_ctx);
    }
    eval_stage_prefix_trie_to(out, cr_ctx, N, gadget_L, gadget_logB, atk_table,
                              enc, trie, child.second, &next, tmp_stack,
                              depth + 1);
  }
}

void blindrotation_rlev_by_rgsw_prefix_shared_to(
    std::vector<CRLEV>& out, CRLWEContext& cr_ctx, uint64_t N,
    uint64_t gadget_L, uint64_t gadget_logB,
    std::unordered_map<uint64_t, CRLEV>& atk_table,
    const std::vector<const CRGSW*>& enc,
    const std::vector<std::vector<uint64_t>>& weight_matrix)
{
  uint64_t naive_mul = 0;
  uint64_t naive_auto = 0;
  uint64_t shared_mul = 0;
  uint64_t shared_auto = 0;
  const std::vector<StagePrefixTrieNode> trie = make_stage_prefix_trie(
      weight_matrix, N, naive_mul, naive_auto, shared_mul, shared_auto);
  out.resize(weight_matrix.size());
  std::vector<CRLEV> tmp_stack(trie.size());
  eval_stage_prefix_trie_to(out, cr_ctx, N, gadget_L, gadget_logB, atk_table,
                            enc, trie, 0, nullptr, tmp_stack, 0);
}

CRLWECiphertext blindrotation_rlwe_by_rgsw(
    AmortizedBootstrapContext& ctx, CRLWECiphertext acc,
    const std::vector<CRGSW>& enc, const std::vector<uint64_t>& weights,
    const char* trace_prefix = nullptr)
{
  CRLWEContext& cr_ctx = *ctx.cr_key.ctx;
  const uint64_t N = ctx.N;
  WeightScratch& ws = g_weight_scratch;
  collect_nonzero_weights(weights, enc.size(), N, ws);
  if (ws.idx.empty()) return acc;
  CRLWECiphertext tmp;
  crlwe_ensure_shape(tmp, N);
  for (std::size_t i = 0; i < ws.idx.size(); ++i)
  {
    crlwe_external_product_to(tmp, acc, enc[ws.idx[i]], cr_ctx);
    std::swap(acc, tmp);
    const uint64_t t =
        (i + 1 < ws.idx.size())
            ? nt::mul_mod(ws.wvals[i], inv_mod_cached(ws.wvals[i + 1], N), N)
            : ws.wvals[i];
    if (t != 1)
    {
      auto& atk_l2 =
          ctx.boot.use_three_layer ? ctx.rho3.atk_l2
                                            : ctx.rho2.atk_l2;
      CRLEV& atk = lookup_atk(atk_l2, t, N);
      crlwe_homauto_to_impl(tmp, acc, t, atk, cr_ctx);
      std::swap(acc, tmp);
    }
  }
  return acc;
}

CRLWECiphertext blindrotation_rlwe_by_rgsw_prebound(
    CRLWEContext& cr_ctx, uint64_t N, CRLWECiphertext acc,
    const std::vector<CRGSW>& enc, const std::vector<PreboundWeightStep>& chain,
    const char* trace_prefix = nullptr)
{
  if (chain.empty()) return acc;
  CRLWECiphertext tmp;
  crlwe_ensure_shape(tmp, N);
  for (std::size_t i = 0; i < chain.size(); ++i)
  {
    const PreboundWeightStep& step = chain[i];
    crlwe_external_product_to(tmp, acc, enc[step.idx], cr_ctx);
    std::swap(acc, tmp);
    if (step.atk != nullptr)
    {
      crlwe_homauto_to_impl(tmp, acc, step.t, *step.atk, cr_ctx);
      std::swap(acc, tmp);
    }
  }
  return acc;
}

void finish_extract_lwe_sample(AmortizedBootstrapContext& ctx,
                               std::vector<LWECiphertext>& out,
                               uint64_t out_index, CRLWECiphertext& cr,
                               uint64_t b_coeff, bool exact_dimred_gadget,
                               const LWEKey& cr_extract_key,
                               std::vector<uint64_t>* cr_phase_values)
{
  const uint64_t b = b_coeff % ctx.N;
  if (b != 0)
    crlwe_mul_monomial_inplace(cr, (ctx.N - b) % ctx.N, ctx.logq);
  LWECiphertext extracted = crlwe_extract_const_lwe(cr, ctx.logq);
  if (cr_phase_values)
    (*cr_phase_values)[out_index] = lwe_phase(extracted, cr_extract_key);
  out[out_index] =
      lwe_block_keyswitch(extracted, ctx.dimred_block_ksk, exact_dimred_gadget);
}

void scheme_switch_layer1_to_gsw(AmortizedBootstrapContext& ctx,
                                 std::vector<CRGSW>& out,
                                 const std::vector<CRLEV>& in)
{
  out.resize(in.size());
  CRLWEContext& cr_ctx = *ctx.cr_key.ctx;
  const uint64_t old_split_count = cr_ctx.fft_split_count_override;
  for (std::size_t i = 0; i < in.size(); ++i)
  {
    out[i].L = in[i].L;
    out[i].logB = in[i].logB;
    out[i].a = CRLEV{};
    out[i].b = CRLEV{};
    crlev_ensure_shape(out[i].a, cr_ctx.N, in[i].L, in[i].logB);
    crlev_ensure_shape(out[i].b, cr_ctx.N, in[i].L, in[i].logB);
    for (uint64_t j = 0; j < in[i].L; ++j) out[i].b.samples[j] = in[i].samples[j];
    crlev_drop_fft_cache(out[i].a);
    crlev_drop_fft_cache(out[i].b);

    cr_ctx.fft_split_count_override = ctx.boot.layer1_fft_split_count;
    const CRLEV& rlk =
        ctx.boot.use_three_layer ? ctx.rho3.rlk64 : ctx.rho2.rlk;
    for (uint64_t j = 0; j < in[i].L; ++j)
      crlwe_scheme_switch_to(out[i].a.samples[j], in[i].samples[j], rlk,
                             cr_ctx);

    cr_ctx.fft_split_count_override = ctx.boot.layer2_fft_split_count;
    crgsw_precompute_fft(out[i], cr_ctx);
    if (crlwe_drop_scheme_switch_coeffs_enabled())
      crgsw_drop_coefficients(out[i]);
  }
  cr_ctx.fft_split_count_override = old_split_count;
}

void scheme_switch_crlev_vector_to_gsw(AmortizedBootstrapContext& ctx,
                                       std::vector<CRGSW>& out,
                                       const std::vector<CRLEV>& in,
                                       const CRLEV& rlk,
                                       uint64_t input_split_count,
                                       uint64_t output_split_count)
{
  out.resize(in.size());
  CRLWEContext& cr_ctx = *ctx.cr_key.ctx;
  const uint64_t old_split_count = cr_ctx.fft_split_count_override;
  for (std::size_t i = 0; i < in.size(); ++i)
  {
    out[i].L = in[i].L;
    out[i].logB = in[i].logB;
    out[i].a = CRLEV{};
    out[i].b = CRLEV{};
    crlev_ensure_shape(out[i].a, cr_ctx.N, in[i].L, in[i].logB);
    crlev_ensure_shape(out[i].b, cr_ctx.N, in[i].L, in[i].logB);
    for (uint64_t j = 0; j < in[i].L; ++j) out[i].b.samples[j] = in[i].samples[j];
    crlev_drop_fft_cache(out[i].a);
    crlev_drop_fft_cache(out[i].b);

    cr_ctx.fft_split_count_override = input_split_count;
    for (uint64_t j = 0; j < in[i].L; ++j)
      crlwe_scheme_switch_to(out[i].a.samples[j], in[i].samples[j], rlk,
                             cr_ctx);

    cr_ctx.fft_split_count_override = output_split_count;
    crgsw_precompute_fft(out[i], cr_ctx);
    if (crlwe_drop_scheme_switch_coeffs_enabled())
      crgsw_drop_coefficients(out[i]);
  }
  cr_ctx.fft_split_count_override = old_split_count;
}

std::vector<uint64_t> bitrev_table(uint64_t g)
{
  const uint64_t bits = nt::log2_power_of_two(g);
  std::vector<uint64_t> out(g);
  for (uint64_t i = 0; i < g; ++i)
  {
    uint64_t x = i, y = 0;
    for (uint64_t j = 0; j < bits; ++j)
    {
      y = (y << 1) | (x & 1);
      x >>= 1;
    }
    out[i] = y;
  }
  return out;
}

void init_rho2_bootstrap_keys(AmortizedBootstrapContext& ctx)
{
  const BootstrapGadgetParams& boot = ctx.boot;
  {
    ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                   boot.layer1_fft_split_count);
    CRBSK bsk = cr_bsk_keygen(ctx.hat_s, boot.L0, boot.base_bit0, ctx.cr_key);
    ctx.rho2.bsk = std::move(bsk.samples);

    ctx.rho2.atk_l1.reserve(ctx.N > 2 ? ctx.N - 2 : 0);
    for (uint64_t t = 2; t < ctx.N; ++t)
      ctx.rho2.atk_l1.emplace(t, crlwe_make_atk(ctx.cr_key, t, boot.atk_l1_length,
                                                boot.atk_l1_base_bit));

    ctx.rho2.rlk =
        crlwe_make_rlk(ctx.cr_key, boot.rlk_length, boot.rlk_base_bit);
  }

  {
    ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                   boot.layer2_fft_split_count);
    const std::vector<uint64_t> atk_l2_list =
        compute_layer2_atk_list(ctx.g, ctx.rou_2g, ctx.N);
    ctx.rho2.atk_l2.reserve(atk_l2_list.size());
    for (uint64_t t : atk_l2_list)
      ctx.rho2.atk_l2.emplace(t, crlwe_make_atk(ctx.cr_key, t,
                                                boot.atk_l2_length,
                                                boot.atk_l2_base_bit));
  }
}

void init_rho3_stage0_keys(AmortizedBootstrapContext& ctx)
{
  const BootstrapGadgetParams& boot = ctx.boot;
  ScopedCRLWESplitOverride split(*ctx.cr_key.ctx, boot.layer1_fft_split_count);
  if (boot.use_three_layer)
  {
    ctx.rho3.bsk128 = cr_bsk128_keygen(ctx.hat_s, boot.L0, boot.base_bit0,
                                  ctx.cr_key);

    for (CRGSW128& gsw : ctx.rho3.bsk128)
    {
      crgsw128_precompute_fft(gsw, *ctx.cr_key.ctx);
      crgsw128_drop_a_coefficients(gsw);
    }

    ctx.rho3.rlk128_to64 =
        crlwe128_make_rlk(ctx.cr_key, boot.rlk_length, boot.rlk_base_bit);
    crlev128_precompute_fft(ctx.rho3.rlk128_to64, *ctx.cr_key.ctx);
    crlev128_drop_coefficients(ctx.rho3.rlk128_to64);

    ctx.rho3.atk_l1_128.reserve(ctx.N > 2 ? ctx.N - 2 : 0);
    for (uint64_t t = 2; t < ctx.N; ++t)
    {
      ctx.rho3.atk_l1_128.emplace(
          t, crlwe128_make_atk(ctx.cr_key, t, boot.atk_l1_length,
                               boot.atk_l1_base_bit));
      crlev128_precompute_fft(ctx.rho3.atk_l1_128.at(t), *ctx.cr_key.ctx);
      crlev128_drop_coefficients(ctx.rho3.atk_l1_128.at(t));
    }
    return;
  }

  CRBSK bsk = cr_bsk_keygen(ctx.hat_s, boot.L0, boot.base_bit0, ctx.cr_key);
  ctx.rho3.bsk64 = std::move(bsk.samples);

  ctx.rho3.atk_l1_64.reserve(ctx.N > 2 ? ctx.N - 2 : 0);
  for (uint64_t t = 2; t < ctx.N; ++t)
    ctx.rho3.atk_l1_64.emplace(
        t, crlwe_make_atk(ctx.cr_key, t, boot.atk_l1_length,
                          boot.atk_l1_base_bit));

  ctx.rho3.rlk64 =
      crlwe_make_rlk(ctx.cr_key, boot.rlk_length, boot.rlk_base_bit);
}

void init_rho3_stage_matrices_and_keys(AmortizedBootstrapContext& ctx)
{
  const BootstrapGadgetParams& boot = ctx.boot;
  {
    ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                   boot.layer2_fft_split_count);
    ctx.rho3.rlk_l2 =
        crlwe_make_rlk(ctx.cr_key, boot.rlk_l2_length, boot.rlk_l2_base_bit);
  }

  compute_three_layer_intt_matrices(
      ctx.g, ctx.rou_2g, ctx.N, boot.three_layer_l1,
      ctx.rho3.stage1_weights, ctx.rho3.stage2_weights);
  const std::vector<uint64_t> atk_l2_list =
      compute_stage_atk_list_from_matrix(ctx.rho3.stage1_weights, ctx.N);
  {
    ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                   boot.layer2_fft_split_count);
    ctx.rho3.atk_l2.reserve(atk_l2_list.size());
    for (uint64_t t : atk_l2_list)
      ctx.rho3.atk_l2.emplace(t, crlwe_make_atk(ctx.cr_key, t,
                                                boot.atk_l2_length,
                                                boot.atk_l2_base_bit));
  }

  const std::vector<uint64_t> atk_l3_list =
      compute_stage_atk_list_from_matrix(ctx.rho3.stage2_weights, ctx.N);
  {
    ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                   boot.layer3_fft_split_count);
    ctx.rho3.atk_l3.reserve(atk_l3_list.size());
    for (uint64_t t : atk_l3_list)
      ctx.rho3.atk_l3.emplace(t, crlwe_make_atk(ctx.cr_key, t, boot.atk_l3_length,
                                           boot.atk_l3_base_bit));
  }
}

}  // namespace

AmortizedBootstrapContext amortized_bootstrap_init(
    const std::vector<uint64_t>& s_mod_N, CRLWEKey cr_key, uint64_t l2,
    const BootstrapGadgetParams& boot, uint64_t dimred_L,
    uint64_t dimred_base_bit, uint64_t pack_L,
    uint64_t pack_base_bit, double lwe_sigma)
{
  assert(cr_key.ctx != nullptr);
  assert(!s_mod_N.empty());
  assert(nt::is_power_of_two(s_mod_N.size()));
  assert(boot.L0 > 0 && boot.base_bit0 > 0);
  assert(boot.L1 > 0 && boot.base_bit1 > 0);
  assert(boot.rlk_length > 0 && boot.rlk_base_bit > 0);
  assert(boot.atk_l1_length > 0 && boot.atk_l1_base_bit > 0);
  assert(boot.atk_l2_length > 0 && boot.atk_l2_base_bit > 0);
  if (boot.use_three_layer)
    set_stage0_q0_bits(boot.stage0_q0_bits);
  else
    set_stage0_q0_bits(128);
  const uint64_t stage0_bits =
      boot.use_three_layer ? boot.stage0_q0_bits : cr_key.ctx->logq;
  assert(boot.L0 * boot.base_bit0 <= stage0_bits);
  assert(boot.L1 * boot.base_bit1 <= cr_key.ctx->logq);
  assert(boot.rlk_length * boot.rlk_base_bit <= stage0_bits);
  assert(boot.atk_l1_length * boot.atk_l1_base_bit <= stage0_bits);
  assert(boot.atk_l2_length * boot.atk_l2_base_bit <= cr_key.ctx->logq);
  if (boot.use_three_layer)
  {
    assert(boot.L2 > 0 && boot.base_bit2 > 0);
    assert(boot.rlk_l2_length > 0 && boot.rlk_l2_base_bit > 0);
    assert(boot.atk_l3_length > 0 && boot.atk_l3_base_bit > 0);
    assert(boot.L2 * boot.base_bit2 <= cr_key.ctx->logq);
    assert(boot.rlk_l2_length * boot.rlk_l2_base_bit <= cr_key.ctx->logq);
    assert(boot.atk_l3_length * boot.atk_l3_base_bit <= cr_key.ctx->logq);
  }
  assert(dimred_L * dimred_base_bit <= cr_key.ctx->logq);
  assert(pack_L * pack_base_bit <= cr_key.ctx->logq);

  AmortizedBootstrapContext ctx;
  ctx.n = s_mod_N.size();
  ctx.l2 = l2;
  ctx.m = 1ULL << l2;
  assert(ctx.n % ctx.m == 0);
  ctx.g = ctx.n / ctx.m;
  assert(nt::is_power_of_two(ctx.g));
  ctx.N = cr_key.ctx->N;
  ctx.logq = cr_key.ctx->logq;
  ctx.cr_key = std::move(cr_key);
  ctx.boot = boot;
  ctx.s_mod_N = s_mod_N;
  for (uint64_t& x : ctx.s_mod_N) x %= ctx.N;

  ctx.rou_2g = nt::minimal_primitive_root(2 * ctx.g, ctx.N);
  ctx.basemul_twiddles =
      compute_basemul_twiddles(ctx.n, ctx.l2, ctx.N, ctx.rou_2g);
  ctx.hat_s = nc_ntt_forward_leveled(ctx.s_mod_N, ctx.rou_2g, 2 * ctx.g,
                                     ctx.N, ctx.l2);

  if (boot.use_three_layer)
  {
    init_rho3_stage0_keys(ctx);
    init_rho3_stage_matrices_and_keys(ctx);
  }
  else
  {
    init_rho2_bootstrap_keys(ctx);
  }

  std::vector<uint64_t> s_pow2 = secret_modN_to_pow2(ctx.s_mod_N, ctx.N, ctx.logq);
  ctx.lwe_key = lwe_key_from_secret(s_pow2, ctx.logq, lwe_sigma);
  ctx.dimred_block_ksk =
      lwe_block_keyswitch_keygen(ctx.cr_key.z, ctx.lwe_key, dimred_L,
                                 dimred_base_bit);

  ctx.revtrace_ctx =
      std::make_unique<RLWEContext>(ctx.n, ctx.logq, RingType::Negacyclic);
  ctx.revtrace_key.ctx = ctx.revtrace_ctx.get();
  ctx.revtrace_key.sigma = lwe_sigma;
  ctx.revtrace_key.s = s_pow2;
  ctx.revtrace_kset = revtrace_keygen(ctx.revtrace_key, pack_L, pack_base_bit);
  return ctx;
}

std::vector<uint64_t> amortized_bootstrap_expected_exponents(
    const AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff)
{
  assert(a_coeff.size() == ctx.n);
  std::vector<uint64_t> a_mod(ctx.n);
  for (std::size_t i = 0; i < ctx.n; ++i) a_mod[i] = a_coeff[i] % ctx.N;
  std::vector<uint64_t> hat_a =
      nc_ntt_forward_leveled(a_mod, ctx.rou_2g, 2 * ctx.g, ctx.N, ctx.l2);

  std::vector<uint64_t> u(ctx.n, 0);
  for (uint64_t blk = 0; blk < ctx.g; ++blk)
  {
    const uint64_t psi = ctx.basemul_twiddles[blk] % ctx.N;
    for (uint64_t col = 0; col < ctx.m; ++col)
    {
      uint64_t acc = 0;
      for (uint64_t j = 0; j < ctx.m; ++j)
      {
        const uint64_t idx = (col + ctx.m - j) % ctx.m;
        uint64_t wj = hat_a[blk * ctx.m + idx] % ctx.N;
        if (j > col) wj = nt::mul_mod(wj, psi, ctx.N);
        const uint64_t hs = ctx.hat_s[blk * ctx.m + j] % ctx.N;
        acc = nt::add_mod(acc, nt::mul_mod(wj, hs, ctx.N), ctx.N);
      }
      u[blk * ctx.m + col] = acc;
    }
  }
  return nc_ntt_inverse_leveled(u, ctx.rou_2g, 2 * ctx.g, ctx.N, ctx.l2);
}

std::vector<uint64_t> amortized_bootstrap_row_test_vector(
    const AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& test_vector,
    uint64_t row)
{
  assert(test_vector.size() == ctx.N);
  const uint64_t w = nt::inv_mod(ctx.rou_2g % ctx.N, ctx.N);
  const uint64_t inv_g = nt::inv_mod(ctx.g % ctx.N, ctx.N);
  const uint64_t d_row = nt::mul_mod(inv_g, nt::pow_mod(w, row, ctx.N), ctx.N);
  return poly_automorphism_cyclic(test_vector, d_row);
}

std::vector<CRLWECiphertext> amortized_bootstrap_run_crlwe(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& test_vector)
{
  assert(test_vector.size() == ctx.N);
  assert(ctx.rho2.bsk.size() == ctx.n);

  std::vector<uint64_t> a_mod(ctx.n);
  for (std::size_t i = 0; i < ctx.n; ++i) a_mod[i] = a_coeff[i] % ctx.N;
  std::vector<uint64_t> hat_a =
      nc_ntt_forward_leveled(a_mod, ctx.rou_2g, 2 * ctx.g, ctx.N, ctx.l2);

  std::vector<CRLWECiphertext> out(ctx.n);
  std::vector<const CRGSW*> enc_block(ctx.m);
  std::vector<uint64_t> weights(std::max(ctx.m, ctx.g));
  std::vector<CRLEV> layer1(ctx.g);
  std::vector<CRGSW> layer1_gsw(ctx.g);
  std::vector<uint64_t> br = bitrev_table(ctx.g);
  const uint64_t w = nt::inv_mod(ctx.rou_2g % ctx.N, ctx.N);
  const uint64_t omega = nt::mul_mod(w, w, ctx.N);
  const uint64_t inv_g = nt::inv_mod(ctx.g % ctx.N, ctx.N);

  std::vector<uint64_t> omega_pows(ctx.g, 1), w_pows(ctx.g, 1);
  for (uint64_t i = 1; i < ctx.g; ++i)
  {
    omega_pows[i] = nt::mul_mod(omega_pows[i - 1], omega, ctx.N);
    w_pows[i] = nt::mul_mod(w_pows[i - 1], w, ctx.N);
  }

  for (uint64_t r = 0; r < ctx.m; ++r)
  {
    {
      ScopedProfileStage profile_stage(0);
      ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                     ctx.boot.layer1_fft_split_count);
      for (uint64_t blk = 0; blk < ctx.g; ++blk)
      {
        const uint64_t psi = ctx.basemul_twiddles[blk] % ctx.N;
        for (uint64_t j = 0; j < ctx.m; ++j)
        {
          enc_block[j] = &ctx.rho2.bsk[blk * ctx.m + j];
          const uint64_t idx = (r + ctx.m - j) % ctx.m;
          uint64_t wj = hat_a[blk * ctx.m + idx] % ctx.N;
          if (j > r) wj = nt::mul_mod(wj, psi, ctx.N);
          weights[j] = wj;
        }
        layer1[blk] = blindrotation_rlev_by_rgsw_next_gadget(ctx, enc_block,
                                                             weights);
      }
      scheme_switch_layer1_to_gsw(ctx, layer1_gsw, layer1);
    }
    rebuild_crgsw_fft_for_layer(layer1_gsw, *ctx.cr_key.ctx,
                                ctx.boot.layer2_fft_split_count);

    {
      ScopedProfileStage profile_stage(1);
      ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                     ctx.boot.layer2_fft_split_count);
      for (uint64_t row = 0; row < ctx.g; ++row)
      {
        const uint64_t row_scale = nt::mul_mod(inv_g, w_pows[row], ctx.N);
        for (uint64_t k = 0; k < ctx.g; ++k)
        {
          const uint64_t e = (row * br[k]) & (ctx.g - 1);
          weights[k] = nt::mul_mod(row_scale, omega_pows[e], ctx.N);
        }
        CRLWECiphertext acc = crlwe_zero(ctx.N);
        acc.b = test_vector;
        out[row * ctx.m + r] =
            blindrotation_rlwe_by_rgsw(ctx, std::move(acc), layer1_gsw, weights);
      }
    }
  }
  return out;
}

std::vector<LWECiphertext> amortized_bootstrap_run_lwe(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget)
{
  return amortized_bootstrap_run_extract_lwe(ctx, a_coeff, b_coeff, test_vector,
                                             exact_dimred_gadget, nullptr);
}

std::vector<LWECiphertext> amortized_bootstrap_run_extract_lwe_rho3(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget,
    std::vector<uint64_t>* cr_phase_values)
{
  assert(test_vector.size() == ctx.N);
  assert(a_coeff.size() == ctx.n && b_coeff.size() == ctx.n);
  assert(ctx.boot.use_three_layer);
  if (!ctx.rho3.bsk128.empty())
    assert(ctx.rho3.bsk128.size() == ctx.n);
  else
    assert(ctx.rho3.bsk64.size() == ctx.n);

  std::vector<uint64_t> a_mod(ctx.n);
  for (std::size_t i = 0; i < ctx.n; ++i) a_mod[i] = a_coeff[i] % ctx.N;
  std::vector<uint64_t> hat_a =
      nc_ntt_forward_leveled(a_mod, ctx.rou_2g, 2 * ctx.g, ctx.N, ctx.l2);
  const std::vector<uint64_t> expected_exponents =
      amortized_bootstrap_expected_exponents(ctx, a_coeff);

  std::vector<LWECiphertext> out(ctx.n);
  if (cr_phase_values) cr_phase_values->assign(ctx.n, 0);
  LWEKey cr_extract_key =
      lwe_key_from_secret(ctx.cr_key.z, ctx.logq, /*sigma=*/0.0);

  assert(ctx.rho3.stage1_weights.size() == ctx.g);
  assert(ctx.rho3.stage2_weights.size() == ctx.g);
  std::vector<const CRGSW*> enc_stage(ctx.g);
  const bool use_stage0_u128 = !ctx.rho3.bsk128.empty();
  std::vector<const CRGSW*> enc_block(ctx.m);
  std::vector<const CRGSW128*> enc_block128(ctx.m);
  std::vector<CRLEV> layer1(ctx.g);
  std::vector<CRLEV128> layer1_128(ctx.g);
  std::vector<CRGSW> layer1_gsw(ctx.g);
  std::vector<CRLEV> layer2(ctx.g);
  std::vector<CRGSW> layer2_gsw(ctx.g);
  std::vector<uint64_t> stage0_plain(ctx.g);
  std::vector<uint64_t> block_weights(ctx.m);
  const uint64_t full_w = nt::inv_mod(ctx.rou_2g % ctx.N, ctx.N);
  const uint64_t full_inv_g = nt::inv_mod(ctx.g % ctx.N, ctx.N);
  std::vector<Stage2RowPlan> stage2_row_plans(ctx.g);
  for (uint64_t row = 0; row < ctx.g; ++row)
  {
    Stage2RowPlan& plan = stage2_row_plans[row];
    plan.weights = ctx.rho3.stage2_weights[row];
    WeightScratch scratch;
    collect_nonzero_weights(plan.weights, ctx.g, ctx.N, scratch);
    plan.chain.clear();
    plan.chain.reserve(scratch.idx.size());
    for (std::size_t k = 0; k < scratch.idx.size(); ++k)
    {
      const uint64_t t =
          (k + 1 < scratch.idx.size())
              ? nt::mul_mod(scratch.wvals[k],
                            inv_mod_cached(scratch.wvals[k + 1], ctx.N),
                            ctx.N)
              : scratch.wvals[k];
      plan.chain.push_back(PreboundWeightStep{
          scratch.idx[k], t, t == 1 ? nullptr : &lookup_atk(ctx.rho3.atk_l3, t, ctx.N)});
    }
    plan.desired_lut_alpha =
        nt::mul_mod(full_inv_g, nt::pow_mod(full_w, row, ctx.N), ctx.N);
    plan.stage_lut_alpha = first_nonzero_weight(plan.weights, ctx.N);
    plan.lut_beta =
        nt::mul_mod(plan.desired_lut_alpha,
                    inv_mod_cached(plan.stage_lut_alpha, ctx.N), ctx.N);
    plan.lut_test_vector =
        (plan.lut_beta == 1)
            ? test_vector
            : poly_automorphism_cyclic(test_vector, plan.lut_beta);
  }

  for (uint64_t r = 0; r < ctx.m; ++r)
    {
      {
        ScopedProfileStage profile_stage(0);
        ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                       ctx.boot.layer1_fft_split_count);
        for (uint64_t blk = 0; blk < ctx.g; ++blk)
        {
          const uint64_t psi = ctx.basemul_twiddles[blk] % ctx.N;
          for (uint64_t j = 0; j < ctx.m; ++j)
          {
            if (use_stage0_u128)
              enc_block128[j] = &ctx.rho3.bsk128[blk * ctx.m + j];
            else
              enc_block[j] = &ctx.rho3.bsk64[blk * ctx.m + j];
            const uint64_t idx = (r + ctx.m - j) % ctx.m;
            uint64_t wj = hat_a[blk * ctx.m + idx] % ctx.N;
            if (j > r) wj = nt::mul_mod(wj, psi, ctx.N);
            block_weights[j] = wj;
          }
          uint64_t plain = 0;
          for (uint64_t j = 0; j < ctx.m; ++j)
          {
            const uint64_t hs = ctx.hat_s[blk * ctx.m + j] % ctx.N;
            plain = nt::add_mod(
                plain, nt::mul_mod(block_weights[j] % ctx.N, hs, ctx.N),
                ctx.N);
          }
          stage0_plain[blk] = plain;
          if (use_stage0_u128)
          {
            blindrotation_rlev128_by_rgsw128_next_gadget_to(
                layer1_128[blk], ctx, enc_block128, block_weights);
          }
          else
          {
            layer1[blk] = blindrotation_rlev_by_rgsw_next_gadget(
                ctx, enc_block, block_weights);
          }
        }
        if (use_stage0_u128)
          scheme_switch_layer1_128_to_gsw64(ctx, layer1_gsw, layer1_128);
        else
          scheme_switch_layer1_to_gsw(ctx, layer1_gsw, layer1);
      }

      rebuild_crgsw_fft_for_layer(layer1_gsw, *ctx.cr_key.ctx,
                                  ctx.boot.layer2_fft_split_count);
      for (uint64_t k = 0; k < ctx.g; ++k) enc_stage[k] = &layer1_gsw[k];

      {
        ScopedProfileStage profile_stage(1);
        ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                       ctx.boot.layer2_fft_split_count);
        if (ctx.boot.three_layer_prefix_stage1)
        {
          blindrotation_rlev_by_rgsw_prefix_shared_to(
              layer2, *ctx.cr_key.ctx, ctx.N, ctx.boot.L2,
              ctx.boot.base_bit2, ctx.rho3.atk_l2, enc_stage,
              ctx.rho3.stage1_weights);
        }
        else
        {
          for (uint64_t mid = 0; mid < ctx.g; ++mid)
          {
            layer2[mid] = blindrotation_rlev_by_rgsw_with_gadget(
                *ctx.cr_key.ctx, ctx.N, ctx.boot.L2, ctx.boot.base_bit2,
                ctx.rho3.atk_l2, enc_stage, ctx.rho3.stage1_weights[mid]);
          }
        }
        scheme_switch_crlev_vector_to_gsw(
            ctx, layer2_gsw, layer2, ctx.rho3.rlk_l2,
            ctx.boot.layer2_fft_split_count, ctx.boot.layer3_fft_split_count);
      }

      rebuild_crgsw_fft_for_layer(layer2_gsw, *ctx.cr_key.ctx,
                                  ctx.boot.layer3_fft_split_count);

      {
        ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                       ctx.boot.layer3_fft_split_count);
        for (uint64_t row = 0; row < ctx.g; ++row)
        {
          CRLWECiphertext acc = crlwe_zero(ctx.N);
          const Stage2RowPlan& row_plan = stage2_row_plans[row];
          const uint64_t i = row * ctx.m + r;
          acc.b = row_plan.lut_test_vector;
          CRLWECiphertext cr;
          {
            ScopedProfileStage profile_stage(2);
            cr = blindrotation_rlwe_by_rgsw_prebound(
                *ctx.cr_key.ctx, ctx.N, std::move(acc), layer2_gsw,
                row_plan.chain, nullptr);
          }
          {
            ScopedProfileStage extract_stage(3);
            finish_extract_lwe_sample(ctx, out, i, cr, b_coeff[i],
                                      exact_dimred_gadget, cr_extract_key,
                                      cr_phase_values);
          }
        }
      }
    }
  return out;
}

std::vector<LWECiphertext> amortized_bootstrap_run_extract_lwe_rho2(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget,
    std::vector<uint64_t>* cr_phase_values)
{
  assert(test_vector.size() == ctx.N);
  assert(a_coeff.size() == ctx.n && b_coeff.size() == ctx.n);
  assert(!ctx.boot.use_three_layer);
  assert(ctx.rho2.bsk.size() == ctx.n);
  std::vector<uint64_t> a_mod(ctx.n);
  for (std::size_t i = 0; i < ctx.n; ++i) a_mod[i] = a_coeff[i] % ctx.N;
  std::vector<uint64_t> hat_a =
      nc_ntt_forward_leveled(a_mod, ctx.rou_2g, 2 * ctx.g, ctx.N, ctx.l2);

  std::vector<LWECiphertext> out(ctx.n);
  if (cr_phase_values) cr_phase_values->assign(ctx.n, 0);
  LWEKey cr_extract_key =
      lwe_key_from_secret(ctx.cr_key.z, ctx.logq, /*sigma=*/0.0);

  std::vector<const CRGSW*> enc_block(ctx.m);
  std::vector<uint64_t> weights(std::max(ctx.m, ctx.g));
  std::vector<CRLEV> layer1(ctx.g);
  std::vector<CRGSW> layer1_gsw(ctx.g);
  std::vector<uint64_t> br = bitrev_table(ctx.g);
  const uint64_t w = nt::inv_mod(ctx.rou_2g % ctx.N, ctx.N);
  const uint64_t omega = nt::mul_mod(w, w, ctx.N);
  const uint64_t inv_g = nt::inv_mod(ctx.g % ctx.N, ctx.N);

  std::vector<uint64_t> omega_pows(ctx.g, 1), w_pows(ctx.g, 1);
  for (uint64_t i = 1; i < ctx.g; ++i)
  {
    omega_pows[i] = nt::mul_mod(omega_pows[i - 1], omega, ctx.N);
    w_pows[i] = nt::mul_mod(w_pows[i - 1], w, ctx.N);
  }

  for (uint64_t r = 0; r < ctx.m; ++r)
  {
    {
      ScopedProfileStage profile_stage(0);
      ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                     ctx.boot.layer1_fft_split_count);
      for (uint64_t blk = 0; blk < ctx.g; ++blk)
      {
        const uint64_t psi = ctx.basemul_twiddles[blk] % ctx.N;
        for (uint64_t j = 0; j < ctx.m; ++j)
        {
          enc_block[j] = &ctx.rho2.bsk[blk * ctx.m + j];
          const uint64_t idx = (r + ctx.m - j) % ctx.m;
          uint64_t wj = hat_a[blk * ctx.m + idx] % ctx.N;
          if (j > r) wj = nt::mul_mod(wj, psi, ctx.N);
          weights[j] = wj;
        }
        layer1[blk] = blindrotation_rlev_by_rgsw_next_gadget(ctx, enc_block,
                                                             weights);
      }
      scheme_switch_layer1_to_gsw(ctx, layer1_gsw, layer1);
    }
    rebuild_crgsw_fft_for_layer(layer1_gsw, *ctx.cr_key.ctx,
                                ctx.boot.layer2_fft_split_count);

    {
      ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                     ctx.boot.layer2_fft_split_count);
      for (uint64_t row = 0; row < ctx.g; ++row)
      {
        CRLWECiphertext cr;
        {
          ScopedProfileStage profile_stage(1);
          const uint64_t row_scale = nt::mul_mod(inv_g, w_pows[row], ctx.N);
          for (uint64_t k = 0; k < ctx.g; ++k)
          {
            const uint64_t e = (row * br[k]) & (ctx.g - 1);
            weights[k] = nt::mul_mod(row_scale, omega_pows[e], ctx.N);
          }
          CRLWECiphertext acc = crlwe_zero(ctx.N);
          acc.b = test_vector;
          cr = blindrotation_rlwe_by_rgsw(ctx, std::move(acc), layer1_gsw,
                                          weights, nullptr);
        }
        const uint64_t i = row * ctx.m + r;
        {
          ScopedProfileStage extract_stage(3);
          finish_extract_lwe_sample(ctx, out, i, cr, b_coeff[i],
                                    exact_dimred_gadget, cr_extract_key,
                                    cr_phase_values);
        }
      }
    }
  }
  return out;
}

std::vector<LWECiphertext> amortized_bootstrap_run_extract_lwe(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget,
    std::vector<uint64_t>* cr_phase_values)
{
  if (ctx.boot.use_three_layer)
    return amortized_bootstrap_run_extract_lwe_rho3(
        ctx, a_coeff, b_coeff, test_vector, exact_dimred_gadget,
        cr_phase_values);
  return amortized_bootstrap_run_extract_lwe_rho2(
      ctx, a_coeff, b_coeff, test_vector, exact_dimred_gadget,
      cr_phase_values);
}

std::vector<LWECiphertext> amortized_bootstrap_run_extract_lwe_row_tvs(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<std::vector<uint64_t>>& test_vectors_per_row,
    bool exact_dimred_gadget, std::vector<uint64_t>* cr_phase_values)
{
  assert(test_vectors_per_row.size() == ctx.g);
  for (const std::vector<uint64_t>& tv : test_vectors_per_row)
    assert(tv.size() == ctx.N);
  assert(a_coeff.size() == ctx.n && b_coeff.size() == ctx.n);
  assert(ctx.rho2.bsk.size() == ctx.n);
  std::vector<uint64_t> a_mod(ctx.n);
  for (std::size_t i = 0; i < ctx.n; ++i) a_mod[i] = a_coeff[i] % ctx.N;
  std::vector<uint64_t> hat_a =
      nc_ntt_forward_leveled(a_mod, ctx.rou_2g, 2 * ctx.g, ctx.N, ctx.l2);

  std::vector<LWECiphertext> out(ctx.n);
  if (cr_phase_values) cr_phase_values->assign(ctx.n, 0);
  LWEKey cr_extract_key =
      lwe_key_from_secret(ctx.cr_key.z, ctx.logq, /*sigma=*/0.0);

  std::vector<const CRGSW*> enc_block(ctx.m);
  std::vector<uint64_t> weights(std::max(ctx.m, ctx.g));
  std::vector<CRLEV> layer1(ctx.g);
  std::vector<CRGSW> layer1_gsw(ctx.g);
  std::vector<uint64_t> br = bitrev_table(ctx.g);
  const uint64_t w = nt::inv_mod(ctx.rou_2g % ctx.N, ctx.N);
  const uint64_t omega = nt::mul_mod(w, w, ctx.N);
  const uint64_t inv_g = nt::inv_mod(ctx.g % ctx.N, ctx.N);

  std::vector<uint64_t> omega_pows(ctx.g, 1), w_pows(ctx.g, 1);
  for (uint64_t i = 1; i < ctx.g; ++i)
  {
    omega_pows[i] = nt::mul_mod(omega_pows[i - 1], omega, ctx.N);
    w_pows[i] = nt::mul_mod(w_pows[i - 1], w, ctx.N);
  }

  for (uint64_t r = 0; r < ctx.m; ++r)
  {
    {
      ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                     ctx.boot.layer1_fft_split_count);
      for (uint64_t blk = 0; blk < ctx.g; ++blk)
      {
        const uint64_t psi = ctx.basemul_twiddles[blk] % ctx.N;
        for (uint64_t j = 0; j < ctx.m; ++j)
        {
          enc_block[j] = &ctx.rho2.bsk[blk * ctx.m + j];
          const uint64_t idx = (r + ctx.m - j) % ctx.m;
          uint64_t wj = hat_a[blk * ctx.m + idx] % ctx.N;
          if (j > r) wj = nt::mul_mod(wj, psi, ctx.N);
          weights[j] = wj;
        }
        layer1[blk] = blindrotation_rlev_by_rgsw_next_gadget(ctx, enc_block,
                                                             weights);
      }
      scheme_switch_layer1_to_gsw(ctx, layer1_gsw, layer1);
    }
    rebuild_crgsw_fft_for_layer(layer1_gsw, *ctx.cr_key.ctx,
                                ctx.boot.layer2_fft_split_count);

    {
      ScopedCRLWESplitOverride split(*ctx.cr_key.ctx,
                                     ctx.boot.layer2_fft_split_count);
      for (uint64_t row = 0; row < ctx.g; ++row)
      {
        const uint64_t row_scale = nt::mul_mod(inv_g, w_pows[row], ctx.N);
        for (uint64_t k = 0; k < ctx.g; ++k)
        {
          const uint64_t e = (row * br[k]) & (ctx.g - 1);
          weights[k] = nt::mul_mod(row_scale, omega_pows[e], ctx.N);
        }
        CRLWECiphertext acc = crlwe_zero(ctx.N);
        acc.b = test_vectors_per_row[row];
        CRLWECiphertext cr =
            blindrotation_rlwe_by_rgsw(ctx, std::move(acc), layer1_gsw, weights,
                                       nullptr);
        const uint64_t i = row * ctx.m + r;
        const uint64_t b = b_coeff[i] % ctx.N;
        if (b != 0) crlwe_mul_monomial_inplace(cr, (ctx.N - b) % ctx.N, ctx.logq);
        LWECiphertext extracted = crlwe_extract_const_lwe(cr, ctx.logq);
        if (cr_phase_values)
          (*cr_phase_values)[i] = lwe_phase(extracted, cr_extract_key);
        out[i] = lwe_block_keyswitch(extracted, ctx.dimred_block_ksk,
                                     exact_dimred_gadget);
      }
    }
  }
  return out;
}

RLWECiphertext amortized_bootstrap_run_full(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget,
    bool exact_revtrace_gadget)
{
  std::vector<LWECiphertext> lwe =
      amortized_bootstrap_run_lwe(ctx, a_coeff, b_coeff, test_vector,
                                  exact_dimred_gadget);
  {
    ScopedProfileStage pack_stage(3);
    return revtrace_pack(lwe, ctx.revtrace_kset, exact_revtrace_gadget);
  }
}

void amortized_bootstrap_reset_stage_timing()
{
  BootstrapProfile& p = boot_profile();
  for (std::size_t i = 0; i < BootstrapProfile::kStageCount; ++i)
  {
    p.stage_calls[i] = 0;
    p.stage_wall_ms[i] = 0.0;
  }
}

std::array<double, 4> amortized_bootstrap_stage_timing_ms()
{
  BootstrapProfile& p = boot_profile();
  return {p.stage_wall_ms[0], p.stage_wall_ms[1], p.stage_wall_ms[2],
          p.stage_wall_ms[3]};
}
