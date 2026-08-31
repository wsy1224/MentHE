#include "dimred_keyswitch.h"

#include "fft_poly.h"
#include "pow2_arith.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{

uint64_t digit_pow2(uint64_t x, uint64_t logq, uint64_t L, uint64_t base_bit,
                    uint64_t digit_i, bool exact)
{
  assert(digit_i < L);
  assert(L * base_bit <= logq);
  if (exact) assert(L * base_bit == logq);
  const uint64_t ignore = logq - L * base_bit;
  const uint64_t h_bit = logq - (digit_i + 1) * base_bit;
  const uint64_t digit_mask = base_bit == 64 ? ~0ULL : ((1ULL << base_bit) - 1);
  uint64_t offset = 0;
  if (!exact && ignore > 0) offset = 1ULL << (ignore - 1);
  x = (x + offset) & pow2::mask64(logq);
  return (h_bit >= 64 ? 0 : (x >> h_bit)) & digit_mask;
}

std::size_t cache_offset(const RLWEGLevFFTCache& cache, uint64_t sample,
                         uint64_t component, uint64_t limb)
{
  return (((static_cast<std::size_t>(sample) * 2 + component) *
               cache.limb_count +
           limb) *
          cache.freq_size * 2);
}

uint64_t ceil_div_u64(uint64_t a, uint64_t b)
{
  assert(b != 0);
  return (a + b - 1) / b;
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

bool use_single_limb_spectrum(std::size_t, uint64_t base_bit)
{
  return fft_single_limb_enabled() && base_bit <= single_limb_max_base();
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

uint64_t choose_fft_limb_bits(std::size_t n, uint64_t base_bit)
{
  const uint64_t forced_splits = forced_split_count();
  if (forced_splits != 0) return limb_bits_from_split_count(forced_splits);
  if (use_single_limb_spectrum(n, base_bit)) return 64;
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
      base_bit >= 64 ? 18446744073709551615.0L
                     : static_cast<long double>((1ULL << base_bit) - 1ULL);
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

uint64_t cache_limb_shift(const RLWEGLevFFTCache& cache, uint64_t limb)
{
  return cache.single_limb ? 0 : cache.limb_bits * limb;
}

bool cache_uses_approximate_inverse(std::size_t n, uint64_t base_bit)
{
  return fft_fast_approx_enabled() || choose_fft_limb_bits(n, base_bit) == 64;
}

std::vector<uint64_t> digit_poly_pow2(const std::vector<uint64_t>& in,
                                      uint64_t logq, uint64_t L,
                                      uint64_t base_bit, uint64_t digit_i,
                                      bool exact)
{
  std::vector<uint64_t> out(in.size());
  for (std::size_t i = 0; i < in.size(); ++i)
    out[i] = digit_pow2(in[i], logq, L, base_bit, digit_i, exact);
  return out;
}

std::vector<uint64_t> make_tilde_block(const std::vector<uint64_t>& secret,
                                       std::size_t block, std::size_t block_n,
                                       uint64_t logq)
{
  std::vector<uint64_t> out(block_n, 0);
  const std::size_t base = block * block_n;
  if (base < secret.size()) out[0] = secret[base] & pow2::mask64(logq);
  for (std::size_t r = 1; r < block_n; ++r)
  {
    const std::size_t idx = base + (block_n - r);
    const uint64_t x = (idx < secret.size()) ? secret[idx] : 0;
    out[r] = pow2::neg64(x, logq);
  }
  return out;
}

void zero_rlwe(RLWECiphertext& ct)
{
  std::fill(ct.a.begin(), ct.a.end(), 0);
  std::fill(ct.b.begin(), ct.b.end(), 0);
}

void drop_rlwe_glev_coefficients(RLWEGLev& lev)
{
  if (!lev.fft_cache)
    throw std::runtime_error("cannot drop RLWEGLev coefficients before FFT cache exists");
  lev.samples.clear();
  lev.samples.shrink_to_fit();
}

RLWEGLev rlwe_glev_encrypt_poly(const std::vector<uint64_t>& message,
                                RLWEKey& key, uint64_t L, uint64_t base_bit)
{
  assert(key.ctx != nullptr);
  RLWEContext& ctx = *key.ctx;
  assert(message.size() == ctx.N);
  assert(L > 0 && base_bit > 0 && L * base_bit <= ctx.logq);

  RLWEGLev lev;
  lev.L = L;
  lev.base_bit = base_bit;
  lev.samples.reserve(L);
  for (uint64_t j = 0; j < L; ++j)
  {
    const uint64_t shift = ctx.logq - (j + 1) * base_bit;
    std::vector<uint64_t> scaled(ctx.N);
    for (std::size_t i = 0; i < ctx.N; ++i)
      scaled[i] = pow2::shl64(message[i], shift, ctx.logq);
    lev.samples.push_back(rlwe_encrypt_poly(scaled, key));
  }
  return lev;
}

const RLWEGLevFFTCache& ensure_rlwe_glev_fft_cache(const RLWEGLev& lev,
                                                   RLWEContext& ctx)
{
  const uint64_t limb_bits = choose_fft_limb_bits(ctx.N, lev.base_bit);
  const bool approximate = cache_uses_approximate_inverse(ctx.N, lev.base_bit);
  const bool single_limb = use_single_limb_spectrum(ctx.N, lev.base_bit);
  if (lev.fft_cache && lev.fft_cache->N == ctx.N &&
      lev.fft_cache->fft_size == ctx.poly.fft().fft_size() &&
      lev.fft_cache->freq_size == ctx.poly.fft().freq_size() &&
      lev.fft_cache->L == lev.L &&
      lev.fft_cache->base_bit == lev.base_bit &&
      lev.fft_cache->limb_bits == limb_bits &&
      lev.fft_cache->split_count == lev.fft_cache->limb_count &&
      lev.fft_cache->single_limb == single_limb &&
      lev.fft_cache->approximate == approximate)
  {
    return *lev.fft_cache;
  }

  if (lev.samples.empty())
    throw std::runtime_error("RLWEGLev key is missing FFT cache and coefficients");

  auto cache = std::make_shared<RLWEGLevFFTCache>();
  cache->N = ctx.N;
  cache->fft_size = ctx.poly.fft().fft_size();
  cache->freq_size = ctx.poly.fft().freq_size();
  cache->L = lev.L;
  cache->base_bit = lev.base_bit;
  cache->limb_bits = limb_bits;
  cache->single_limb = single_limb;
  cache->limb_count =
      cache->single_limb ? 1 : (64 + limb_bits - 1) / limb_bits;
  cache->split_count = cache->limb_count;
  cache->output_shift = 0;
  cache->approximate = approximate;
  cache->spectra.assign(static_cast<std::size_t>(lev.L) * 2 *
                            cache->limb_count * cache->freq_size * 2,
                        0.0);

  for (uint64_t j = 0; j < lev.L; ++j)
  {
    assert(lev.samples[j].a.size() == ctx.N &&
           lev.samples[j].b.size() == ctx.N);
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

struct RLWEGLevMulWorkspace
{
  std::size_t N = 0;
  uint64_t L = 0;
  std::size_t freq_size = 0;
  std::vector<uint64_t> digit;
  std::vector<double> digit_freqs;
  std::vector<double> acc_a;
  std::vector<double> acc_b;
  RLWECiphertext prod;

  void ensure(std::size_t n, uint64_t l, std::size_t freq)
  {
    if (N == n && L == l && freq_size == freq) return;
    N = n;
    L = l;
    freq_size = freq;
    digit.assign(N, 0);
    digit_freqs.assign(static_cast<std::size_t>(L) * freq_size * 2, 0.0);
    acc_a.assign(freq_size * 2, 0.0);
    acc_b.assign(freq_size * 2, 0.0);
    prod.a.assign(N, 0);
    prod.b.assign(N, 0);
  }
};

thread_local RLWEGLevMulWorkspace g_rlwe_glev_mul_ws;

double* digit_freq_ptr(RLWEGLevMulWorkspace& ws, uint64_t j)
{
  return ws.digit_freqs.data() +
         static_cast<std::size_t>(j) * ws.freq_size * 2;
}

void rlwe_submul_glev_inplace(RLWECiphertext& out,
                              const std::vector<uint64_t>& poly,
                              const RLWEGLev& lev, RLWEContext& ctx,
                              bool exact_gadget)
{
  assert(poly.size() == ctx.N);
  assert(out.a.size() == ctx.N && out.b.size() == ctx.N);
  const RLWEGLevFFTCache& cache = ensure_rlwe_glev_fft_cache(lev, ctx);
  g_rlwe_glev_mul_ws.ensure(ctx.N, lev.L, cache.freq_size);
  RLWEGLevMulWorkspace& ws = g_rlwe_glev_mul_ws;

  for (uint64_t j = 0; j < lev.L; ++j)
  {
    ws.digit = digit_poly_pow2(poly, ctx.logq, lev.L, lev.base_bit, j,
                               exact_gadget);
    ctx.poly.fft().forward_signed_poly(digit_freq_ptr(ws, j), ws.digit.data());
  }

  zero_rlwe(ws.prod);
  for (uint64_t limb = 0; limb < cache.limb_count; ++limb)
  {
    std::fill(ws.acc_a.begin(), ws.acc_a.end(), 0.0);
    std::fill(ws.acc_b.begin(), ws.acc_b.end(), 0.0);
    for (uint64_t j = 0; j < lev.L; ++j)
    {
      const double* d = digit_freq_ptr(ws, j);
      ctx.poly.fft().pointwise_mul_add_pair(
          ws.acc_a.data(), ws.acc_b.data(), d,
          cache.spectra.data() + cache_offset(cache, j, 0, limb),
          cache.spectra.data() + cache_offset(cache, j, 1, limb));
    }

    if (cache.approximate)
    {
      ctx.poly.fft().inverse_fold_add_pair_mod_2_64_approx(
          ws.prod.a.data(), ws.prod.b.data(), ws.acc_a.data(), ws.acc_b.data(),
          ctx.ring, cache_limb_shift(cache, limb));
    }
    else
    {
      ctx.poly.fft().inverse_fold_add_pair(ws.prod.a.data(), ws.prod.b.data(),
                                           ws.acc_a.data(), ws.acc_b.data(),
                                           cache_limb_shift(cache, limb),
                                           ctx.ring);
    }
  }

  for (std::size_t i = 0; i < ctx.N; ++i)
  {
    out.a[i] = pow2::sub64(out.a[i], ws.prod.a[i], ctx.logq);
    out.b[i] = pow2::sub64(out.b[i], ws.prod.b[i], ctx.logq);
  }
}

}  // namespace

LWEBlockKeySwitchKey lwe_block_keyswitch_keygen(
    const std::vector<uint64_t>& input_secret, const LWEKey& out_key,
    uint64_t L, uint64_t base_bit)
{
  assert(L > 0 && base_bit > 0);
  assert(L * base_bit <= out_key.logq);
  assert(!out_key.s.empty());

  LWEBlockKeySwitchKey ksk;
  ksk.logq = out_key.logq;
  ksk.L = L;
  ksk.base_bit = base_bit;
  ksk.input_n = input_secret.size();
  ksk.block_n = out_key.n;
  ksk.block_count = ceil_div_u64(ksk.input_n, ksk.block_n);
  ksk.out_key = out_key;
  ksk.rlwe_ctx = std::make_shared<RLWEContext>(ksk.block_n, ksk.logq,
                                               RingType::Negacyclic);
  ksk.rlwe_key.ctx = ksk.rlwe_ctx.get();
  ksk.rlwe_key.sigma = out_key.sigma;
  ksk.rlwe_key.s = out_key.s;

  ksk.blocks.reserve(ksk.block_count);
  for (std::size_t blk = 0; blk < ksk.block_count; ++blk)
  {
    std::vector<uint64_t> tilde =
        make_tilde_block(input_secret, blk, ksk.block_n, ksk.logq);
    ksk.blocks.push_back(rlwe_glev_encrypt_poly(tilde, ksk.rlwe_key, L,
                                                base_bit));
    ensure_rlwe_glev_fft_cache(ksk.blocks.back(), *ksk.rlwe_ctx);
    drop_rlwe_glev_coefficients(ksk.blocks.back());
  }
  return ksk;
}

LWECiphertext lwe_block_keyswitch(const LWECiphertext& in,
                                  const LWEBlockKeySwitchKey& ksk,
                                  bool exact_gadget)
{
  assert(in.a.size() == ksk.input_n);
  assert(ksk.rlwe_ctx != nullptr);
  assert(ksk.blocks.size() == ksk.block_count);
  if (exact_gadget) assert(ksk.L * ksk.base_bit == ksk.logq);

  RLWEContext& ctx = *ksk.rlwe_ctx;
  RLWECiphertext acc;
  acc.a.assign(ksk.block_n, 0);
  acc.b.assign(ksk.block_n, 0);
  acc.b[0] = in.b & pow2::mask64(ksk.logq);

  std::vector<uint64_t> block_poly(ksk.block_n, 0);
  for (std::size_t blk = 0; blk < ksk.block_count; ++blk)
  {
    const std::size_t base = blk * ksk.block_n;
    std::fill(block_poly.begin(), block_poly.end(), 0);
    for (std::size_t i = 0; i < ksk.block_n; ++i)
    {
      const std::size_t idx = base + i;
      if (idx < in.a.size()) block_poly[i] = in.a[idx] & pow2::mask64(ksk.logq);
    }
    rlwe_submul_glev_inplace(acc, block_poly, ksk.blocks[blk], ctx,
                             exact_gadget);
  }

  LWECiphertext out;
  out.logq = ksk.logq;
  out.a.assign(ksk.out_key.n, 0);
  out.b = acc.b[0] & pow2::mask64(ksk.logq);
  out.a[0] = acc.a[0] & pow2::mask64(ksk.logq);
  for (std::size_t i = 1; i < ksk.out_key.n; ++i)
    out.a[i] = pow2::neg64(acc.a[ksk.block_n - i], ksk.logq);
  return out;
}
