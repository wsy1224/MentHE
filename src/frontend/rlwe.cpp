#include "rlwe.h"

#include "poly_ops.h"
#include "pow2_arith.h"
#include "random.h"

#include <cassert>
#include <cstring>

namespace
{

std::vector<uint64_t> zero_poly(std::size_t n)
{
  return std::vector<uint64_t>(n, 0);
}

void poly_add_inplace(std::vector<uint64_t>& out, const std::vector<uint64_t>& in,
                      uint64_t logq)
{
  assert(out.size() == in.size());
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = pow2::add64(out[i], in[i], logq);
}

void poly_sub_inplace(std::vector<uint64_t>& out, const std::vector<uint64_t>& in,
                      uint64_t logq)
{
  assert(out.size() == in.size());
  for (std::size_t i = 0; i < out.size(); ++i)
    out[i] = pow2::sub64(out[i], in[i], logq);
}

}  // namespace

RLWEContext::RLWEContext(std::size_t n, uint64_t logq_, RingType ring_)
    : N(n), logq(logq_), ring(ring_), poly(n)
{
}

RLWEKey rlwe_keygen_sparse_ternary(RLWEContext& ctx, std::size_t h,
                                   double sigma)
{
  RLWEKey key;
  key.ctx = &ctx;
  key.sigma = sigma;
  key.s = rnd::sparse_ternary(ctx.N, h, ctx.logq);
  key.s_fft = poly_to_fft(make_poly64(key.s, ctx.logq), ctx.poly);
  return key;
}

RLWECiphertext rlwe_encrypt_poly(const std::vector<uint64_t>& message,
                                 RLWEKey& key)
{
  assert(key.ctx != nullptr);
  RLWEContext& ctx = *key.ctx;
  assert(message.size() == ctx.N);

  RLWECiphertext ct;
  ct.a = rnd::uniform_poly(ctx.N, ctx.logq);
  ct.b.assign(ctx.N, 0);
  poly_mul_ring_to(ct.b, ct.a, key.s, ctx.poly, ctx.ring);

  std::vector<uint64_t> e = rnd::error_poly(ctx.N, ctx.logq, key.sigma);
  poly_add_inplace(ct.b, message, ctx.logq);
  poly_add_inplace(ct.b, e, ctx.logq);
  return ct;
}

RLWECiphertext rlwe_encrypt_zero(RLWEKey& key)
{
  return rlwe_encrypt_poly(zero_poly(key.ctx->N), key);
}

std::vector<uint64_t> rlwe_phase(const RLWECiphertext& ct, RLWEKey& key)
{
  assert(key.ctx != nullptr);
  RLWEContext& ctx = *key.ctx;
  assert(ct.a.size() == ctx.N && ct.b.size() == ctx.N);

  std::vector<uint64_t> az = poly_mul_ring(ct.a, key.s, ctx.poly, ctx.ring);
  std::vector<uint64_t> phase = ct.b;
  poly_sub_inplace(phase, az, ctx.logq);
  return phase;
}

void rlwe_add_inplace(RLWECiphertext& out, const RLWECiphertext& in,
                      uint64_t logq)
{
  poly_add_inplace(out.a, in.a, logq);
  poly_add_inplace(out.b, in.b, logq);
}

void rlwe_sub_inplace(RLWECiphertext& out, const RLWECiphertext& in,
                      uint64_t logq)
{
  poly_sub_inplace(out.a, in.a, logq);
  poly_sub_inplace(out.b, in.b, logq);
}
