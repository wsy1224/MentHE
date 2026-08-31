#include "crlwe_frontend.h"

#include "poly_ops.h"
#include "pow2_arith.h"
#include "random.h"

#include <algorithm>
#include <cassert>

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

std::vector<uint64_t> clwe_uniform_sumzero_embedded(CRLWEContext& ctx)
{
  return rnd::clwe_uniform_sumzero(ctx.N, ctx.logq);
}

std::vector<uint64_t> monomial_plain(std::size_t n, uint64_t logq, uint64_t u,
                                     uint64_t power)
{
  std::vector<uint64_t> out(n, 0);
  out[power % n] = u & pow2::mask64(logq);
  return out;
}

}  // namespace

CRLWEContext::CRLWEContext(std::size_t n, uint64_t logq_) : N(n), logq(logq_), poly(n)
{
}

CRLWEKey crlwe_keygen_sparse_ternary(CRLWEContext& ctx, std::size_t h,
                                     double sigma)
{
  CRLWEKey key;
  key.ctx = &ctx;
  key.sigma = sigma;
  key.z = rnd::sparse_ternary(ctx.N, h, ctx.logq);
  key.z_fft = poly_to_fft(make_poly64(key.z, ctx.logq), ctx.poly);
  return key;
}

CRLWECiphertext crlwe_encrypt_poly(const std::vector<uint64_t>& message,
                                   CRLWEKey& key)
{
  assert(key.ctx != nullptr);
  CRLWEContext& ctx = *key.ctx;
  assert(message.size() == ctx.N);

  CRLWECiphertext ct;
  ct.a = clwe_uniform_sumzero_embedded(ctx);
  ct.b.assign(ctx.N, 0);
  poly_mul_ring_to(ct.b, ct.a, key.z, ctx.poly, RingType::Cyclic);
  std::vector<uint64_t> e = rnd::clwe_error_poly(ctx.N, ctx.logq, key.sigma);
  poly_add_inplace(ct.b, message, ctx.logq);
  poly_add_inplace(ct.b, e, ctx.logq);
  return ct;
}

CRLWECiphertext crlwe_encrypt_zero(CRLWEKey& key)
{
  return crlwe_encrypt_poly(zero_poly(key.ctx->N), key);
}

CRLWECiphertext crlwe_encrypt_monomial(uint64_t u, uint64_t power,
                                       CRLWEKey& key)
{
  return crlwe_encrypt_poly(monomial_plain(key.ctx->N, key.ctx->logq, u, power), key);
}

std::vector<uint64_t> crlwe_phase(const CRLWECiphertext& ct, CRLWEKey& key)
{
  assert(key.ctx != nullptr);
  CRLWEContext& ctx = *key.ctx;
  assert(ct.a.size() == ctx.N && ct.b.size() == ctx.N);

  std::vector<uint64_t> az = poly_mul_ring(ct.a, key.z, ctx.poly, RingType::Cyclic);
  std::vector<uint64_t> phase = ct.b;
  poly_sub_inplace(phase, az, ctx.logq);
  return phase;
}

void crlwe_add_inplace(CRLWECiphertext& out, const CRLWECiphertext& in,
                       uint64_t logq)
{
  poly_add_inplace(out.a, in.a, logq);
  poly_add_inplace(out.b, in.b, logq);
}

void crlwe_sub_inplace(CRLWECiphertext& out, const CRLWECiphertext& in,
                       uint64_t logq)
{
  poly_sub_inplace(out.a, in.a, logq);
  poly_sub_inplace(out.b, in.b, logq);
}
