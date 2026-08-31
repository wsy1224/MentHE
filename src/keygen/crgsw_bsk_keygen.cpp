#include "crlwe_keygen.h"

#include "crlwe_fft_ops.h"
#include "crlwe_frontend.h"
#include "pow2_arith.h"

#include <cassert>

namespace
{

std::vector<uint64_t> kdm_plain_for_monomial(CRLWEKey& key, uint64_t u,
                                             uint64_t power)
{
  CRLWEContext& ctx = *key.ctx;
  std::vector<uint64_t> out(ctx.N, 0);
  const uint64_t scalar = u & pow2::mask64(ctx.logq);
  for (std::size_t i = 0; i < ctx.N; ++i)
  {
    const std::size_t dst = (i + power) % ctx.N;
    const uint64_t term = pow2::mul64(key.z[i], scalar, ctx.logq);
    out[dst] = pow2::sub64(out[dst], term, ctx.logq);
  }
  return out;
}

}  // namespace

CRGSW crgsw_encrypt_monomial(uint64_t power, uint64_t L, uint64_t logB,
                             CRLWEKey& key)
{
  assert(key.ctx != nullptr);
  CRLWEContext& ctx = *key.ctx;
  const uint64_t ignore = ctx.logq - L * logB;

  CRGSW gsw;
  gsw.L = L;
  gsw.logB = logB;
  gsw.a.L = gsw.b.L = L;
  gsw.a.logB = gsw.b.logB = logB;
  gsw.a.samples.reserve(L);
  gsw.b.samples.reserve(L);

  for (uint64_t j = 0; j < L; ++j)
  {
    const uint64_t u = pow2::shl64(1, ignore + j * logB, ctx.logq);
    gsw.a.samples.push_back(
        crlwe_encrypt_poly(kdm_plain_for_monomial(key, u, power), key));
    gsw.b.samples.push_back(crlwe_encrypt_monomial(u, power, key));
  }
  return gsw;
}

CRBSK cr_bsk_keygen(const std::vector<uint64_t>& s, uint64_t L, uint64_t logB,
                    CRLWEKey& key)
{
  assert(key.ctx != nullptr);
  CRBSK out;
  out.samples.reserve(s.size());
  for (uint64_t si : s)
  {
    out.samples.push_back(crgsw_encrypt_monomial(si % key.ctx->N, L, logB, key));
    crgsw_precompute_fft(out.samples.back(), *key.ctx);
    crgsw_drop_coefficients(out.samples.back());
  }
  return out;
}
