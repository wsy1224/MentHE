#include "crlwe_keygen.h"

#include "crlwe_fft_ops.h"
#include "crlwe_frontend.h"
#include "crlwe_shape.h"
#include "pow2_arith.h"

#include <cassert>

CRLEV crlev_encrypt_poly(const std::vector<uint64_t>& message, uint64_t L,
                         uint64_t logB, CRLWEKey& key)
{
  assert(key.ctx != nullptr);
  CRLWEContext& ctx = *key.ctx;
  assert(message.size() == ctx.N);
  assert(L > 0 && logB > 0 && L * logB <= ctx.logq);

  const uint64_t ignore = ctx.logq - L * logB;
  CRLEV lev;
  lev.L = L;
  lev.logB = logB;
  lev.samples.reserve(L);
  for (uint64_t j = 0; j < L; ++j)
  {
    const uint64_t shift = ignore + j * logB;
    std::vector<uint64_t> scaled(ctx.N);
    for (std::size_t i = 0; i < ctx.N; ++i)
      scaled[i] = pow2::shl64(message[i], shift, ctx.logq);
    lev.samples.push_back(crlwe_encrypt_poly(scaled, key));
  }
  return lev;
}

CRLEV crlev_trivial_gadget(CRLWEContext& ctx, uint64_t L, uint64_t logB)
{
  assert(L > 0 && logB > 0 && L * logB <= ctx.logq);
  CRLEV out;
  crlev_ensure_shape(out, ctx.N, L, logB);
  const uint64_t ignore = ctx.logq - L * logB;
  for (uint64_t j = 0; j < L; ++j)
  {
    crlwe_zero_inplace(out.samples[j]);
    out.samples[j].b[0] = pow2::shl64(1, ignore + j * logB, ctx.logq);
  }
  crlev_precompute_fft(out, ctx);
  return out;
}
