#include "crlwe_keyswitch.h"

#include "crlwe_fft_ops.h"
#include "crlwe_shape.h"
#include "poly_ops.h"
#include "pow2_arith.h"

#include <cassert>

CRLWECiphertext crlwe_scheme_switch(const CRLWECiphertext& in,
                                    const CRLEV& rlk, CRLWEContext& ctx)
{
  CRLWECiphertext out;
  crlwe_scheme_switch_to(out, in, rlk, ctx);
  return out;
}

void crlwe_scheme_switch_to(CRLWECiphertext& out, const CRLWECiphertext& in,
                            const CRLEV& rlk, CRLWEContext& ctx)
{
  assert(in.a.size() == ctx.N && in.b.size() == ctx.N);
  crlwe_ensure_shape(out, ctx.N);
  crlwe_zero_inplace(out);

  crlwe_poly_mul_crlev_addto(out, in.a, rlk, ctx);
  for (std::size_t i = 0; i < ctx.N; ++i)
    out.a[i] = pow2::add64(out.a[i], in.b[i], ctx.logq);
}

CRGSW crlwe_scheme_switch(const CRLEV& in, const CRLEV& rlk, CRLWEContext& ctx)
{
  CRGSW out;
  crlwe_scheme_switch_to(out, in, rlk, ctx);
  return out;
}

void crlwe_scheme_switch_to(CRGSW& out, const CRLEV& in, const CRLEV& rlk,
                            CRLWEContext& ctx)
{
  out.L = in.L;
  out.logB = in.logB;
  crlev_ensure_shape(out.a, ctx.N, in.L, in.logB);
  out.b = in;
  crlev_drop_fft_cache(out.a);
  for (uint64_t i = 0; i < in.L; ++i)
    crlwe_scheme_switch_to(out.a.samples[i], in.samples[i], rlk, ctx);
  crgsw_precompute_fft(out, ctx);
  if (crlwe_drop_scheme_switch_coeffs_enabled()) crgsw_drop_coefficients(out);
}

CRLWECiphertext crlwe_keyswitch(const CRLWECiphertext& in, const CRLEV& ksk,
                                CRLWEContext& ctx)
{
  CRLWECiphertext out;
  crlwe_keyswitch_to(out, in, ksk, ctx);
  return out;
}

void crlwe_keyswitch_to(CRLWECiphertext& out, const CRLWECiphertext& in,
                        const CRLEV& ksk, CRLWEContext& ctx)
{
  CRLWECiphertext ks = crlwe_poly_mul_crlev(in.a, ksk, ctx);
  crlwe_ensure_shape(out, ctx.N);
  for (std::size_t i = 0; i < ctx.N; ++i)
  {
    out.a[i] = pow2::neg64(ks.a[i], ctx.logq);
    out.b[i] = pow2::sub64(in.b[i], ks.b[i], ctx.logq);
  }
}

CRLEV crlev_keyswitch(const CRLEV& in, const CRLEV& ksk, CRLWEContext& ctx)
{
  CRLEV out;
  crlev_keyswitch_to(out, in, ksk, ctx);
  return out;
}

void crlev_keyswitch_to(CRLEV& out, const CRLEV& in, const CRLEV& ksk,
                        CRLWEContext& ctx)
{
  crlev_ensure_shape(out, ctx.N, in.L, in.logB);
  crlev_drop_fft_cache(out);
  for (uint64_t i = 0; i < in.L; ++i)
    crlwe_keyswitch_to(out.samples[i], in.samples[i], ksk, ctx);
  crlev_precompute_fft(out, ctx);
}

CRLWECiphertext crlwe_homauto(const CRLWECiphertext& in, uint64_t t,
                              const CRLEV& atk, CRLWEContext& ctx)
{
  CRLWECiphertext out;
  crlwe_homauto_to(out, in, t, atk, ctx);
  return out;
}

void crlwe_homauto_to(CRLWECiphertext& out, const CRLWECiphertext& in,
                      uint64_t t, const CRLEV& atk, CRLWEContext& ctx)
{
  t %= ctx.N;
  assert(t != 0);
  if (t == 1)
  {
    out = in;
    return;
  }
  CRLWECiphertext perm;
  poly_automorphism_cyclic_to(perm.a, in.a, t);
  poly_automorphism_cyclic_to(perm.b, in.b, t);
  crlwe_keyswitch_to(out, perm, atk, ctx);
}

CRLEV crlev_homauto(const CRLEV& in, uint64_t t, const CRLEV& atk,
                    CRLWEContext& ctx)
{
  CRLEV out;
  crlev_homauto_to(out, in, t, atk, ctx);
  return out;
}

void crlev_homauto_to(CRLEV& out, const CRLEV& in, uint64_t t,
                      const CRLEV& atk, CRLWEContext& ctx)
{
  t %= ctx.N;
  assert(t != 0);
  if (t == 1)
  {
    out = in;
    return;
  }
  crlev_ensure_shape(out, ctx.N, in.L, in.logB);
  crlev_drop_fft_cache(out);
  for (uint64_t i = 0; i < in.L; ++i)
    crlwe_homauto_to(out.samples[i], in.samples[i], t, atk, ctx);
  crlev_precompute_fft(out, ctx);
}
