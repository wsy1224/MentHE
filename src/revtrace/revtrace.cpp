#include "revtrace.h"

#include "number_theory.h"
#include "poly_ops.h"
#include "pow2_arith.h"

#include <cassert>

namespace
{

RLWECiphertext rlwe_zero(std::size_t n)
{
  RLWECiphertext ct;
  ct.a.assign(n, 0);
  ct.b.assign(n, 0);
  return ct;
}

void rlwe_add_inplace_local(RLWECiphertext& out, const RLWECiphertext& in,
                            uint64_t logq)
{
  assert(out.a.size() == in.a.size());
  for (std::size_t i = 0; i < out.a.size(); ++i)
  {
    out.a[i] = pow2::add64(out.a[i], in.a[i], logq);
    out.b[i] = pow2::add64(out.b[i], in.b[i], logq);
  }
}

void rlwe_sub_inplace_local(RLWECiphertext& out, const RLWECiphertext& in,
                            uint64_t logq)
{
  assert(out.a.size() == in.a.size());
  for (std::size_t i = 0; i < out.a.size(); ++i)
  {
    out.a[i] = pow2::sub64(out.a[i], in.a[i], logq);
    out.b[i] = pow2::sub64(out.b[i], in.b[i], logq);
  }
}

uint64_t digit_pow2(uint64_t x, uint64_t logq, uint64_t L, uint64_t base_bit,
                    uint64_t digit_i, bool exact)
{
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

std::vector<uint64_t> digit_poly(const std::vector<uint64_t>& in, uint64_t logq,
                                 uint64_t L, uint64_t base_bit,
                                 uint64_t digit_i, bool exact)
{
  std::vector<uint64_t> out(in.size());
  for (std::size_t i = 0; i < in.size(); ++i)
    out[i] = digit_pow2(in[i], logq, L, base_bit, digit_i, exact);
  return out;
}

void rlwe_submul_poly_inplace(RLWECiphertext& out, const std::vector<uint64_t>& poly,
                              const RLWECiphertext& enc, RLWEContext& ctx)
{
  std::vector<uint64_t> tmp(ctx.N);
  poly_mul_ring_to(tmp, poly, enc.a, ctx.poly, ctx.ring);
  for (std::size_t i = 0; i < ctx.N; ++i)
    out.a[i] = pow2::sub64(out.a[i], tmp[i], ctx.logq);
  poly_mul_ring_to(tmp, poly, enc.b, ctx.poly, ctx.ring);
  for (std::size_t i = 0; i < ctx.N; ++i)
    out.b[i] = pow2::sub64(out.b[i], tmp[i], ctx.logq);
}

RLWECiphertext rlwe_keyswitch_auto(const RLWECiphertext& in,
                                   const std::vector<RLWECiphertext>& ksk,
                                   const RevTraceKeyset& kset,
                                   bool exact_gadget)
{
  RLWEContext& ctx = *kset.out_key.ctx;
  RLWECiphertext out = rlwe_zero(ctx.N);
  out.b = in.b;
  for (uint64_t j = 0; j < kset.ks_t; ++j)
  {
    std::vector<uint64_t> d = digit_poly(in.a, ctx.logq, kset.ks_t,
                                         kset.ks_base_bit, j, exact_gadget);
    rlwe_submul_poly_inplace(out, d, ksk[j], ctx);
  }
  return out;
}

RLWECiphertext rlwe_homauto(const RLWECiphertext& in, uint64_t t,
                            const std::vector<RLWECiphertext>& ksk,
                            const RevTraceKeyset& kset,
                            bool exact_gadget)
{
  RLWECiphertext perm;
  perm.a = poly_automorphism_negacyclic(in.a, t, kset.logq);
  perm.b = poly_automorphism_negacyclic(in.b, t, kset.logq);
  return rlwe_keyswitch_auto(perm, ksk, kset, exact_gadget);
}

RLWECiphertext rlwe_from_lwe_embed(const LWECiphertext& in, std::size_t n,
                                   uint64_t logq)
{
  assert(in.a.size() == n);
  RLWECiphertext out = rlwe_zero(n);
  out.a[0] = in.a[0] & pow2::mask64(logq);
  for (std::size_t i = 1; i < n; ++i) out.a[i] = pow2::neg64(in.a[n - i], logq);
  out.b[0] = in.b & pow2::mask64(logq);
  return out;
}

RLWECiphertext pack_rec(const std::vector<LWECiphertext>& in, std::size_t base,
                        std::size_t stride, uint64_t ell,
                        const RevTraceKeyset& kset, bool exact_gadget)
{
  if (ell == 0) return rlwe_from_lwe_embed(in[base], kset.N, kset.logq);

  RLWECiphertext odd = pack_rec(in, base + stride, stride * 2, ell - 1, kset,
                                exact_gadget);
  RLWECiphertext even = pack_rec(in, base, stride * 2, ell - 1, kset,
                                 exact_gadget);

  const uint64_t x_shift = kset.N >> ell;
  const uint64_t auto_t = (1ULL << ell) + 1ULL;
  rlwe_mul_monomial_negacyclic_inplace(odd, x_shift, kset.logq);

  RLWECiphertext tilde = even;
  rlwe_sub_inplace_local(tilde, odd, kset.logq);
  rlwe_mod_down_div2_inplace(tilde);

  RLWECiphertext ha = rlwe_homauto(tilde, auto_t, kset.atk[ell], kset,
                                   exact_gadget);
  RLWECiphertext out = tilde;
  rlwe_add_inplace_local(out, ha, kset.logq);
  rlwe_add_inplace_local(out, odd, kset.logq);
  return out;
}

}  // namespace

RevTraceKeyset revtrace_keygen(const RLWEKey& key, uint64_t ks_t,
                               uint64_t ks_base_bit)
{
  assert(key.ctx != nullptr);
  RLWEContext& ctx = *key.ctx;
  assert(ctx.ring == RingType::Negacyclic);
  assert(nt::is_power_of_two(ctx.N));
  assert(ks_t > 0 && ks_base_bit > 0 && ks_t * ks_base_bit <= ctx.logq);

  RevTraceKeyset kset;
  kset.N = ctx.N;
  kset.logq = ctx.logq;
  kset.logN = nt::log2_power_of_two(ctx.N);
  kset.ks_t = ks_t;
  kset.ks_base_bit = ks_base_bit;
  kset.out_key = key;
  kset.atk.resize(kset.logN + 1);

  for (uint64_t ell = 1; ell <= kset.logN; ++ell)
  {
    const uint64_t t = (1ULL << ell) + 1ULL;
    const std::vector<uint64_t> s_perm =
        poly_automorphism_negacyclic(key.s, t, ctx.logq);
    kset.atk[ell].reserve(ks_t);
    for (uint64_t j = 0; j < ks_t; ++j)
    {
      const uint64_t shift = ctx.logq - (j + 1) * ks_base_bit;
      std::vector<uint64_t> msg(ctx.N);
      for (std::size_t i = 0; i < ctx.N; ++i)
        msg[i] = pow2::shl64(s_perm[i], shift, ctx.logq);
      kset.atk[ell].push_back(rlwe_encrypt_poly(msg, kset.out_key));
    }
  }
  return kset;
}

RLWECiphertext revtrace_pack(const std::vector<LWECiphertext>& in,
                             const RevTraceKeyset& kset,
                             bool exact_gadget)
{
  assert(in.size() == kset.N);
  for (const LWECiphertext& ct : in)
  {
    assert(ct.a.size() == kset.N);
    assert(ct.logq == kset.logq);
  }
  return pack_rec(in, 0, 1, kset.logN, kset, exact_gadget);
}
