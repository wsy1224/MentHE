#include "crlwe_keygen.h"

#include "crlwe_fft_ops.h"
#include "poly_ops.h"

#include <cassert>

namespace
{

void finalize_fft_key(CRLEV& key_sample, CRLWEContext& ctx)
{
  crlev_precompute_fft(key_sample, ctx);
  crlev_drop_coefficients(key_sample);
}

}  // namespace

CRLEV crlwe_make_rlk(CRLWEKey& key, uint64_t L, uint64_t logB)
{
  assert(key.ctx != nullptr);
  CRLWEContext& ctx = *key.ctx;
  std::vector<uint64_t> z2 =
      poly_mul_ring(key.z, key.z, ctx.poly, RingType::Cyclic);
  CRLEV out = crlev_encrypt_poly(z2, L, logB, key);
  finalize_fft_key(out, ctx);
  return out;
}

CRLEV crlwe_make_atk(CRLWEKey& key, uint64_t t, uint64_t L, uint64_t logB)
{
  assert(key.ctx != nullptr);
  CRLWEContext& ctx = *key.ctx;
  t %= ctx.N;
  assert(t != 0);
  std::vector<uint64_t> zt = poly_automorphism_cyclic(key.z, t);
  CRLEV out = crlev_encrypt_poly(zt, L, logB, key);
  finalize_fft_key(out, ctx);
  return out;
}

CRATK cr_atk_keygen(CRLWEKey& key, uint64_t L, uint64_t logB)
{
  assert(key.ctx != nullptr);
  CRATK out;
  out.N = key.ctx->N;
  const uint64_t count = out.N > 2 ? out.N - 2 : 0;
  out.t.reserve(count);
  out.keys.reserve(count);
  out.table.reserve(count);
  for (uint64_t t = 2; t < out.N; ++t)
  {
    out.table.emplace(t, out.keys.size());
    out.t.push_back(t);
    out.keys.push_back(crlwe_make_atk(key, t, L, logB));
  }
  return out;
}

CRATK cr_atk_keygen_list(CRLWEKey& key, const std::vector<uint64_t>& t_list,
                         uint64_t L, uint64_t logB)
{
  assert(key.ctx != nullptr);
  CRATK out;
  out.N = key.ctx->N;
  out.t.reserve(t_list.size());
  out.keys.reserve(t_list.size());
  out.table.reserve(t_list.size());
  for (uint64_t raw_t : t_list)
  {
    const uint64_t t = raw_t % out.N;
    assert(t != 0 && t != 1);
    if (out.table.find(t) != out.table.end()) continue;
    out.table.emplace(t, out.keys.size());
    out.t.push_back(t);
    out.keys.push_back(crlwe_make_atk(key, t, L, logB));
  }
  return out;
}

const CRLEV* cr_atk_lookup(const CRATK& atk, uint64_t t)
{
  if (atk.N == 0) return nullptr;
  t %= atk.N;
  if (t == 1) return nullptr;
  auto it = atk.table.find(t);
  assert(it != atk.table.end());
  return &atk.keys[it->second];
}
