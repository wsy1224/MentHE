#include "poly_ops.h"

#include "pow2_arith.h"

#include <algorithm>
#include <cassert>

std::vector<uint64_t> poly_mul_monomial_cyclic(const std::vector<uint64_t>& in,
                                               uint64_t k, uint64_t logq)
{
  const std::size_t n = in.size();
  assert(n > 0);
  std::vector<uint64_t> out;
  poly_mul_monomial_cyclic_to(out, in, k, logq);
  return out;
}

void poly_mul_monomial_cyclic_to(std::vector<uint64_t>& out,
                                 const std::vector<uint64_t>& in, uint64_t k,
                                 uint64_t logq)
{
  const std::size_t n = in.size();
  assert(n > 0);
  if (out.size() != n) out.resize(n);
  const uint64_t mask = pow2::mask64(logq);
  k %= n;
  for (std::size_t i = 0; i < n; ++i) out[(i + k) % n] = in[i] & mask;
}

std::vector<uint64_t> poly_mul_monomial_negacyclic(const std::vector<uint64_t>& in,
                                                   uint64_t k, uint64_t logq)
{
  const std::size_t n = in.size();
  assert(n > 0);
  std::vector<uint64_t> out(n, 0);
  const uint64_t mask = pow2::mask64(logq);
  k %= 2 * n;
  for (std::size_t i = 0; i < n; ++i)
  {
    const std::size_t e = i + k;
    if (e < n)
      out[e] = in[i] & mask;
    else if (e < 2 * n)
      out[e - n] = pow2::neg64(in[i], logq);
    else
      out[e - 2 * n] = in[i] & mask;
  }
  return out;
}

std::vector<uint64_t> poly_automorphism_cyclic(const std::vector<uint64_t>& in,
                                               uint64_t t)
{
  const std::size_t n = in.size();
  assert(n > 0);
  std::vector<uint64_t> out;
  poly_automorphism_cyclic_to(out, in, t);
  return out;
}

void poly_automorphism_cyclic_to(std::vector<uint64_t>& out,
                                 const std::vector<uint64_t>& in, uint64_t t)
{
  const std::size_t n = in.size();
  assert(n > 0);
  if (out.size() != n) out.resize(n);
  std::fill(out.begin(), out.end(), 0);
  t %= n;
  assert(t != 0);
  for (std::size_t i = 0; i < n; ++i) out[(i * t) % n] = in[i];
}

std::vector<uint64_t> poly_automorphism_negacyclic(const std::vector<uint64_t>& in,
                                                   uint64_t t, uint64_t logq)
{
  const std::size_t n = in.size();
  assert(n > 0);
  assert((t & 1ULL) == 1);
  std::vector<uint64_t> out(n, 0);
  const uint64_t mod_2n = static_cast<uint64_t>(2 * n);
  for (std::size_t i = 0; i < n; ++i)
  {
    const uint64_t e = (static_cast<uint64_t>(i) * t) % mod_2n;
    if (e < n)
      out[e] = in[i] & pow2::mask64(logq);
    else
      out[e - n] = pow2::neg64(in[i], logq);
  }
  return out;
}

void crlwe_mul_monomial_inplace(CRLWECiphertext& ct, uint64_t k, uint64_t logq)
{
  std::vector<uint64_t> tmp;
  poly_mul_monomial_cyclic_to(tmp, ct.a, k, logq);
  ct.a.swap(tmp);
  poly_mul_monomial_cyclic_to(tmp, ct.b, k, logq);
  ct.b.swap(tmp);
}

LWECiphertext crlwe_extract_const_lwe(const CRLWECiphertext& ct, uint64_t logq)
{
  assert(ct.a.size() == ct.b.size());
  const std::size_t n = ct.a.size();
  LWECiphertext out;
  out.logq = logq;
  out.a.assign(n, 0);
  out.b = ct.b[0] & pow2::mask64(logq);
  out.a[0] = ct.a[0] & pow2::mask64(logq);
  for (std::size_t i = 1; i < n; ++i) out.a[i] = ct.a[n - i] & pow2::mask64(logq);
  return out;
}

void rlwe_mul_monomial_negacyclic_inplace(RLWECiphertext& ct, uint64_t k,
                                          uint64_t logq)
{
  ct.a = poly_mul_monomial_negacyclic(ct.a, k, logq);
  ct.b = poly_mul_monomial_negacyclic(ct.b, k, logq);
}

void rlwe_mod_down_div2_inplace(RLWECiphertext& ct)
{
  for (uint64_t& x : ct.a) x >>= 1;
  for (uint64_t& x : ct.b) x >>= 1;
}
