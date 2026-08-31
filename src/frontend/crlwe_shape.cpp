#include "crlwe_shape.h"

#include <algorithm>

CRLWECiphertext crlwe_zero(std::size_t n)
{
  CRLWECiphertext out;
  out.a.assign(n, 0);
  out.b.assign(n, 0);
  return out;
}

void crlwe_ensure_shape(CRLWECiphertext& ct, std::size_t n)
{
  if (ct.a.size() != n) ct.a.resize(n);
  if (ct.b.size() != n) ct.b.resize(n);
}

void crlwe_zero_inplace(CRLWECiphertext& ct)
{
  std::fill(ct.a.begin(), ct.a.end(), 0);
  std::fill(ct.b.begin(), ct.b.end(), 0);
}

void crlev_ensure_shape(CRLEV& lev, std::size_t n, uint64_t L, uint64_t logB)
{
  lev.L = L;
  lev.logB = logB;
  lev.samples.resize(L);
  for (CRLWECiphertext& sample : lev.samples) crlwe_ensure_shape(sample, n);
}
