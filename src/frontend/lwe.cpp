#include "lwe.h"

#include "pow2_arith.h"
#include "random.h"

#include <cassert>

LWEKey lwe_keygen_binary(std::size_t n, uint64_t logq, double sigma)
{
  LWEKey key;
  key.n = n;
  key.logq = logq;
  key.sigma = sigma;
  key.s = rnd::binary_secret(n);
  return key;
}

LWEKey lwe_keygen_sparse_ternary(std::size_t n, std::size_t h, uint64_t logq,
                                 double sigma)
{
  LWEKey key;
  key.n = n;
  key.logq = logq;
  key.sigma = sigma;
  key.s = rnd::sparse_ternary(n, h, logq);
  return key;
}

LWECiphertext lwe_encrypt(uint64_t message, const LWEKey& key)
{
  LWECiphertext ct;
  ct.logq = key.logq;
  ct.a = rnd::uniform_poly(key.n, key.logq);
  uint64_t acc = message & pow2::mask64(key.logq);
  for (std::size_t i = 0; i < key.n; ++i)
    acc = pow2::add64(acc, pow2::mul64(ct.a[i], key.s[i], key.logq), key.logq);
  acc = pow2::add64(acc, static_cast<uint64_t>(rnd::gaussian_i64(key.sigma)), key.logq);
  ct.b = acc;
  return ct;
}

uint64_t lwe_phase(const LWECiphertext& ct, const LWEKey& key)
{
  assert(ct.a.size() == key.n);
  uint64_t acc = ct.b & pow2::mask64(key.logq);
  for (std::size_t i = 0; i < key.n; ++i)
    acc = pow2::sub64(acc, pow2::mul64(ct.a[i], key.s[i], key.logq), key.logq);
  return acc;
}

uint64_t lwe_decrypt_raw(const LWECiphertext& ct, const LWEKey& key)
{
  return lwe_phase(ct, key);
}
