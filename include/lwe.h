#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

struct LWEKey
{
  std::size_t n = 0;
  uint64_t logq = 64;
  double sigma = 0.0;
  std::vector<uint64_t> s;
};

struct LWECiphertext
{
  std::vector<uint64_t> a;
  uint64_t b = 0;
  uint64_t logq = 64;
};

using LWE_Key = LWEKey;
using LWE = LWECiphertext;

LWEKey lwe_keygen_binary(std::size_t n, uint64_t logq, double sigma);
LWEKey lwe_keygen_sparse_ternary(std::size_t n, std::size_t h, uint64_t logq,
                                 double sigma);
LWECiphertext lwe_encrypt(uint64_t message, const LWEKey& key);
uint64_t lwe_phase(const LWECiphertext& ct, const LWEKey& key);
uint64_t lwe_decrypt_raw(const LWECiphertext& ct, const LWEKey& key);
