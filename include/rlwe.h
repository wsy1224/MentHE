#pragma once

#include "poly_backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct RLWEContext
{
  std::size_t N = 0;
  uint64_t logq = 64;
  RingType ring = RingType::Negacyclic;
  PolyBackend poly;

  RLWEContext(std::size_t n, uint64_t logq_, RingType ring_);
};

struct RLWEKey
{
  RLWEContext* ctx = nullptr;
  double sigma = 0.0;
  std::vector<uint64_t> s;
  PolyFFT64 s_fft;
};

struct RLWECiphertext
{
  std::vector<uint64_t> a;
  std::vector<uint64_t> b;
};

struct RLWE_FFT
{
  PolyFFT64 a;
  PolyFFT64 b;
  bool wrapped = true;
};

using RLWE_Key = RLWEKey;
using RLWE = RLWECiphertext;

RLWEKey rlwe_keygen_sparse_ternary(RLWEContext& ctx, std::size_t h,
                                   double sigma);
RLWECiphertext rlwe_encrypt_poly(const std::vector<uint64_t>& message,
                                 RLWEKey& key);
RLWECiphertext rlwe_encrypt_zero(RLWEKey& key);
std::vector<uint64_t> rlwe_phase(const RLWECiphertext& ct, RLWEKey& key);
void rlwe_add_inplace(RLWECiphertext& out, const RLWECiphertext& in,
                      uint64_t logq);
void rlwe_sub_inplace(RLWECiphertext& out, const RLWECiphertext& in,
                      uint64_t logq);
