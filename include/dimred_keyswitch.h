#pragma once

#include "lwe.h"
#include "rlwe.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

struct RLWEGLevFFTCache
{
  std::size_t N = 0;
  std::size_t fft_size = 0;
  std::size_t freq_size = 0;
  uint64_t L = 0;
  uint64_t base_bit = 0;
  uint64_t limb_bits = 32;
  uint64_t limb_count = 2;
  uint64_t split_count = 2;
  uint64_t output_shift = 0;
  bool single_limb = false;
  bool approximate = false;
  std::vector<double> spectra;  // sample, component(a/b), limb, freq, real/imag
};

struct RLWEGLev
{
  uint64_t L = 0;
  uint64_t base_bit = 0;
  std::vector<RLWECiphertext> samples;
  mutable std::shared_ptr<RLWEGLevFFTCache> fft_cache;
};

struct LWEBlockKeySwitchKey
{
  uint64_t logq = 64;
  uint64_t L = 0;
  uint64_t base_bit = 0;
  std::size_t input_n = 0;
  std::size_t block_n = 0;
  std::size_t block_count = 0;
  LWEKey out_key;
  std::shared_ptr<RLWEContext> rlwe_ctx;
  RLWEKey rlwe_key;
  std::vector<RLWEGLev> blocks;
};

LWEBlockKeySwitchKey lwe_block_keyswitch_keygen(
    const std::vector<uint64_t>& input_secret, const LWEKey& out_key,
    uint64_t L, uint64_t base_bit);
LWECiphertext lwe_block_keyswitch(const LWECiphertext& in,
                                  const LWEBlockKeySwitchKey& ksk,
                                  bool exact_gadget);
