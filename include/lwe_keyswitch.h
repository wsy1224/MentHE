#pragma once

#include "lwe.h"

#include <cstddef>
#include <cstdint>
#include <vector>

struct LWEKeySwitchKey
{
  uint64_t logq = 64;
  uint64_t L = 0;
  uint64_t base_bit = 0;
  std::size_t input_n = 0;
  LWEKey out_key;
  std::vector<LWECiphertext> samples;  // input_n * L
};

LWEKeySwitchKey lwe_keyswitch_keygen(const std::vector<uint64_t>& input_secret,
                                     const LWEKey& out_key, uint64_t L,
                                     uint64_t base_bit);
LWECiphertext lwe_keyswitch(const LWECiphertext& in, const LWEKeySwitchKey& ksk,
                            bool exact_gadget);

LWEKey lwe_key_from_secret(std::vector<uint64_t> secret, uint64_t logq,
                           double sigma);
