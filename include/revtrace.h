#pragma once

#include "lwe.h"
#include "rlwe.h"

#include <cstdint>
#include <vector>

struct RevTraceKeyset
{
  std::size_t N = 0;
  uint64_t logq = 64;
  uint64_t logN = 0;
  uint64_t ks_t = 0;
  uint64_t ks_base_bit = 0;
  RLWEKey out_key;
  std::vector<std::vector<RLWECiphertext>> atk;  // [ell][digit], ell=1..logN
};

RevTraceKeyset revtrace_keygen(const RLWEKey& key, uint64_t ks_t,
                               uint64_t ks_base_bit);
RLWECiphertext revtrace_pack(const std::vector<LWECiphertext>& in,
                             const RevTraceKeyset& kset,
                             bool exact_gadget);
