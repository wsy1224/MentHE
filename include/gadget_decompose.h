#pragma once

#include "pow2_arith.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pow2
{

// Centered gadget decomposition modulo 2^64 and 2^128.
// out[j][i] is the j-th signed digit encoded modulo 2^bits.
void decompose_centered_64(uint64_t** out, const uint64_t* in, std::size_t n,
                           uint64_t L, uint64_t logB);
void decompose_centered_64_bits(uint64_t** out, const uint64_t* in,
                                std::size_t n, uint64_t bits, uint64_t L,
                                uint64_t logB);
void decompose_centered_128(U128** out, const U128* in, std::size_t n,
                            uint64_t L, uint64_t logB);
void decompose_centered_128_low64(uint64_t** out, const U128* in,
                                  std::size_t n, uint64_t L,
                                  uint64_t logB);

std::vector<std::vector<uint64_t>> decompose_centered_64(const uint64_t* in,
                                                         std::size_t n,
                                                         uint64_t L,
                                                         uint64_t logB);
std::vector<std::vector<uint64_t>> decompose_centered_64_bits(
    const uint64_t* in, std::size_t n, uint64_t bits, uint64_t L,
    uint64_t logB);

}  // namespace pow2
