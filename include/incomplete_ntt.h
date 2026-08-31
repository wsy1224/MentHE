#pragma once

#include <cstdint>
#include <vector>

std::vector<uint64_t> nc_ntt_forward_leveled(const std::vector<uint64_t>& in,
                                             uint64_t rou, uint64_t rou_order,
                                             uint64_t mod, uint64_t l2);
std::vector<uint64_t> nc_ntt_inverse_leveled(const std::vector<uint64_t>& in,
                                             uint64_t rou, uint64_t rou_order,
                                             uint64_t mod, uint64_t l2);
std::vector<uint64_t> compute_basemul_twiddles(uint64_t n, uint64_t l2,
                                               uint64_t prime_mod,
                                               uint64_t rou_2g);
