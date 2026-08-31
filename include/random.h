#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rnd
{

void seed(uint64_t seed_value);
uint64_t uniform_u64();
uint64_t uniform_mod_2k(uint64_t logq);
int64_t gaussian_i64(double sigma);

std::vector<uint64_t> uniform_poly(std::size_t n, uint64_t logq);
std::vector<uint64_t> error_poly(std::size_t n, uint64_t logq, double sigma);
std::vector<uint64_t> clwe_uniform_sumzero(std::size_t n, uint64_t logq);
void clwe_error_addto(std::vector<uint64_t>& out, uint64_t logq, double sigma);
std::vector<uint64_t> clwe_error_poly(std::size_t n, uint64_t logq,
                                      double sigma);
std::vector<uint64_t> sparse_ternary(std::size_t n, std::size_t h,
                                     uint64_t logq);
std::vector<uint64_t> binary_secret(std::size_t n);

}  // namespace rnd
