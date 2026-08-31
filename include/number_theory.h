#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nt
{

uint64_t add_mod(uint64_t a, uint64_t b, uint64_t mod);
uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t mod);
uint64_t neg_mod(uint64_t a, uint64_t mod);
uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t mod);
uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod);
uint64_t inv_mod(uint64_t a, uint64_t mod);

bool is_power_of_two(uint64_t x);
uint64_t log2_power_of_two(uint64_t x);
uint64_t bit_reverse(uint64_t x, uint64_t bits);

std::vector<uint64_t> factor_distinct(uint64_t n);
uint64_t minimal_primitive_root(uint64_t order, uint64_t prime_mod);

}  // namespace nt
