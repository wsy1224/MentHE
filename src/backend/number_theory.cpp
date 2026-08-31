#include "number_theory.h"

#include <cassert>
#include <cstdlib>

namespace nt
{

uint64_t add_mod(uint64_t a, uint64_t b, uint64_t mod)
{
  assert(mod > 0);
  return static_cast<uint64_t>((static_cast<__uint128_t>(a % mod) + (b % mod)) % mod);
}

uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t mod)
{
  assert(mod > 0);
  a %= mod;
  b %= mod;
  return a >= b ? a - b : static_cast<uint64_t>(static_cast<__uint128_t>(a) + mod - b);
}

uint64_t neg_mod(uint64_t a, uint64_t mod)
{
  assert(mod > 0);
  a %= mod;
  return a == 0 ? 0 : mod - a;
}

uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t mod)
{
  assert(mod > 0);
  return static_cast<uint64_t>((static_cast<__uint128_t>(a % mod) * (b % mod)) % mod);
}

uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod)
{
  assert(mod > 0);
  uint64_t acc = 1 % mod;
  uint64_t x = base % mod;
  while (exp != 0)
  {
    if (exp & 1ULL) acc = mul_mod(acc, x, mod);
    exp >>= 1;
    if (exp != 0) x = mul_mod(x, x, mod);
  }
  return acc;
}

uint64_t inv_mod(uint64_t a, uint64_t mod)
{
  assert(mod > 1);
  a %= mod;
  assert(a != 0);
  __int128 t = 0;
  __int128 new_t = 1;
  __int128 r = mod;
  __int128 new_r = a;
  while (new_r != 0)
  {
    const __int128 q = r / new_r;
    const __int128 next_t = t - q * new_t;
    t = new_t;
    new_t = next_t;
    const __int128 next_r = r - q * new_r;
    r = new_r;
    new_r = next_r;
  }
  assert(r == 1);
  if (t < 0) t += mod;
  return static_cast<uint64_t>(t);
}

bool is_power_of_two(uint64_t x)
{
  return x != 0 && ((x & (x - 1)) == 0);
}

uint64_t log2_power_of_two(uint64_t x)
{
  assert(is_power_of_two(x));
  return static_cast<uint64_t>(__builtin_ctzll(x));
}

uint64_t bit_reverse(uint64_t x, uint64_t bits)
{
  uint64_t out = 0;
  for (uint64_t i = 0; i < bits; ++i)
  {
    out = (out << 1) | (x & 1ULL);
    x >>= 1;
  }
  return out;
}

std::vector<uint64_t> factor_distinct(uint64_t n)
{
  std::vector<uint64_t> factors;
  for (uint64_t p = 2; p * p <= n; ++p)
  {
    if (n % p != 0) continue;
    factors.push_back(p);
    while (n % p == 0) n /= p;
  }
  if (n > 1) factors.push_back(n);
  return factors;
}

uint64_t minimal_primitive_root(uint64_t order, uint64_t prime_mod)
{
  assert(order > 0);
  assert(prime_mod > 2);
  assert((prime_mod - 1) % order == 0);
  const std::vector<uint64_t> factors = factor_distinct(order);
  for (uint64_t g = 2; g < prime_mod; ++g)
  {
    const uint64_t root = pow_mod(g, (prime_mod - 1) / order, prime_mod);
    if (root == 0 || root == 1) continue;
    if (pow_mod(root, order, prime_mod) != 1) continue;
    bool primitive = true;
    for (uint64_t p : factors)
    {
      if (pow_mod(root, order / p, prime_mod) == 1)
      {
        primitive = false;
        break;
      }
    }
    if (primitive) return root;
  }
  assert(false && "no primitive root found");
  return 0;
}

}  // namespace nt
