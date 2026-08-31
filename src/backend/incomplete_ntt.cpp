#include "incomplete_ntt.h"

#include "number_theory.h"

#include <cassert>

namespace
{

std::vector<uint64_t> roots(uint64_t root, uint64_t mod, uint64_t n)
{
  std::vector<uint64_t> out(n);
  uint64_t r = 1 % mod;
  for (uint64_t i = 0; i < n; ++i)
  {
    out[i] = r;
    r = nt::mul_mod(r, root, mod);
  }
  return out;
}

}  // namespace

std::vector<uint64_t> nc_ntt_forward_leveled(const std::vector<uint64_t>& in,
                                             uint64_t rou, uint64_t rou_order,
                                             uint64_t mod, uint64_t l2)
{
  assert(nt::is_power_of_two(in.size()));
  const uint64_t n = static_cast<uint64_t>(in.size());
  const uint64_t k = nt::log2_power_of_two(n);
  assert(l2 <= k);
  const uint64_t n_levels = k - l2;
  const uint64_t bit_rev_length = rou_order / 2;
  assert(nt::is_power_of_two(bit_rev_length));
  const uint64_t br_bits = nt::log2_power_of_two(bit_rev_length);
  std::vector<uint64_t> ws = roots(rou, mod, n);
  std::vector<uint64_t> out = in;
  for (uint64_t level = 0; level < n_levels; ++level)
  {
    const uint64_t d = 1ULL << (k - 1 - level);
    for (uint64_t j = 0; j < (1ULL << level); ++j)
    {
      const uint64_t phi_idx = nt::bit_reverse((1ULL << level) + j, br_bits);
      const uint64_t phi = ws[phi_idx];
      for (uint64_t u = j * 2 * d; u < j * 2 * d + d; ++u)
      {
        const uint64_t t0 = out[u] % mod;
        const uint64_t t1 = nt::mul_mod(phi, out[u + d], mod);
        out[u] = nt::add_mod(t0, t1, mod);
        out[u + d] = nt::sub_mod(t0, t1, mod);
      }
    }
  }
  return out;
}

std::vector<uint64_t> nc_ntt_inverse_leveled(const std::vector<uint64_t>& in,
                                             uint64_t rou, uint64_t rou_order,
                                             uint64_t mod, uint64_t l2)
{
  assert(nt::is_power_of_two(in.size()));
  const uint64_t n = static_cast<uint64_t>(in.size());
  const uint64_t k = nt::log2_power_of_two(n);
  assert(l2 <= k);
  const uint64_t n_levels = k - l2;
  const uint64_t bit_rev_length = rou_order / 2;
  assert(nt::is_power_of_two(bit_rev_length));
  const uint64_t br_bits = nt::log2_power_of_two(bit_rev_length);
  std::vector<uint64_t> ws = roots(rou, mod, n);
  std::vector<uint64_t> out = in;
  for (uint64_t level = n_levels; level > 0; --level)
  {
    const uint64_t i = level - 1;
    const uint64_t d = 1ULL << (k - 1 - i);
    for (uint64_t j = 0; j < (1ULL << i); ++j)
    {
      const uint64_t phi_idx = nt::bit_reverse((1ULL << i) + j, br_bits);
      const uint64_t phi_inv = nt::inv_mod(ws[phi_idx], mod);
      for (uint64_t u = j * 2 * d; u < j * 2 * d + d; ++u)
      {
        const uint64_t t0 = nt::add_mod(out[u], out[u + d], mod);
        const uint64_t t1 = nt::sub_mod(out[u], out[u + d], mod);
        out[u] = t0;
        out[u + d] = nt::mul_mod(phi_inv, t1, mod);
      }
    }
  }
  const uint64_t norm = nt::inv_mod(n >> l2, mod);
  for (uint64_t& x : out) x = nt::mul_mod(x, norm, mod);
  return out;
}

std::vector<uint64_t> compute_basemul_twiddles(uint64_t n, uint64_t l2,
                                               uint64_t prime_mod,
                                               uint64_t rou_2g)
{
  assert(nt::is_power_of_two(n));
  const uint64_t m = 1ULL << l2;
  assert(n % m == 0);
  const uint64_t g = n / m;
  assert(nt::is_power_of_two(g));
  std::vector<uint64_t> out(g);
  if (g == 1)
  {
    out[0] = 1 % prime_mod;
    return out;
  }
  const std::vector<uint64_t> ws = roots(rou_2g, prime_mod, n);
  const uint64_t n_levels = nt::log2_power_of_two(g);
  const uint64_t br_bits = nt::log2_power_of_two(g);
  const uint64_t level = n_levels - 1;
  int64_t idx = static_cast<int64_t>(g) - 1;
  for (uint64_t j = 0; j < (1ULL << level); ++j)
  {
    const uint64_t phi_idx = nt::bit_reverse((1ULL << level) + j, br_bits);
    const uint64_t phi = nt::inv_mod(ws[phi_idx], prime_mod);
    out[static_cast<std::size_t>(idx--)] = phi;
    out[static_cast<std::size_t>(idx--)] = nt::neg_mod(phi, prime_mod);
  }
  return out;
}
