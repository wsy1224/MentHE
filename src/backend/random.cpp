#include "random.h"

#include "pow2_arith.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>

namespace rnd
{
namespace
{

std::mt19937_64& engine()
{
  static thread_local std::mt19937_64 eng{std::random_device{}()};
  return eng;
}

}  // namespace

void seed(uint64_t seed_value)
{
  engine().seed(seed_value);
}

uint64_t uniform_u64()
{
  return engine()();
}

uint64_t uniform_mod_2k(uint64_t logq)
{
  return uniform_u64() & pow2::mask64(logq);
}

int64_t gaussian_i64(double sigma)
{
  if (sigma <= 0.0) return 0;
  std::normal_distribution<double> dist(0.0, sigma);
  return static_cast<int64_t>(std::llround(dist(engine())));
}

std::vector<uint64_t> uniform_poly(std::size_t n, uint64_t logq)
{
  std::vector<uint64_t> out(n);
  const uint64_t mask = pow2::mask64(logq);
  for (uint64_t& x : out) x = uniform_u64() & mask;
  return out;
}

std::vector<uint64_t> error_poly(std::size_t n, uint64_t logq, double sigma)
{
  std::vector<uint64_t> out(n, 0);
  const uint64_t mask = pow2::mask64(logq);
  for (uint64_t& x : out) x = static_cast<uint64_t>(gaussian_i64(sigma)) & mask;
  return out;
}

std::vector<uint64_t> clwe_uniform_sumzero(std::size_t n, uint64_t logq)
{
  assert(n > 0);
  std::vector<uint64_t> out = uniform_poly(n, logq);
  const uint64_t mask = pow2::mask64(logq);
  out[0] = 0;
  for (std::size_t i = 1; i < n; ++i)
    out[0] = pow2::sub64(out[0], out[i], logq);
  out[0] &= mask;
  return out;
}

void clwe_error_addto(std::vector<uint64_t>& out, uint64_t logq, double sigma)
{
  if (sigma <= 0.0 || out.empty()) return;
  const uint64_t count = static_cast<uint64_t>(
      std::pow(sigma, 2) * static_cast<double>(out.size()) / 2.0);
  if (count == 0) return;

  for (uint64_t i = 0; i < count; ++i)
  {
    const std::size_t a = static_cast<std::size_t>(uniform_u64() % out.size());
    const std::size_t b = static_cast<std::size_t>(uniform_u64() % out.size());
    out[a] = pow2::add64(out[a], 1, logq);
    out[b] = pow2::sub64(out[b], 1, logq);
  }
}

std::vector<uint64_t> clwe_error_poly(std::size_t n, uint64_t logq,
                                      double sigma)
{
  std::vector<uint64_t> out(n, 0);
  clwe_error_addto(out, logq, sigma);
  return out;
}

std::vector<uint64_t> sparse_ternary(std::size_t n, std::size_t h,
                                     uint64_t logq)
{
  assert(h <= n);
  std::vector<uint64_t> out(n, 0);
  std::vector<std::size_t> idx(n);
  for (std::size_t i = 0; i < n; ++i) idx[i] = i;
  std::shuffle(idx.begin(), idx.end(), engine());
  const uint64_t neg_one = pow2::neg64(1, logq);
  for (std::size_t i = 0; i < h; ++i) out[idx[i]] = (i & 1) ? neg_one : 1;
  return out;
}

std::vector<uint64_t> binary_secret(std::size_t n)
{
  std::vector<uint64_t> out(n);
  for (uint64_t& x : out) x = uniform_u64() & 1ULL;
  return out;
}

}  // namespace rnd
