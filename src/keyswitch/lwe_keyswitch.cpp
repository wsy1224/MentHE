#include "lwe_keyswitch.h"

#include "pow2_arith.h"

#include <cassert>
#include <utility>

namespace
{

uint64_t digit_pow2(uint64_t x, uint64_t logq, uint64_t L, uint64_t base_bit,
                    uint64_t digit_i, bool exact)
{
  assert(digit_i < L);
  assert(L * base_bit <= logq);
  if (exact) assert(L * base_bit == logq);
  const uint64_t ignore = logq - L * base_bit;
  const uint64_t h_bit = logq - (digit_i + 1) * base_bit;
  const uint64_t digit_mask = base_bit == 64 ? ~0ULL : ((1ULL << base_bit) - 1);
  uint64_t offset = 0;
  if (!exact && ignore > 0) offset = 1ULL << (ignore - 1);
  x = (x + offset) & pow2::mask64(logq);
  return (h_bit >= 64 ? 0 : (x >> h_bit)) & digit_mask;
}

void lwe_submul_inplace(LWECiphertext& out, const LWECiphertext& in,
                        uint64_t scalar, uint64_t logq)
{
  assert(out.a.size() == in.a.size());
  for (std::size_t i = 0; i < out.a.size(); ++i)
  {
    out.a[i] = pow2::sub64(out.a[i], pow2::mul64(scalar, in.a[i], logq), logq);
  }
  out.b = pow2::sub64(out.b, pow2::mul64(scalar, in.b, logq), logq);
}

}  // namespace

LWEKey lwe_key_from_secret(std::vector<uint64_t> secret, uint64_t logq,
                           double sigma)
{
  LWEKey key;
  key.n = secret.size();
  key.logq = logq;
  key.sigma = sigma;
  key.s = std::move(secret);
  for (uint64_t& x : key.s) x &= pow2::mask64(logq);
  return key;
}

LWEKeySwitchKey lwe_keyswitch_keygen(const std::vector<uint64_t>& input_secret,
                                     const LWEKey& out_key, uint64_t L,
                                     uint64_t base_bit)
{
  assert(L > 0 && base_bit > 0);
  assert(L * base_bit <= out_key.logq);
  LWEKeySwitchKey ksk;
  ksk.logq = out_key.logq;
  ksk.L = L;
  ksk.base_bit = base_bit;
  ksk.input_n = input_secret.size();
  ksk.out_key = out_key;
  ksk.samples.reserve(input_secret.size() * L);
  for (std::size_t i = 0; i < input_secret.size(); ++i)
  {
    for (uint64_t j = 0; j < L; ++j)
    {
      const uint64_t shift = out_key.logq - (j + 1) * base_bit;
      const uint64_t msg = pow2::shl64(input_secret[i], shift, out_key.logq);
      ksk.samples.push_back(lwe_encrypt(msg, out_key));
    }
  }
  return ksk;
}

LWECiphertext lwe_keyswitch(const LWECiphertext& in, const LWEKeySwitchKey& ksk,
                            bool exact_gadget)
{
  assert(in.a.size() == ksk.input_n);
  LWECiphertext out;
  out.logq = ksk.logq;
  out.a.assign(ksk.out_key.n, 0);
  out.b = in.b & pow2::mask64(ksk.logq);

  for (std::size_t i = 0; i < ksk.input_n; ++i)
  {
    for (uint64_t j = 0; j < ksk.L; ++j)
    {
      const uint64_t d = digit_pow2(in.a[i], ksk.logq, ksk.L, ksk.base_bit, j,
                                    exact_gadget);
      if (d == 0) continue;
      lwe_submul_inplace(out, ksk.samples[i * ksk.L + j], d, ksk.logq);
    }
  }
  return out;
}
