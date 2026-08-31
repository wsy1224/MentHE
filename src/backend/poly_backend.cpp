#include "poly_backend.h"

#include <algorithm>
#include <cassert>

namespace
{

uint64_t split_shift(const PolyFFT64& poly_fft, uint64_t split)
{
  if (poly_fft.params.limbs.single_limb) return poly_fft.params.limbs.output_shift;
  return poly_fft.params.limbs.output_shift + split * poly_fft.params.limbs.limb_bits;
}

void check_poly_fft_shape(const Poly64& lhs, const PolyFFT64& rhs,
                          const PolyBackend& backend)
{
  assert(lhs.coeffs.size() == backend.degree());
  assert(rhs.params.N == backend.degree());
  assert(rhs.params.freq_size == backend.freq_size());
  assert(rhs.params.limbs.split_count > 0);
  assert(rhs.spectra.size() ==
         static_cast<std::size_t>(rhs.params.limbs.split_count) *
             rhs.params.freq_size * 2);
}

}  // namespace

PolyBackend::PolyBackend(std::size_t n)
{
  ensure(n);
}

void PolyBackend::ensure(std::size_t n)
{
  fft_engine.ensure(n);
  params.N = n;
  params.fft_size = fft_engine.fft_size();
  params.freq_size = fft_engine.freq_size();
}

void PolyBackend::mul_mod_2_64(uint64_t* out, const uint64_t* lhs,
                               const uint64_t* rhs, RingType ring)
{
  fft_engine.mul_mod_2_64(out, lhs, rhs, ring);
}

void poly_mul_ring_to(std::vector<uint64_t>& out,
                      const std::vector<uint64_t>& lhs,
                      const std::vector<uint64_t>& rhs,
                      PolyBackend& backend, RingType ring)
{
  assert(lhs.size() == rhs.size());
  assert(lhs.size() == backend.degree());
  out.resize(lhs.size());
  backend.mul_mod_2_64(out.data(), lhs.data(), rhs.data(), ring);
}

std::vector<uint64_t> poly_mul_ring(const std::vector<uint64_t>& lhs,
                                    const std::vector<uint64_t>& rhs,
                                    PolyBackend& backend,
                                    RingType ring)
{
  std::vector<uint64_t> out;
  poly_mul_ring_to(out, lhs, rhs, backend, ring);
  return out;
}

Poly64 make_poly64(const std::vector<uint64_t>& coeffs, uint64_t logq)
{
  Poly64 out;
  out.logq = logq;
  out.coeffs = coeffs;
  return out;
}

PolyFFT64 poly_to_fft(const Poly64& poly, PolyBackend& backend,
                      bool signed_coeffs)
{
  assert(poly.coeffs.size() == backend.degree());
  PolyFFT64 out;
  PolyFFTParams params = backend.params;
  params.logq = poly.logq;
  params.limbs = FFTLimbConfig{};
  params.limbs.approximate = false;
  out.reset(params, PolyFFTState::CoefficientRing);
  (void)signed_coeffs;
  backend.fft().forward_signed_poly(out.split_ptr(0), poly.coeffs.data());
  return out;
}

void poly_mul_fft_to_fft(PolyFFT64& out, const Poly64& lhs,
                         const PolyFFT64& rhs, PolyBackend& backend)
{
  check_poly_fft_shape(lhs, rhs, backend);
  out.reset(rhs.params, PolyFFTState::ProductBeforeWrap);

  std::vector<double> lhs_fft(rhs.params.freq_size * 2, 0.0);
  backend.fft().forward_signed_poly(lhs_fft.data(), lhs.coeffs.data());
  for (uint64_t split = 0; split < rhs.params.limbs.split_count; ++split)
  {
    backend.fft().pointwise_mul_add(out.split_ptr(split), lhs_fft.data(),
                                    rhs.split_ptr(split));
  }
}

PolyFFT64 poly_mul_fft_to_fft(const Poly64& lhs, const PolyFFT64& rhs,
                              PolyBackend& backend)
{
  PolyFFT64 out;
  poly_mul_fft_to_fft(out, lhs, rhs, backend);
  return out;
}

void poly_fft_wrap_to_poly(Poly64& out, const PolyFFT64& in,
                           PolyBackend& backend, RingType ring)
{
  assert(in.params.N == backend.degree());
  assert(in.params.freq_size == backend.freq_size());
  out.logq = in.params.logq;
  out.coeffs.assign(backend.degree(), 0);
  for (uint64_t split = 0; split < in.params.limbs.split_count; ++split)
  {
    const uint64_t shift = split_shift(in, split);
    if (in.params.limbs.approximate)
    {
      backend.fft().inverse_fold_add_mod_2_64_approx(
          out.coeffs.data(), in.split_ptr(split), ring, shift);
    }
    else
    {
      backend.fft().inverse_fold_add(out.coeffs.data(), in.split_ptr(split),
                                     shift, ring);
    }
  }
}

Poly64 poly_fft_wrap_to_poly(const PolyFFT64& in, PolyBackend& backend,
                             RingType ring)
{
  Poly64 out;
  poly_fft_wrap_to_poly(out, in, backend, ring);
  return out;
}

void poly_mul_fft_to_poly(Poly64& out, const Poly64& lhs,
                          const PolyFFT64& rhs, PolyBackend& backend,
                          RingType ring)
{
  PolyFFT64 product_fft = poly_mul_fft_to_fft(lhs, rhs, backend);
  poly_fft_wrap_to_poly(out, product_fft, backend, ring);
}

Poly64 poly_mul_fft_to_poly(const Poly64& lhs, const PolyFFT64& rhs,
                            PolyBackend& backend, RingType ring)
{
  Poly64 out;
  poly_mul_fft_to_poly(out, lhs, rhs, backend, ring);
  return out;
}
