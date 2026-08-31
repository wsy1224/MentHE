#pragma once

#include "poly_types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "fft_poly.h"

class PolyBackend
{
public:
  PolyBackend() = default;
  explicit PolyBackend(std::size_t n);

  PolyBackend(const PolyBackend&) = delete;
  PolyBackend& operator=(const PolyBackend&) = delete;

  void ensure(std::size_t n);
  std::size_t degree() const { return params.N; }
  std::size_t fft_size() const { return params.fft_size; }
  std::size_t freq_size() const { return params.freq_size; }

  void mul_mod_2_64(uint64_t* out, const uint64_t* lhs, const uint64_t* rhs,
                    RingType ring);

  FFTPolyMultiplier& fft() { return fft_engine; }
  const FFTPolyMultiplier& fft() const { return fft_engine; }

  PolyFFTParams params;
  FFTPolyMultiplier fft_engine;
};

void poly_mul_ring_to(std::vector<uint64_t>& out,
                      const std::vector<uint64_t>& lhs,
                      const std::vector<uint64_t>& rhs,
                      PolyBackend& backend, RingType ring);
std::vector<uint64_t> poly_mul_ring(const std::vector<uint64_t>& lhs,
                                    const std::vector<uint64_t>& rhs,
                                    PolyBackend& backend, RingType ring);

Poly64 make_poly64(const std::vector<uint64_t>& coeffs, uint64_t logq = 64);
PolyFFT64 poly_to_fft(const Poly64& poly, PolyBackend& backend,
                      bool signed_coeffs = true);
void poly_mul_fft_to_fft(PolyFFT64& out, const Poly64& lhs,
                         const PolyFFT64& rhs, PolyBackend& backend);
PolyFFT64 poly_mul_fft_to_fft(const Poly64& lhs, const PolyFFT64& rhs,
                              PolyBackend& backend);
void poly_mul_fft_to_poly(Poly64& out, const Poly64& lhs,
                          const PolyFFT64& rhs, PolyBackend& backend,
                          RingType ring);
Poly64 poly_mul_fft_to_poly(const Poly64& lhs, const PolyFFT64& rhs,
                            PolyBackend& backend, RingType ring);
void poly_fft_wrap_to_poly(Poly64& out, const PolyFFT64& in,
                           PolyBackend& backend, RingType ring);
Poly64 poly_fft_wrap_to_poly(const PolyFFT64& in, PolyBackend& backend,
                             RingType ring);
