#pragma once

#include "poly_types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include <fftw3.h>

class FFTPolyMultiplier
{
public:
  FFTPolyMultiplier() = default;
  explicit FFTPolyMultiplier(std::size_t n) { ensure(n); }
  ~FFTPolyMultiplier();

  FFTPolyMultiplier(const FFTPolyMultiplier&) = delete;
  FFTPolyMultiplier& operator=(const FFTPolyMultiplier&) = delete;

  void ensure(std::size_t n);
  std::size_t degree() const { return n_; }
  std::size_t fft_size() const { return fft_size_; }
  std::size_t freq_size() const { return freq_size_; }

  // out = a * b in Z_{2^64}[X]/(X^N +/- 1).
  void mul_mod_2_64(uint64_t* out, const uint64_t* a, const uint64_t* b,
                    RingType ring);
  // out = digit * b where digit coefficients are small signed two's-complement
  // values produced by centered gadget decomposition.
  void mul_signed_digit_mod_2_64(uint64_t* out, const uint64_t* digit,
                                 const uint64_t* b, RingType ring);
  void mul_signed_digit_pair_mod_2_64(uint64_t* out0, uint64_t* out1,
                                      const uint64_t* digit,
                                      const uint64_t* b0,
                                      const uint64_t* b1, RingType ring);
  void forward_signed_poly(double* freq_interleaved, const uint64_t* digit);
  void forward_signed_poly_low64_strided(double* freq_interleaved,
                                         const void* digit, std::size_t stride);
  void forward_signed_poly_shifted(double* freq_interleaved,
                                   const uint64_t* poly,
                                   uint64_t right_shift);
  void forward_limb13(double* freq_interleaved, const uint64_t* poly,
                      uint64_t limb);
  void forward_limb_bits(double* freq_interleaved, const uint64_t* poly,
                         uint64_t limb, uint64_t limb_bits);
  void forward_unsigned_poly_bits(double* freq_interleaved,
                                  const uint64_t* coeffs,
                                  uint64_t coeff_bits);
  void inverse_fold_add(uint64_t* out, const double* freq_interleaved,
                        uint64_t shift, RingType ring);
  void inverse_fold_add_pair(uint64_t* out0, uint64_t* out1,
                             const double* freq0_interleaved,
                             const double* freq1_interleaved, uint64_t shift,
                             RingType ring);
  // Approximate torus recovery used by the fast FFT path.  It rounds the inverse
  // FFT coefficient first, then reduces the shifted value modulo 2^64.
  void inverse_fold_add_mod_2_64_approx(uint64_t* out,
                                        const double* freq_interleaved,
                                        RingType ring, uint64_t shift = 0);
  void inverse_fold_add_pair_mod_2_64_approx(
      uint64_t* out0, uint64_t* out1, const double* freq0_interleaved,
      const double* freq1_interleaved, RingType ring, uint64_t shift = 0,
      bool overwrite_initial = false);
  void pointwise_mul_add(double* acc_interleaved,
                         const double* lhs_interleaved,
                         const double* rhs_interleaved) const;
  void pointwise_mul_add_pair(double* acc0_interleaved,
                              double* acc1_interleaved,
                              const double* lhs_interleaved,
                              const double* rhs0_interleaved,
                              const double* rhs1_interleaved) const;

private:
  void destroy();
  void run_limb_conv(std::vector<uint64_t>& acc, const uint64_t* a,
                     const uint64_t* b, uint64_t limb_a, uint64_t limb_b,
                     RingType ring);
  void run_signed_digit_limb_conv(std::vector<uint64_t>& acc,
                                  const uint64_t* digit, const uint64_t* b,
                                  uint64_t limb_b, RingType ring);
  void run_signed_digit_limb_conv_with_cached_digit(std::vector<uint64_t>& acc,
                                                    const uint64_t* b,
                                                    uint64_t limb_b,
                                                    RingType ring);

  std::size_t n_ = 0;
  std::size_t fft_size_ = 0;
  std::size_t freq_size_ = 0;
  double* a_time_ = nullptr;
  double* b_time_ = nullptr;
  double* c_time_ = nullptr;
  fftw_complex* a_freq_ = nullptr;
  fftw_complex* b_freq_ = nullptr;
  fftw_complex* c_freq_ = nullptr;
  fftw_complex* pair_freq_ = nullptr;
  fftw_complex* pair_time_ = nullptr;
  fftw_plan plan_a_ = nullptr;
  fftw_plan plan_b_ = nullptr;
  fftw_plan plan_inv_ = nullptr;
  fftw_plan plan_inv_pair_ = nullptr;
};
