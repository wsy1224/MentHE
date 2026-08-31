#pragma once

#include "poly_backend.h"
#include "pow2_arith.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

struct CRLWEContext
{
  std::size_t N = 0;
  uint64_t logq = 64;
  uint64_t fft_split_count_override = 0;
  PolyBackend poly;

  CRLWEContext(std::size_t n, uint64_t logq_);
};

struct CRLWEKey
{
  CRLWEContext* ctx = nullptr;
  double sigma = 0.0;
  std::vector<uint64_t> z;
  PolyFFT64 z_fft;
};

struct CRLWECiphertext
{
  std::vector<uint64_t> a;
  std::vector<uint64_t> b;
};

struct CRLWE128Ciphertext
{
  std::vector<pow2::U128> a;
  std::vector<pow2::U128> b;
};

struct CRLWE_FFT
{
  PolyFFT64 a;
  PolyFFT64 b;
  // true means the coefficient result has already been folded back to X^N-1
  // before this FFT. false means it is a raw product spectrum and must be
  // ifft+wrap before another multiplication.
  bool wrapped = true;
};

struct CRLEV_FFT
{
  std::size_t N = 0;
  std::size_t fft_size = 0;
  std::size_t freq_size = 0;
  uint64_t L = 0;
  uint64_t logB = 0;
  uint64_t limb_bits = 13;
  uint64_t limb_count = 5;
  uint64_t split_count = 5;
  uint64_t output_shift = 0;
  bool single_limb = false;
  bool approximate = false;
  bool wrapped = true;
  // sample, component(a/b), limb, freq, real/imag
  std::vector<double> spectra;
};

using CRLEVFFTCache = CRLEV_FFT;

struct CRLEV128FFTCache
{
  std::size_t N = 0;
  std::size_t fft_size = 0;
  std::size_t freq_size = 0;
  uint64_t L = 0;
  uint64_t logB = 0;
  uint64_t limb_bits = 10;
  uint64_t limb_count = 13;
  std::vector<uint64_t> limb_bit_widths;
  std::vector<uint64_t> limb_shifts;
  std::vector<double> spectra;
};

struct CRLEV
{
  uint64_t L = 0;
  uint64_t logB = 0;
  std::vector<CRLWECiphertext> samples;
  mutable std::shared_ptr<CRLEVFFTCache> fft_cache;
};

struct CRLEV128
{
  uint64_t L = 0;
  uint64_t logB = 0;
  std::vector<CRLWE128Ciphertext> samples;
  mutable std::shared_ptr<CRLEV128FFTCache> fft_cache;
};

struct CRGSW
{
  uint64_t L = 0;
  uint64_t logB = 0;
  CRLEV a;
  CRLEV b;
};

struct CRGSW128
{
  uint64_t L = 0;
  uint64_t logB = 0;
  CRLEV128 a;
  CRLEV128 b;
};

using RLEV_FFT = CRLEV_FFT;

struct RGSW_FFT
{
  uint64_t L = 0;
  uint64_t logB = 0;
  std::shared_ptr<RLEV_FFT> a;
  std::shared_ptr<RLEV_FFT> b;
};

struct CRATK
{
  uint64_t N = 0;
  std::vector<uint64_t> t;
  std::vector<CRLEV> keys;
  std::unordered_map<uint64_t, std::size_t> table;
};

struct CRBSK
{
  std::vector<CRGSW> samples;
};

using CRLWE_Key = CRLWEKey;
using CRLWE = CRLWECiphertext;
