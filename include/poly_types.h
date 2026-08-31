#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

enum class RingType
{
  Cyclic,
  Negacyclic,
};

enum class PolyFFTState
{
  CoefficientRing,
  ProductBeforeWrap,
};

struct FFTLimbConfig
{
  uint64_t limb_bits = 64;
  uint64_t split_count = 1;
  uint64_t output_shift = 0;
  bool approximate = true;
  bool single_limb = true;
};

struct PolyFFTParams
{
  std::size_t N = 0;
  std::size_t fft_size = 0;
  std::size_t freq_size = 0;
  uint64_t logq = 64;
  FFTLimbConfig limbs;
};

template <typename Word>
struct PolyT
{
  uint64_t logq = 64;
  std::vector<Word> coeffs;
};

using Poly64 = PolyT<uint64_t>;
using Poly128 = PolyT<unsigned __int128>;
using poly = Poly64;

struct PolyFFT64
{
  PolyFFTParams params;
  PolyFFTState state = PolyFFTState::CoefficientRing;
  // split, freq, real/imag
  std::vector<double> spectra;

  void reset(const PolyFFTParams& p, PolyFFTState s)
  {
    params = p;
    state = s;
    spectra.assign(static_cast<std::size_t>(params.limbs.split_count) *
                       params.freq_size * 2,
                   0.0);
  }

  double* split_ptr(uint64_t split)
  {
    return spectra.data() + static_cast<std::size_t>(split) *
                                params.freq_size * 2;
  }

  const double* split_ptr(uint64_t split) const
  {
    return spectra.data() + static_cast<std::size_t>(split) *
                                params.freq_size * 2;
  }
};

struct PolyFFT128
{
  PolyFFTParams params;
  PolyFFTState state = PolyFFTState::CoefficientRing;
  std::vector<double> spectra;
};

using poly_FFT = PolyFFT64;
