#pragma once

#include "crlwe_types.h"

#include <cstdint>
#include <vector>

// Materialize/drop FFT-domain storage for CRLEV/CRGSW samples.  This is the
// FFTW analogue of keeping old CRLEV/CRGSW samples in NTT form.
void crlev_precompute_fft(const CRLEV& lev, CRLWEContext& ctx);
void crgsw_precompute_fft(const CRGSW& gsw, CRLWEContext& ctx);
void crlev_precompute_fft_with_split(const CRLEV& lev, CRLWEContext& ctx,
                                     uint64_t split_count);
void crgsw_precompute_fft_with_split(const CRGSW& gsw, CRLWEContext& ctx,
                                     uint64_t split_count);
void crlev_drop_coefficients(CRLEV& lev);
void crgsw_drop_coefficients(CRGSW& gsw);
void crlev_drop_fft_cache(const CRLEV& lev);
void crgsw_drop_fft_cache(const CRGSW& gsw);
bool crlev_has_fft_cache(const CRLEV& lev, CRLWEContext& ctx);
bool crlwe_drop_scheme_switch_coeffs_enabled();

// External product in the cyclic circulant ring.
CRLWECiphertext crlwe_poly_mul_crlev(const std::vector<uint64_t>& poly,
                                     const CRLEV& lev, CRLWEContext& ctx);
void crlwe_poly_mul_crlev_addto(CRLWECiphertext& out,
                                const std::vector<uint64_t>& poly,
                                const CRLEV& lev, CRLWEContext& ctx);
CRLWE_FFT crlwe_poly_mul_crlev_fft(const std::vector<uint64_t>& poly,
                                   const CRLEV& lev, CRLWEContext& ctx);
void crlwe_poly_mul_crlev_fft_to(CRLWE_FFT& out,
                                 const std::vector<uint64_t>& poly,
                                 const CRLEV& lev, CRLWEContext& ctx);
CRLWECiphertext crlwe_fft_wrap_to_coeff(const CRLWE_FFT& in,
                                        CRLWEContext& ctx);
void crlwe_fft_wrap_to_coeff_to(CRLWECiphertext& out, const CRLWE_FFT& in,
                                CRLWEContext& ctx);
CRLWECiphertext crlwe_poly_mul_crlev_pair(const std::vector<uint64_t>& poly0,
                                          const CRLEV& lev0,
                                          const std::vector<uint64_t>& poly1,
                                          const CRLEV& lev1,
                                          CRLWEContext& ctx);
void crlwe_poly_mul_crlev_pair_to(CRLWECiphertext& out,
                                  const std::vector<uint64_t>& poly0,
                                  const CRLEV& lev0,
                                  const std::vector<uint64_t>& poly1,
                                  const CRLEV& lev1, CRLWEContext& ctx);
CRLWECiphertext crlwe_external_product(const CRLWECiphertext& in,
                                       const CRGSW& gsw, CRLWEContext& ctx);
void crlwe_external_product_to(CRLWECiphertext& out, const CRLWECiphertext& in,
                               const CRGSW& gsw, CRLWEContext& ctx);
CRLWECiphertext crlwe_mul_rgsw_fft(const CRLWECiphertext& in,
                                   const RGSW_FFT& gsw_fft,
                                   CRLWEContext& ctx);
CRLWECiphertext crlwe_mul_crlev_with_rlk(const CRLWECiphertext& in,
                                         const CRLEV& lev, const CRLEV& rlk,
                                         CRLWEContext& ctx);
void crlwe_mul_crlev_with_rlk_to(CRLWECiphertext& out,
                                 const CRLWECiphertext& in, const CRLEV& lev,
                                 const CRLEV& rlk, CRLWEContext& ctx);
CRLEV crlev_mul_crgsw(const CRLEV& in, const CRGSW& gsw, CRLWEContext& ctx);
void crlev_mul_crgsw_to(CRLEV& out, const CRLEV& in, const CRGSW& gsw,
                        CRLWEContext& ctx);
CRLEV crlev_mul_crlev_with_rlk(const CRLEV& in, const CRLEV& lev,
                               const CRLEV& rlk, CRLWEContext& ctx);
void crlev_mul_crlev_with_rlk_to(CRLEV& out, const CRLEV& in,
                                 const CRLEV& lev, const CRLEV& rlk,
                                 CRLWEContext& ctx);
