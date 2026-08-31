#pragma once

#include "crlwe_types.h"

#include <cstddef>
#include <cstdint>
#include <vector>

CRLWEKey crlwe_keygen_sparse_ternary(CRLWEContext& ctx, std::size_t h,
                                     double sigma);
CRLWECiphertext crlwe_encrypt_poly(const std::vector<uint64_t>& message,
                                   CRLWEKey& key);
CRLWECiphertext crlwe_encrypt_zero(CRLWEKey& key);
CRLWECiphertext crlwe_encrypt_monomial(uint64_t u, uint64_t power,
                                       CRLWEKey& key);
std::vector<uint64_t> crlwe_phase(const CRLWECiphertext& ct, CRLWEKey& key);
void crlwe_add_inplace(CRLWECiphertext& out, const CRLWECiphertext& in,
                       uint64_t logq);
void crlwe_sub_inplace(CRLWECiphertext& out, const CRLWECiphertext& in,
                       uint64_t logq);
