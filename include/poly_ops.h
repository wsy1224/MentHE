#pragma once

#include "crlwe_types.h"
#include "lwe.h"
#include "poly_backend.h"
#include "rlwe.h"

#include <cstdint>
#include <vector>

std::vector<uint64_t> poly_mul_monomial_cyclic(const std::vector<uint64_t>& in,
                                               uint64_t k, uint64_t logq);
void poly_mul_monomial_cyclic_to(std::vector<uint64_t>& out,
                                 const std::vector<uint64_t>& in, uint64_t k,
                                 uint64_t logq);
std::vector<uint64_t> poly_mul_monomial_negacyclic(const std::vector<uint64_t>& in,
                                                   uint64_t k, uint64_t logq);
std::vector<uint64_t> poly_automorphism_cyclic(const std::vector<uint64_t>& in,
                                               uint64_t t);
void poly_automorphism_cyclic_to(std::vector<uint64_t>& out,
                                 const std::vector<uint64_t>& in, uint64_t t);
std::vector<uint64_t> poly_automorphism_negacyclic(const std::vector<uint64_t>& in,
                                                   uint64_t t, uint64_t logq);

void crlwe_mul_monomial_inplace(CRLWECiphertext& ct, uint64_t k, uint64_t logq);
LWECiphertext crlwe_extract_const_lwe(const CRLWECiphertext& ct, uint64_t logq);

void rlwe_mul_monomial_negacyclic_inplace(RLWECiphertext& ct, uint64_t k,
                                          uint64_t logq);
void rlwe_mod_down_div2_inplace(RLWECiphertext& ct);
