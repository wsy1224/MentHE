#pragma once

#include "crlwe_types.h"

#include <cstddef>
#include <cstdint>

CRLWECiphertext crlwe_zero(std::size_t n);
void crlwe_ensure_shape(CRLWECiphertext& ct, std::size_t n);
void crlwe_zero_inplace(CRLWECiphertext& ct);
void crlev_ensure_shape(CRLEV& lev, std::size_t n, uint64_t L, uint64_t logB);
