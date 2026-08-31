#pragma once

#include "crlwe_types.h"

#include <cstdint>
#include <vector>

CRLEV crlev_encrypt_poly(const std::vector<uint64_t>& message, uint64_t L,
                         uint64_t logB, CRLWEKey& key);
CRGSW crgsw_encrypt_monomial(uint64_t power, uint64_t L, uint64_t logB,
                             CRLWEKey& key);
CRLEV crlwe_make_rlk(CRLWEKey& key, uint64_t L, uint64_t logB);
CRLEV crlwe_make_atk(CRLWEKey& key, uint64_t t, uint64_t L, uint64_t logB);
CRATK cr_atk_keygen(CRLWEKey& key, uint64_t L, uint64_t logB);
CRATK cr_atk_keygen_list(CRLWEKey& key, const std::vector<uint64_t>& t_list,
                         uint64_t L, uint64_t logB);
const CRLEV* cr_atk_lookup(const CRATK& atk, uint64_t t);
CRBSK cr_bsk_keygen(const std::vector<uint64_t>& s, uint64_t L, uint64_t logB,
                    CRLWEKey& key);
CRLEV crlev_trivial_gadget(CRLWEContext& ctx, uint64_t L, uint64_t logB);
