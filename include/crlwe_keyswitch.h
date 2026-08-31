#pragma once

#include "crlwe_types.h"

#include <cstdint>

CRLWECiphertext crlwe_scheme_switch(const CRLWECiphertext& in,
                                    const CRLEV& rlk, CRLWEContext& ctx);
void crlwe_scheme_switch_to(CRLWECiphertext& out, const CRLWECiphertext& in,
                            const CRLEV& rlk, CRLWEContext& ctx);
CRGSW crlwe_scheme_switch(const CRLEV& in, const CRLEV& rlk,
                          CRLWEContext& ctx);
void crlwe_scheme_switch_to(CRGSW& out, const CRLEV& in, const CRLEV& rlk,
                            CRLWEContext& ctx);
CRLWECiphertext crlwe_keyswitch(const CRLWECiphertext& in, const CRLEV& ksk,
                                CRLWEContext& ctx);
void crlwe_keyswitch_to(CRLWECiphertext& out, const CRLWECiphertext& in,
                        const CRLEV& ksk, CRLWEContext& ctx);
CRLEV crlev_keyswitch(const CRLEV& in, const CRLEV& ksk, CRLWEContext& ctx);
void crlev_keyswitch_to(CRLEV& out, const CRLEV& in, const CRLEV& ksk,
                        CRLWEContext& ctx);
CRLWECiphertext crlwe_homauto(const CRLWECiphertext& in, uint64_t t,
                              const CRLEV& atk, CRLWEContext& ctx);
void crlwe_homauto_to(CRLWECiphertext& out, const CRLWECiphertext& in,
                      uint64_t t, const CRLEV& atk, CRLWEContext& ctx);
CRLEV crlev_homauto(const CRLEV& in, uint64_t t, const CRLEV& atk,
                    CRLWEContext& ctx);
void crlev_homauto_to(CRLEV& out, const CRLEV& in, uint64_t t,
                      const CRLEV& atk, CRLWEContext& ctx);
