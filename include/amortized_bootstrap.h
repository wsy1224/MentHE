#pragma once

#include "crlwe_types.h"
#include "dimred_keyswitch.h"
#include "lwe_keyswitch.h"
#include "revtrace.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

struct BootstrapGadgetParams
{
  uint64_t L0 = 4;
  uint64_t base_bit0 = 10;
  uint64_t L1 = 2;
  uint64_t base_bit1 = 9;
  uint64_t L2 = 2;
  uint64_t base_bit2 = 9;
  uint64_t rlk_length = 5;
  uint64_t rlk_base_bit = 10;
  uint64_t rlk_l2_length = 5;
  uint64_t rlk_l2_base_bit = 10;
  uint64_t atk_l1_length = 5;
  uint64_t atk_l1_base_bit = 9;
  uint64_t atk_l2_length = 1;
  uint64_t atk_l2_base_bit = 27;
  uint64_t atk_l3_length = 1;
  uint64_t atk_l3_base_bit = 27;
  uint64_t layer1_fft_split_count = 0;
  uint64_t layer2_fft_split_count = 0;
  uint64_t layer3_fft_split_count = 0;
  bool use_three_layer = false;
  uint64_t stage0_q0_bits = 128;
  uint64_t three_layer_l1 = 0;
  uint64_t three_layer_l2 = 0;
  bool three_layer_prefix_stage1 = false;
};

struct BootstrapRho2State
{
  std::vector<CRGSW> bsk;
  CRLEV rlk;
  std::unordered_map<uint64_t, CRLEV> atk_l1;
  std::unordered_map<uint64_t, CRLEV> atk_l2;
};

struct BootstrapRho3State
{
  std::vector<CRGSW> bsk64;
  std::vector<CRGSW128> bsk128;
  CRLEV rlk64;
  CRLEV rlk_l2;
  CRLEV128 rlk128_to64;
  std::unordered_map<uint64_t, CRLEV> atk_l1_64;
  std::unordered_map<uint64_t, CRLEV> atk_l2;
  std::unordered_map<uint64_t, CRLEV> atk_l3;
  std::unordered_map<uint64_t, CRLEV128> atk_l1_128;
  std::vector<std::vector<uint64_t>> stage1_weights;
  std::vector<std::vector<uint64_t>> stage2_weights;
};

struct AmortizedBootstrapContext
{
  std::size_t n = 0;
  uint64_t l2 = 0;
  uint64_t m = 0;
  uint64_t g = 0;
  uint64_t N = 0;
  uint64_t logq = 64;
  uint64_t rou_2g = 0;

  std::vector<uint64_t> s_mod_N;
  std::vector<uint64_t> hat_s;
  std::vector<uint64_t> basemul_twiddles;

  CRLWEKey cr_key;
  BootstrapGadgetParams boot;
  BootstrapRho2State rho2;
  BootstrapRho3State rho3;

  LWEKey lwe_key;
  LWEKeySwitchKey dimred_ksk;
  LWEBlockKeySwitchKey dimred_block_ksk;

  std::unique_ptr<RLWEContext> revtrace_ctx;
  RLWEKey revtrace_key;
  RevTraceKeyset revtrace_kset;
};

AmortizedBootstrapContext amortized_bootstrap_init(
    const std::vector<uint64_t>& s_mod_N, CRLWEKey cr_key, uint64_t l2,
    const BootstrapGadgetParams& boot, uint64_t dimred_L,
    uint64_t dimred_base_bit, uint64_t pack_L,
    uint64_t pack_base_bit, double lwe_sigma);

std::vector<uint64_t> amortized_bootstrap_expected_exponents(
    const AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff);

std::vector<CRLWECiphertext> amortized_bootstrap_run_crlwe(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& test_vector);

std::vector<LWECiphertext> amortized_bootstrap_run_lwe(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget);

std::vector<LWECiphertext> amortized_bootstrap_run_extract_lwe(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget,
    std::vector<uint64_t>* cr_phase_values = nullptr);

std::vector<LWECiphertext> amortized_bootstrap_run_extract_lwe_rho2(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget,
    std::vector<uint64_t>* cr_phase_values = nullptr);

std::vector<LWECiphertext> amortized_bootstrap_run_extract_lwe_rho3(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget,
    std::vector<uint64_t>* cr_phase_values = nullptr);

std::vector<LWECiphertext> amortized_bootstrap_run_extract_lwe_row_tvs(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<std::vector<uint64_t>>& test_vectors_per_row,
    bool exact_dimred_gadget, std::vector<uint64_t>* cr_phase_values = nullptr);

RLWECiphertext amortized_bootstrap_run_full(
    AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& a_coeff,
    const std::vector<uint64_t>& b_coeff,
    const std::vector<uint64_t>& test_vector, bool exact_dimred_gadget,
    bool exact_revtrace_gadget);

std::vector<uint64_t> amortized_bootstrap_row_test_vector(
    const AmortizedBootstrapContext& ctx, const std::vector<uint64_t>& test_vector,
    uint64_t row);

void amortized_bootstrap_reset_stage_timing();
std::array<double, 4> amortized_bootstrap_stage_timing_ms();
