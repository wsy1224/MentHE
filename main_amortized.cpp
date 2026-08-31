#include "amortized_bootstrap.h"
#include "crlwe_frontend.h"
#include "number_theory.h"
#include "pow2_arith.h"
#include "random.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

#if defined(__AVX512F__)
const char* kCompiledSimd = "avx512";
#elif defined(__AVX2__)
const char* kCompiledSimd = "avx2";
#else
const char* kCompiledSimd = "scalar";
#endif

struct ExperimentOptions
{
  uint64_t N = 3457;
  uint64_t h = 1728;
  double sigma = 0.71;
  uint64_t l2 = 4;

  uint64_t n = 1024;
  uint64_t lwe_h = 256;
  double lwe_sigma = 1.0;

  uint64_t dimred_L = 10;
  uint64_t dimred_base_bit = 2;
  uint64_t pack_L = 10;
  uint64_t pack_base_bit = 2;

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

  uint64_t input_bits = 8;
  int iters = 1;
  int warmup = 0;
  uint64_t seed = 20260428;
  bool use_exact_dimred_gadget = false;
  bool use_exact_revtrace_gadget = false;
};

uint64_t parse_u64(const char* s)
{
  return static_cast<uint64_t>(std::stoull(std::string(s)));
}

int parse_i32(const char* s)
{
  return std::stoi(std::string(s));
}

double parse_f64(const char* s)
{
  return std::stod(std::string(s));
}

bool parse_bool_u64(const char* s)
{
  return parse_u64(s) != 0;
}

void print_usage(const char* argv0)
{
  std::cout
      << "Usage: " << argv0 << " [options]\n\n"
      << "Core parameters:\n"
      << "  --N <uint> --h <uint> --sigma <float> --l2 <uint>\n"
      << "  --n <uint> --lwe_h <uint> --lwe_sigma <float>\n\n"
      << "Bootstrap gadgets:\n"
      << "  --L0 <uint> --base_bit0 <uint> --L1 <uint> --base_bit1 <uint>\n"
      << "  --L2 <uint> --base_bit2 <uint>\n"
      << "  --rlk_length <uint> --rlk_base_bit <uint>\n"
      << "  --rlk_l2_length <uint> --rlk_l2_base_bit <uint>\n"
      << "  --atk_l1_length <uint> --atk_l1_base_bit <uint>\n"
      << "  --atk_l2_length <uint> --atk_l2_base_bit <uint>\n"
      << "  --atk_l3_length <uint> --atk_l3_base_bit <uint>\n"
      << "  --dimred_L <uint> --dimred_base_bit <uint>\n"
      << "  --pack_L <uint> --pack_base_bit <uint>\n\n"
      << "Execution:\n"
      << "  --input_bits <uint> --iters <int> --warmup <int> --seed <uint>\n"
      << "  --layer1_fft_split_count <0..8> --layer2_fft_split_count <0..8>\n"
      << "  --layer3_fft_split_count <0..8>\n"
      << "  --use_three_layer <0|1>\n"
      << "  --stage0_q0_bits <65..128>\n"
      << "  --three_layer_l1 <uint> --three_layer_l2 <uint>\n"
      << "  --three_layer_prefix_stage1 <0|1>\n"
      << "  --exact_dimred_gadget <0|1> --exact_revtrace_gadget <0|1>\n";
}

ExperimentOptions parse_options(int argc, char** argv)
{
  ExperimentOptions opt;
  for (int i = 1; i < argc; ++i)
  {
    const std::string a = argv[i];
    if (a == "--help")
    {
      print_usage(argv[0]);
      std::exit(0);
    }

    auto need = [&](const char* name) -> const char* {
      if (i + 1 >= argc)
        throw std::runtime_error(std::string("missing value for ") + name);
      return argv[++i];
    };

    if (a == "--N")
      opt.N = parse_u64(need("--N"));
    else if (a == "--h")
      opt.h = parse_u64(need("--h"));
    else if (a == "--sigma")
      opt.sigma = parse_f64(need("--sigma"));
    else if (a == "--l2")
      opt.l2 = parse_u64(need("--l2"));
    else if (a == "--n")
      opt.n = parse_u64(need("--n"));
    else if (a == "--lwe_h")
      opt.lwe_h = parse_u64(need("--lwe_h"));
    else if (a == "--lwe_sigma")
      opt.lwe_sigma = parse_f64(need("--lwe_sigma"));
    else if (a == "--dimred_L")
      opt.dimred_L = parse_u64(need("--dimred_L"));
    else if (a == "--dimred_base_bit")
      opt.dimred_base_bit = parse_u64(need("--dimred_base_bit"));
    else if (a == "--pack_L")
      opt.pack_L = parse_u64(need("--pack_L"));
    else if (a == "--pack_base_bit")
      opt.pack_base_bit = parse_u64(need("--pack_base_bit"));
    else if (a == "--L0")
      opt.L0 = parse_u64(need("--L0"));
    else if (a == "--base_bit0")
      opt.base_bit0 = parse_u64(need("--base_bit0"));
    else if (a == "--L1")
      opt.L1 = parse_u64(need("--L1"));
    else if (a == "--base_bit1")
      opt.base_bit1 = parse_u64(need("--base_bit1"));
    else if (a == "--L2")
      opt.L2 = parse_u64(need("--L2"));
    else if (a == "--base_bit2")
      opt.base_bit2 = parse_u64(need("--base_bit2"));
    else if (a == "--rlk_length")
      opt.rlk_length = parse_u64(need("--rlk_length"));
    else if (a == "--rlk_base_bit")
      opt.rlk_base_bit = parse_u64(need("--rlk_base_bit"));
    else if (a == "--rlk_l2_length")
      opt.rlk_l2_length = parse_u64(need("--rlk_l2_length"));
    else if (a == "--rlk_l2_base_bit")
      opt.rlk_l2_base_bit = parse_u64(need("--rlk_l2_base_bit"));
    else if (a == "--atk_l1_length")
      opt.atk_l1_length = parse_u64(need("--atk_l1_length"));
    else if (a == "--atk_l1_base_bit")
      opt.atk_l1_base_bit = parse_u64(need("--atk_l1_base_bit"));
    else if (a == "--atk_l2_length")
      opt.atk_l2_length = parse_u64(need("--atk_l2_length"));
    else if (a == "--atk_l2_base_bit")
      opt.atk_l2_base_bit = parse_u64(need("--atk_l2_base_bit"));
    else if (a == "--atk_l3_length")
      opt.atk_l3_length = parse_u64(need("--atk_l3_length"));
    else if (a == "--atk_l3_base_bit")
      opt.atk_l3_base_bit = parse_u64(need("--atk_l3_base_bit"));
    else if (a == "--layer1_fft_split_count")
      opt.layer1_fft_split_count = parse_u64(need("--layer1_fft_split_count"));
    else if (a == "--layer2_fft_split_count")
      opt.layer2_fft_split_count = parse_u64(need("--layer2_fft_split_count"));
    else if (a == "--layer3_fft_split_count")
      opt.layer3_fft_split_count = parse_u64(need("--layer3_fft_split_count"));
    else if (a == "--use_three_layer")
      opt.use_three_layer =
          parse_bool_u64(need("--use_three_layer"));
    else if (a == "--stage0_q0_bits")
      opt.stage0_q0_bits = parse_u64(need("--stage0_q0_bits"));
    else if (a == "--three_layer_l1")
      opt.three_layer_l1 = parse_u64(need("--three_layer_l1"));
    else if (a == "--three_layer_l2")
      opt.three_layer_l2 = parse_u64(need("--three_layer_l2"));
    else if (a == "--three_layer_prefix_stage1")
      opt.three_layer_prefix_stage1 =
          parse_bool_u64(need("--three_layer_prefix_stage1"));
    else if (a == "--input_bits")
      opt.input_bits = parse_u64(need("--input_bits"));
    else if (a == "--iters")
      opt.iters = parse_i32(need("--iters"));
    else if (a == "--warmup")
      opt.warmup = parse_i32(need("--warmup"));
    else if (a == "--seed")
      opt.seed = parse_u64(need("--seed"));
    else if (a == "--exact_dimred_gadget")
      opt.use_exact_dimred_gadget = parse_bool_u64(need("--exact_dimred_gadget"));
    else if (a == "--exact_revtrace_gadget")
      opt.use_exact_revtrace_gadget =
          parse_bool_u64(need("--exact_revtrace_gadget"));
    else
      throw std::runtime_error("unknown option: " + a);
  }
  return opt;
}

void validate(const ExperimentOptions& opt)
{
  if (opt.N == 0 || opt.n == 0)
    throw std::runtime_error("N and n must be nonzero");
  if (!nt::is_power_of_two(opt.n))
    throw std::runtime_error("n must be a power of two");
  if (opt.input_bits == 0 || opt.input_bits > 16)
    throw std::runtime_error("input_bits must be in [1,16]");
  if (opt.l2 >= 63)
    throw std::runtime_error("l2 is too large");

  const uint64_t m = 1ULL << opt.l2;
  if (m == 0 || opt.n % m != 0)
    throw std::runtime_error("n must be divisible by 2^l2");
  const uint64_t g = opt.n / m;
  if (!nt::is_power_of_two(g))
    throw std::runtime_error("n / 2^l2 must be a power of two");
  if (((opt.N - 1) % (2 * g)) != 0)
    throw std::runtime_error("N-1 must be divisible by 2*(n/2^l2)");
  if (opt.h > opt.N)
    throw std::runtime_error("h must be <= N");
  if (opt.lwe_h > opt.n)
    throw std::runtime_error("lwe_h must be <= n");

  const uint64_t stage0_bits =
      opt.use_three_layer ? opt.stage0_q0_bits : uint64_t{64};
  if (opt.use_three_layer &&
      (opt.stage0_q0_bits < 65 || opt.stage0_q0_bits > 128))
    throw std::runtime_error("stage0_q0_bits must be in [65,128]");
  if (!opt.use_three_layer && opt.stage0_q0_bits != 128)
    throw std::runtime_error("stage0_q0_bits is only supported for rho=3");
  if (opt.L0 * opt.base_bit0 > stage0_bits)
    throw std::runtime_error("L0 * base_bit0 must fit the active stage0 modulus bits");
  if (opt.L1 * opt.base_bit1 > 64)
    throw std::runtime_error("L1 * base_bit1 must be <= 64");
  if (opt.use_three_layer && opt.L2 * opt.base_bit2 > 64)
    throw std::runtime_error("L2 * base_bit2 must be <= 64");
  if (opt.rlk_length * opt.rlk_base_bit > stage0_bits)
    throw std::runtime_error("rlk_length * rlk_base_bit must fit the active stage0 modulus bits");
  if (opt.use_three_layer &&
      opt.rlk_l2_length * opt.rlk_l2_base_bit > 64)
    throw std::runtime_error("rlk_l2_length * rlk_l2_base_bit must be <= 64");
  if (opt.atk_l1_length * opt.atk_l1_base_bit > stage0_bits)
    throw std::runtime_error("atk_l1_length * atk_l1_base_bit must fit the active stage0 modulus bits");
  if (opt.atk_l2_length * opt.atk_l2_base_bit > 64)
    throw std::runtime_error("atk_l2_length * atk_l2_base_bit must be <= 64");
  if (opt.use_three_layer &&
      opt.atk_l3_length * opt.atk_l3_base_bit > 64)
    throw std::runtime_error("atk_l3_length * atk_l3_base_bit must be <= 64");
  if (opt.dimred_L * opt.dimred_base_bit > 64)
    throw std::runtime_error("dimred_L * dimred_base_bit must be <= 64");
  if (opt.pack_L * opt.pack_base_bit > 64)
    throw std::runtime_error("pack_L * pack_base_bit must be <= 64");
  if (opt.layer1_fft_split_count > 8 || opt.layer2_fft_split_count > 8 ||
      opt.layer3_fft_split_count > 8)
    throw std::runtime_error("layer FFT split counts must be in [0,8]");
  if (opt.use_three_layer)
  {
    if (opt.three_layer_l1 == 0 || opt.three_layer_l2 == 0)
      throw std::runtime_error(
          "use_three_layer requires three_layer_l1 and three_layer_l2");
    if (opt.three_layer_l1 + opt.three_layer_l2 != nt::log2_power_of_two(g))
      throw std::runtime_error(
          "three_layer_l1 + three_layer_l2 must equal log2(n / 2^l2)");
  }
  if (opt.use_exact_dimred_gadget && opt.dimred_L * opt.dimred_base_bit != 64)
    throw std::runtime_error(
        "exact dimred gadget requires dimred_L * dimred_base_bit == 64");
  if (opt.use_exact_revtrace_gadget && opt.pack_L * opt.pack_base_bit != 64)
    throw std::runtime_error(
        "exact revtrace gadget requires pack_L * pack_base_bit == 64");
  if (opt.iters <= 0)
    throw std::runtime_error("iters must be positive");
  if (opt.warmup < 0)
    throw std::runtime_error("warmup must be nonnegative");
}

double elapsed_ms_since(
    const std::chrono::high_resolution_clock::time_point& start)
{
  return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(
             std::chrono::high_resolution_clock::now() - start)
      .count();
}

std::vector<uint64_t> sparse_ternary_modN(std::size_t n, uint64_t h, uint64_t N)
{
  std::vector<uint64_t> out(n, 0);
  std::vector<std::size_t> idx(n);
  for (std::size_t i = 0; i < n; ++i) idx[i] = i;

  std::mt19937_64 rng(rnd::uniform_u64());
  std::shuffle(idx.begin(), idx.end(), rng);
  for (uint64_t i = 0; i < h; ++i) out[idx[i]] = (i & 1) ? (N - 1) : 1;
  return out;
}

uint64_t encode_lut_value(uint64_t idx, uint64_t input_bits)
{
  return idx << (64 - input_bits);
}

std::vector<uint64_t> build_identity_test_vector(uint64_t N, uint64_t input_bits)
{
  const uint64_t lut_size = 1ULL << input_bits;
  std::vector<uint64_t> tv(N);
  for (uint64_t i = 0; i < N; ++i)
  {
    const __uint128_t num =
        static_cast<__uint128_t>(i) * static_cast<__uint128_t>(lut_size) +
        static_cast<__uint128_t>(N / 2);
    const uint64_t idx =
        static_cast<uint64_t>(num / static_cast<__uint128_t>(N)) % lut_size;
    tv[i] = encode_lut_value(idx, input_bits);
  }
  return tv;
}

std::vector<uint64_t> find_pos_for_lut_values(
    const std::vector<uint64_t>& tv, uint64_t logq,
    const std::vector<uint64_t>& lut)
{
  std::vector<uint64_t> pos(lut.size(), 0);
  std::vector<uint8_t> found(lut.size(), 0);
  const uint64_t mask = pow2::mask64(logq);
  for (uint64_t i = 0; i < tv.size(); ++i)
  {
    const uint64_t v = tv[i] & mask;
    for (uint64_t j = 0; j < lut.size(); ++j)
    {
      if (found[j]) continue;
      if (v == (lut[j] & mask))
      {
        pos[j] = i;
        found[j] = 1;
      }
    }
  }
  return pos;
}

uint64_t round_pow2_phase_to_message(uint64_t phase, uint64_t input_bits)
{
  const uint64_t shift = 64 - input_bits;
  const uint64_t round = 1ULL << (shift - 1);
  return ((phase + round) >> shift) & ((1ULL << input_bits) - 1);
}

}  // namespace

int main(int argc, char** argv)
{
  try
  {
    ExperimentOptions opt = parse_options(argc, argv);
    validate(opt);
    rnd::seed(opt.seed);

    const auto init_start = std::chrono::high_resolution_clock::now();
    CRLWEContext cr_ctx(opt.N, 64);
    CRLWEKey cr_key = crlwe_keygen_sparse_ternary(cr_ctx, opt.h, opt.sigma);
    std::vector<uint64_t> s_mod_N = sparse_ternary_modN(opt.n, opt.lwe_h, opt.N);

    BootstrapGadgetParams boot;
    boot.L0 = opt.L0;
    boot.base_bit0 = opt.base_bit0;
    boot.L1 = opt.L1;
    boot.base_bit1 = opt.base_bit1;
    boot.L2 = opt.L2;
    boot.base_bit2 = opt.base_bit2;
    boot.rlk_length = opt.rlk_length;
    boot.rlk_base_bit = opt.rlk_base_bit;
    boot.rlk_l2_length = opt.rlk_l2_length;
    boot.rlk_l2_base_bit = opt.rlk_l2_base_bit;
    boot.atk_l1_length = opt.atk_l1_length;
    boot.atk_l1_base_bit = opt.atk_l1_base_bit;
    boot.atk_l2_length = opt.atk_l2_length;
    boot.atk_l2_base_bit = opt.atk_l2_base_bit;
    boot.atk_l3_length = opt.atk_l3_length;
    boot.atk_l3_base_bit = opt.atk_l3_base_bit;
    boot.layer1_fft_split_count = opt.layer1_fft_split_count;
    boot.layer2_fft_split_count = opt.layer2_fft_split_count;
    boot.layer3_fft_split_count = opt.layer3_fft_split_count;
    boot.use_three_layer = opt.use_three_layer;
    boot.stage0_q0_bits = opt.stage0_q0_bits;
    boot.three_layer_l1 = opt.three_layer_l1;
    boot.three_layer_l2 = opt.three_layer_l2;
    boot.three_layer_prefix_stage1 = opt.three_layer_prefix_stage1;

    AmortizedBootstrapContext ctx = amortized_bootstrap_init(
        s_mod_N, cr_key, opt.l2, boot, opt.dimred_L, opt.dimred_base_bit,
        opt.pack_L, opt.pack_base_bit, opt.lwe_sigma);
    const double init_ms = elapsed_ms_since(init_start);

    std::mt19937_64 rng(opt.seed ^ 0x9e3779b97f4a7c15ULL);
    std::uniform_int_distribution<uint64_t> distN(0, opt.N - 1);
    std::vector<uint64_t> input_phase_values(opt.n);
    for (uint64_t i = 0; i < opt.n; ++i)
      input_phase_values[i] = distN(rng);

    const std::vector<uint64_t> tv =
        build_identity_test_vector(opt.N, opt.input_bits);
    const std::vector<uint64_t> lut =
        build_identity_test_vector(1ULL << opt.input_bits, opt.input_bits);
    const std::vector<uint64_t> pos_for_msg =
        find_pos_for_lut_values(tv, ctx.logq, lut);
    const std::vector<uint64_t> exponents =
        amortized_bootstrap_expected_exponents(ctx, input_phase_values);
    const uint64_t w = nt::inv_mod(ctx.rou_2g % opt.N, opt.N);
    const uint64_t inv_g = nt::inv_mod(ctx.g % opt.N, opt.N);
    std::vector<uint64_t> blind_rotate_offsets(opt.n);
    for (uint64_t i = 0; i < opt.n; ++i)
    {
      const uint64_t msg = i & ((1ULL << opt.input_bits) - 1);
      const uint64_t row = i / ctx.m;
      const uint64_t d_row =
          nt::mul_mod(inv_g, nt::pow_mod(w, row, opt.N), opt.N);
      const uint64_t pos = pos_for_msg[msg] % opt.N;
      const uint64_t idx = nt::mul_mod(pos, d_row, opt.N);
      blind_rotate_offsets[i] = (exponents[i] + idx) % opt.N;
    }

    for (uint64_t i = 0; i < opt.n; ++i)
      blind_rotate_offsets[i] %= opt.N;

    for (int i = 0; i < opt.warmup; ++i)
    {
      amortized_bootstrap_reset_stage_timing();
      (void)amortized_bootstrap_run_full(ctx, input_phase_values,
                                         blind_rotate_offsets, tv,
                                         opt.use_exact_dimred_gadget,
                                         opt.use_exact_revtrace_gadget);
    }

    double run_ms = 0.0;
    std::array<double, 4> stage_ms_sum = {0.0, 0.0, 0.0, 0.0};
    uint64_t dfr_failures = 0;
    for (int i = 0; i < opt.iters; ++i)
    {
      amortized_bootstrap_reset_stage_timing();
      const auto run_start = std::chrono::high_resolution_clock::now();
      RLWECiphertext packed = amortized_bootstrap_run_full(
          ctx, input_phase_values, blind_rotate_offsets, tv,
          opt.use_exact_dimred_gadget, opt.use_exact_revtrace_gadget);
      run_ms += elapsed_ms_since(run_start);
      const std::vector<uint64_t> phase = rlwe_phase(packed, ctx.revtrace_key);
      for (uint64_t j = 0; j < opt.n; ++j)
      {
        const uint64_t want = j & ((1ULL << opt.input_bits) - 1);
        const uint64_t got = round_pow2_phase_to_message(phase[j], opt.input_bits);
        if (got != want)
          ++dfr_failures;
      }
      const std::array<double, 4> iter_stage_ms =
          amortized_bootstrap_stage_timing_ms();
      for (std::size_t s = 0; s < stage_ms_sum.size(); ++s)
        stage_ms_sum[s] += iter_stage_ms[s];
    }
    run_ms /= static_cast<double>(opt.iters);
    std::array<double, 4> stage_ms = stage_ms_sum;
    for (double& v : stage_ms) v /= static_cast<double>(opt.iters);
    const double amortized_ms = run_ms / static_cast<double>(opt.n);
    const double dfr =
        static_cast<double>(dfr_failures) /
        static_cast<double>(static_cast<uint64_t>(opt.iters) * opt.n);

    const char* omp = std::getenv("OMP_NUM_THREADS");
    const char* fft128_limb_plan = std::getenv("FFT128_LIMB_PLAN");

    std::cout << "backend=fft64"
              << ",compiled_simd=" << kCompiledSimd
              << ",N=" << opt.N
              << ",logq=64"
              << ",h=" << opt.h
              << ",sigma=" << opt.sigma
              << ",n=" << opt.n
              << ",l2=" << opt.l2
              << ",L0=" << opt.L0
              << ",L1=" << opt.L1
              << ",L2=" << opt.L2
              << ",base_bit0=" << opt.base_bit0
              << ",base_bit1=" << opt.base_bit1
              << ",base_bit2=" << opt.base_bit2
              << ",rlk_length=" << opt.rlk_length
              << ",rlk_base_bit=" << opt.rlk_base_bit
              << ",rlk_l2_length=" << opt.rlk_l2_length
              << ",rlk_l2_base_bit=" << opt.rlk_l2_base_bit
              << ",atk_l1_length=" << opt.atk_l1_length
              << ",atk_l1_base_bit=" << opt.atk_l1_base_bit
              << ",atk_l2_length=" << opt.atk_l2_length
              << ",atk_l2_base_bit=" << opt.atk_l2_base_bit
              << ",atk_l3_length=" << opt.atk_l3_length
              << ",atk_l3_base_bit=" << opt.atk_l3_base_bit
              << ",layer1_fft_split_count=" << opt.layer1_fft_split_count
              << ",layer2_fft_split_count=" << opt.layer2_fft_split_count
              << ",layer3_fft_split_count=" << opt.layer3_fft_split_count
              << ",use_three_layer="
              << (opt.use_three_layer ? 1 : 0)
              << ",stage0_q0_bits=" << opt.stage0_q0_bits
              << ",three_layer_l1=" << opt.three_layer_l1
              << ",three_layer_l2=" << opt.three_layer_l2
              << ",three_layer_prefix_stage1="
              << (opt.three_layer_prefix_stage1 ? 1 : 0)
              << ",dimred_L=" << opt.dimred_L
              << ",dimred_base_bit=" << opt.dimred_base_bit
              << ",pack_L=" << opt.pack_L
              << ",pack_base_bit=" << opt.pack_base_bit
              << ",lwe_h=" << opt.lwe_h
              << ",lwe_sigma=" << opt.lwe_sigma
              << ",input_bits=" << opt.input_bits
              << ",iters=" << opt.iters
              << ",warmup=" << opt.warmup
              << ",exact_dimred_gadget="
              << (opt.use_exact_dimred_gadget ? 1 : 0)
              << ",exact_revtrace_gadget="
              << (opt.use_exact_revtrace_gadget ? 1 : 0)
              << ",FFT128_LIMB_PLAN="
              << (fft128_limb_plan ? fft128_limb_plan : "")
              << ",OMP_NUM_THREADS=" << (omp ? omp : "")
              << "\n"
              << std::fixed << std::setprecision(6)
              << "init_ms=" << init_ms
              << ",stage0_ms=" << stage_ms[0]
              << ",stage1_ms=" << stage_ms[1]
              << ",stage2_ms=" << stage_ms[2]
              << ",stage3_ms=" << stage_ms[3]
              << ",run_ms=" << run_ms
              << ",amortized_ms=" << amortized_ms
              << ",dfr=" << dfr
              << "\n";
  }
  catch (const std::exception& e)
  {
    std::cerr << "main_amortized: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
