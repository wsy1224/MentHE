#!/usr/bin/env bash
set -euo pipefail

output_csv_file="${1:-results/final_results.csv}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

mkdir -p "$(dirname "$output_csv_file")"

LWE_PROFILE_RAW="${LWE_PROFILE:-SetB}"
case "$LWE_PROFILE_RAW" in
  SetB|setb|SETB|B|b)
    LWE_PROFILE_NAME="SetB"
    lwe_h=128
    lwe_sigma=3518437208883.2
    dimred_L=10
    dimred_base_bit=2
    pack_L=10
    pack_base_bit=2
    ;;
  SetT|sett|SETT|T|t)
    LWE_PROFILE_NAME="SetT"
    lwe_h=256
    lwe_sigma=1649267441664
    dimred_L=10
    dimred_base_bit=2
    pack_L=10
    pack_base_bit=2
    ;;
  *)
    echo "Unsupported LWE_PROFILE: $LWE_PROFILE_RAW" >&2
    echo "Use LWE_PROFILE=SetB or LWE_PROFILE=SetT" >&2
    exit 1
    ;;
esac

common_lwe_args=(
  --n 1024
  --dimred_L "$dimred_L" --dimred_base_bit "$dimred_base_bit"
  --pack_L "$pack_L" --pack_base_bit "$pack_base_bit"
  --lwe_h "$lwe_h" --lwe_sigma "$lwe_sigma"
  --iters 1 --warmup 0
)

run_case() {
  local label="$1"
  shift
  echo "=== ${label} / ${LWE_PROFILE_NAME} ===" | tee -a "$output_csv_file"
  "$@" | tee -a "$output_csv_file"
}

run_case "3329 dense / rho=2" \
  env FFT64_LIMB_BITS=38 \
  ./main_amortized \
    --N 3329 --h 1664 --sigma 1.0 --l2 4 \
    --L0 4 --base_bit0 13 --L1 2 --base_bit1 12 \
    --rlk_length 4 --rlk_base_bit 13 \
    --rlk_l2_length 4 --rlk_l2_base_bit 13 \
    --atk_l1_length 4 --atk_l1_base_bit 13 \
    --atk_l2_length 1 --atk_l2_base_bit 22 \
    --atk_l3_length 1 --atk_l3_base_bit 22 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 1 --layer3_fft_split_count 0 \
    --use_three_layer 0 --stage0_q0_bits 128 \
    --three_layer_l1 3 --three_layer_l2 4 --three_layer_prefix_stage1 0 \
    --input_bits 6 \
    "${common_lwe_args[@]}"

run_case "3329 dense / rho=3" \
  env FFT64_LIMB_BITS=38 FFT128_LIMB_PLAN=36,24,24 \
  ./main_amortized \
    --N 3329 --h 1664 --sigma 1.0 --l2 3 \
    --L0 4 --base_bit0 17 --L1 3 --base_bit1 14 --L2 4 --base_bit2 6 \
    --rlk_length 4 --rlk_base_bit 17 \
    --rlk_l2_length 3 --rlk_l2_base_bit 14 \
    --atk_l1_length 4 --atk_l1_base_bit 17 \
    --atk_l2_length 3 --atk_l2_base_bit 14 \
    --atk_l3_length 2 --atk_l3_base_bit 12 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 0 --layer3_fft_split_count 1 \
    --use_three_layer 1 --stage0_q0_bits 84 \
    --three_layer_l1 3 --three_layer_l2 4 --three_layer_prefix_stage1 1 \
    --input_bits 6 \
    "${common_lwe_args[@]}"

run_case "3329 sparse / rho=2" \
  env FFT64_LIMB_BITS=38 \
  ./main_amortized \
    --N 3329 --h 100 --sigma 0.5 --l2 4 \
    --L0 3 --base_bit0 15 --L1 2 --base_bit1 12 \
    --rlk_length 3 --rlk_base_bit 16 \
    --rlk_l2_length 3 --rlk_l2_base_bit 15 \
    --atk_l1_length 3 --atk_l1_base_bit 15 \
    --atk_l2_length 1 --atk_l2_base_bit 20 \
    --atk_l3_length 1 --atk_l3_base_bit 20 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 1 --layer3_fft_split_count 0 \
    --use_three_layer 0 --stage0_q0_bits 128 \
    --three_layer_l1 3 --three_layer_l2 4 --three_layer_prefix_stage1 0 \
    --input_bits 6 \
    "${common_lwe_args[@]}"

run_case "3329 sparse / rho=3" \
  env FFT64_LIMB_BITS=38 FFT128_LIMB_PLAN=32,24,24 \
  ./main_amortized \
    --N 3329 --h 180 --sigma 0.5 --l2 3 \
    --L0 4 --base_bit0 16 --L1 3 --base_bit1 13 --L2 3 --base_bit2 7 \
    --rlk_length 4 --rlk_base_bit 16 \
    --rlk_l2_length 3 --rlk_l2_base_bit 13 \
    --atk_l1_length 4 --atk_l1_base_bit 16 \
    --atk_l2_length 3 --atk_l2_base_bit 14 \
    --atk_l3_length 3 --atk_l3_base_bit 10 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 0 --layer3_fft_split_count 1 \
    --use_three_layer 1 --stage0_q0_bits 80 \
    --three_layer_l1 3 --three_layer_l2 4 --three_layer_prefix_stage1 1 \
    --input_bits 6 \
    "${common_lwe_args[@]}"

run_case "7681 dense / rho=2" \
  env FFT64_LIMB_BITS=38 \
  ./main_amortized \
    --N 7681 --h 3840 --sigma 1.0 --l2 4 \
    --L0 4 --base_bit0 13 --L1 3 --base_bit1 9 \
    --rlk_length 4 --rlk_base_bit 13 \
    --rlk_l2_length 4 --rlk_l2_base_bit 13 \
    --atk_l1_length 4 --atk_l1_base_bit 13 \
    --atk_l2_length 2 --atk_l2_base_bit 12 \
    --atk_l3_length 2 --atk_l3_base_bit 12 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 1 --layer3_fft_split_count 0 \
    --use_three_layer 0 --stage0_q0_bits 128 \
    --three_layer_l1 3 --three_layer_l2 4 --three_layer_prefix_stage1 0 \
    --input_bits 7 \
    "${common_lwe_args[@]}"

run_case "7681 dense / rho=3" \
  env FFT64_LIMB_BITS=38 FFT128_LIMB_PLAN=28,18,18,18,18 \
  ./main_amortized \
    --N 7681 --h 3840 --sigma 1.0 --l2 2 \
    --L0 3 --base_bit0 24 --L1 3 --base_bit1 15 --L2 4 --base_bit2 6 \
    --rlk_length 3 --rlk_base_bit 24 \
    --rlk_l2_length 5 --rlk_l2_base_bit 10 \
    --atk_l1_length 3 --atk_l1_base_bit 24 \
    --atk_l2_length 3 --atk_l2_base_bit 15 \
    --atk_l3_length 2 --atk_l3_base_bit 13 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 0 --layer3_fft_split_count 1 \
    --use_three_layer 1 --stage0_q0_bits 100 \
    --three_layer_l1 3 --three_layer_l2 5 --three_layer_prefix_stage1 1 \
    --input_bits 7 \
    "${common_lwe_args[@]}"

run_case "7681 sparse / rho=2" \
  env FFT64_LIMB_BITS=38 \
  ./main_amortized \
    --N 7681 --h 40 --sigma 0.5 --l2 4 \
    --L0 3 --base_bit0 15 --L1 2 --base_bit1 11 \
    --rlk_length 3 --rlk_base_bit 16 \
    --rlk_l2_length 3 --rlk_l2_base_bit 15 \
    --atk_l1_length 3 --atk_l1_base_bit 16 \
    --atk_l2_length 2 --atk_l2_base_bit 12 \
    --atk_l3_length 2 --atk_l3_base_bit 10 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 1 --layer3_fft_split_count 0 \
    --use_three_layer 0 --stage0_q0_bits 128 \
    --three_layer_l1 3 --three_layer_l2 4 --three_layer_prefix_stage1 0 \
    --input_bits 7 \
    "${common_lwe_args[@]}"

run_case "7681 sparse / rho=3" \
  env FFT64_LIMB_BITS=38 FFT128_LIMB_PLAN=18,18,18,18,16 \
  ./main_amortized \
    --N 7681 --h 60 --sigma 0.5 --l2 2 \
    --L0 3 --base_bit0 21 --L1 3 --base_bit1 14 --L2 2 --base_bit2 10 \
    --rlk_length 3 --rlk_base_bit 21 \
    --rlk_l2_length 3 --rlk_l2_base_bit 14 \
    --atk_l1_length 3 --atk_l1_base_bit 21 \
    --atk_l2_length 3 --atk_l2_base_bit 14 \
    --atk_l3_length 2 --atk_l3_base_bit 12 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 0 --layer3_fft_split_count 1 \
    --use_three_layer 1 --stage0_q0_bits 88 \
    --three_layer_l1 3 --three_layer_l2 5 --three_layer_prefix_stage1 1 \
    --input_bits 7 \
    "${common_lwe_args[@]}"

run_case "15361 dense / rho=2" \
  env FFT64_LIMB_BITS=38 \
  ./main_amortized \
    --N 15361 --h 7680 --sigma 0.71 --l2 4 \
    --L0 4 --base_bit0 13 --L1 3 --base_bit1 9 \
    --rlk_length 4 --rlk_base_bit 13 \
    --rlk_l2_length 3 --rlk_l2_base_bit 15 \
    --atk_l1_length 4 --atk_l1_base_bit 13 \
    --atk_l2_length 2 --atk_l2_base_bit 13 \
    --atk_l3_length 2 --atk_l3_base_bit 13 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 1 --layer3_fft_split_count 0 \
    --use_three_layer 0 --stage0_q0_bits 128 \
    --three_layer_l1 3 --three_layer_l2 4 --three_layer_prefix_stage1 0 \
    --input_bits 8 \
    "${common_lwe_args[@]}"

run_case "15361 dense / rho=3" \
  env FFT64_LIMB_BITS=38 FFT128_LIMB_PLAN=22,16,16,16,15,15 \
  ./main_amortized \
    --N 15361 --h 7680 --sigma 0.71 --l2 2 \
    --L0 3 --base_bit0 25 --L1 4 --base_bit1 12 --L2 4 --base_bit2 7 \
    --rlk_length 3 --rlk_base_bit 25 \
    --rlk_l2_length 4 --rlk_l2_base_bit 12 \
    --atk_l1_length 3 --atk_l1_base_bit 25 \
    --atk_l2_length 4 --atk_l2_base_bit 12 \
    --atk_l3_length 2 --atk_l3_base_bit 13 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 0 --layer3_fft_split_count 1 \
    --use_three_layer 1 --stage0_q0_bits 100 \
    --three_layer_l1 3 --three_layer_l2 5 --three_layer_prefix_stage1 1 \
    --input_bits 8 \
    "${common_lwe_args[@]}"

run_case "15361 sparse / rho=2" \
  env FFT64_LIMB_BITS=38 \
  ./main_amortized \
    --N 15361 --h 30 --sigma 0.5 --l2 4 \
    --L0 3 --base_bit0 15 --L1 2 --base_bit1 11 \
    --rlk_length 3 --rlk_base_bit 15 \
    --rlk_l2_length 3 --rlk_l2_base_bit 15 \
    --atk_l1_length 3 --atk_l1_base_bit 15 \
    --atk_l2_length 2 --atk_l2_base_bit 12 \
    --atk_l3_length 2 --atk_l3_base_bit 10 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 1 --layer3_fft_split_count 0 \
    --use_three_layer 0 --stage0_q0_bits 128 \
    --three_layer_l1 3 --three_layer_l2 4 --three_layer_prefix_stage1 0 \
    --input_bits 8 \
    "${common_lwe_args[@]}"

run_case "15361 sparse / rho=3" \
  env FFT64_LIMB_BITS=38 FFT128_LIMB_PLAN=18,18,18,18,16 \
  ./main_amortized \
    --N 15361 --h 40 --sigma 0.5 --l2 2 \
    --L0 3 --base_bit0 21 --L1 3 --base_bit1 13 --L2 2 --base_bit2 10 \
    --rlk_length 3 --rlk_base_bit 21 \
    --rlk_l2_length 3 --rlk_l2_base_bit 14 \
    --atk_l1_length 3 --atk_l1_base_bit 21 \
    --atk_l2_length 3 --atk_l2_base_bit 14 \
    --atk_l3_length 2 --atk_l3_base_bit 12 \
    --layer1_fft_split_count 0 --layer2_fft_split_count 0 --layer3_fft_split_count 1 \
    --use_three_layer 1 --stage0_q0_bits 88 \
    --three_layer_l1 3 --three_layer_l2 5 --three_layer_prefix_stage1 1 \
    --input_bits 8 \
    "${common_lwe_args[@]}"
