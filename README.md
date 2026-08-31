# MentHE

This repository serves as a proof-of-concept single-threaded implementation for:

*MentHE: Fully Homomorphic Encryption with Fast Amortized Bootstrapping* (ASIACRYPT 2026)

**Authors:** Songyu Wu, Binwu Xiang, Jiachen Zhao, Hao Jiang, Yi Deng, Kang Yang, Jiang Zhang, and Yu Yu.

It contains the core C++ implementation of NTT-based amortized bootstrapping with FFTW3 as the underlying polynomial multiplication engine. 

The code is based upon prior works along with their implementations:

- **[GPvL23, ASIACRYPT 2023]**  
  *Amortized bootstrapping revisited: simpler, asymptotically-faster, implemented*
  
  **Authors:** Antonio Guimarães, Hilder V. L. Pereira, and Barry van Leeuwen.
  
  <https://github.com/antoniocgj/Amortized-Bootstrapping>

- **[PDH+25, TCHES 2025]**  
  *Faster amortized bootstrapping using the incomplete NTT for free*
  
  **Authors:** Thales B. Paiva, Gabrielle De Micheli, Syed Mahbub Hafiz, Marcos A. Simplicio Jr., and Bahattin Yildiz.
  
  <https://github.com/thalespaiva/incomplete_ntt_amortized_bt>


## Build

Requirements:

- Linux
- C++17 compiler with `g++`
- `make`
- AVX-512 support

Memory recommendations:

- 64 GB RAM is sufficient for the $N=3329$ and $N=7681$ experiments.
- 256 GB RAM is recommended for the complete experiment suite, including $N=15361$.
- See the full version of the paper for more details on the key sizes.

The project builds against vendored FFTW sources under `third-party/fftw3`.

```bash
make -j
```

This produces:

- `main_amortized`

## Run

`main_amortized` accepts parameterized bootstrap configurations through command-line flags and prints two CSV-style lines:

- configuration fields
- timing summary fields: `init_ms`, `stage0_ms`, `stage1_ms`, `stage2_ms`, `stage3_ms` (DimRedKS + Packing), `run_ms`, `amortized_ms`, `dfr`

For the supported flags:

```bash
./main_amortized --help
```

Example:

```bash
bash scripts/run_all.sh
```

## Notes

- This code is not a production cryptographic library.
- This code is developed with the help of ChatGPT-Codex

## License

This project is licensed under the **GNU General Public License v3.0 (GPLv3)** - see the LICENSE file for details.

**Third-Party Code:**
This repository contains code from other open-source projects, which are distributed under their respective licenses:
* **FFTW3:** Used for polynomial backend. Licensed under GPLv2 or later.
* **GPvL23, PDH+25:** Licensed under the Apache License 2.0. 
