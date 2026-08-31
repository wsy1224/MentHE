CXX := g++ -std=c++17
ARCH_FLAGS ?= -march=native
CXXFLAGS := -Wall -Wextra -Wno-unused-parameter -O3 $(ARCH_FLAGS)
FFTW_MAKE_JOBS ?= $(shell nproc)

FFTW_SRC := ./third-party/fftw3
FFTW_BUILD := $(FFTW_SRC)/build-local
FFTW_ROOT := $(FFTW_BUILD)/install
INCLUDE_FLAGS := -I./include -I$(FFTW_ROOT)/include
LIB_FLAGS := -L$(FFTW_ROOT)/lib -lfftw3 -lm
FFTW_CONFIGURE_FLAGS := --prefix=$$(pwd)/install --enable-static --disable-shared \
                        --disable-threads --disable-openmp --enable-sse2 \
                        --enable-avx --enable-avx2 --enable-avx512

BACKEND_SRC := \
      src/backend/pow2_arith.cpp \
      src/backend/gadget_decompose.cpp \
      src/backend/random.cpp \
      src/backend/number_theory.cpp \
      src/backend/incomplete_ntt.cpp \
      src/backend/fft_poly.cpp \
      src/backend/poly_backend.cpp \
      src/backend/poly_ops.cpp \
      src/backend/crlwe_fft_backend.cpp

FRONTEND_SRC := \
      src/frontend/lwe.cpp \
      src/frontend/rlwe.cpp \
      src/frontend/crlwe_shape.cpp \
      src/frontend/crlwe.cpp

KEYGEN_SRC := \
      src/keygen/crlev_keygen.cpp \
      src/keygen/crgsw_bsk_keygen.cpp \
      src/keygen/crlwe_switchkey_keygen.cpp

KEYSWITCH_SRC := \
      src/keyswitch/lwe_keyswitch.cpp \
      src/keyswitch/dimred_keyswitch.cpp \
      src/keyswitch/crlwe_keyswitch.cpp

REVTRACE_SRC := \
      src/revtrace/revtrace.cpp

BOOTSTRAP_SRC := \
      src/bootstrap/amortized_bootstrap.cpp

SRC := $(BACKEND_SRC) $(FRONTEND_SRC) $(KEYGEN_SRC) $(KEYSWITCH_SRC) \
       $(REVTRACE_SRC) $(BOOTSTRAP_SRC)

all: main_amortized

main_amortized: main_amortized.cpp $(SRC) $(FFTW_ROOT)/lib/libfftw3.a
	$(CXX) $(CXXFLAGS) -o $@ $^ $(INCLUDE_FLAGS) $(LIB_FLAGS)

fftw3: $(FFTW_ROOT)/lib/libfftw3.a

$(FFTW_ROOT)/lib/libfftw3.a:
	mkdir -p $(FFTW_BUILD)
	cd $(FFTW_BUILD) && bash ../configure $(FFTW_CONFIGURE_FLAGS)
	$(MAKE) -C $(FFTW_BUILD) -j$(FFTW_MAKE_JOBS) MAKEINFO=:
	$(MAKE) -C $(FFTW_BUILD) install MAKEINFO=:

fftw3-clean:
	rm -rf $(FFTW_BUILD)

clean:
	rm -f main_amortized

.PHONY: all clean fftw3 fftw3-clean
