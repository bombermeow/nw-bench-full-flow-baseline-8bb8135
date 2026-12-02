# 递推、抽取和 SDMA 适配器使用 HPCKit GCC。GEMM 的 C ABI 包装从源码构建。
HPCKIT_ROOT ?= /opt/HPCKit/25.2.1
GCC ?= $(HPCKIT_ROOT)/compiler/gcc/bin/gcc
UNIGEMM_CXX ?= /opt/sme-toolchain/bin/aarch64-unknown-linux-gnu-g++
UNIGEMM_CXXFLAGS ?=
MPICC ?= $(HPCKIT_ROOT)/hmpi/gcc/release/hmpi/bin/mpicc
export OMPI_CC := $(GCC)

KML_INCLUDE ?= $(HPCKIT_ROOT)/kml/gcc/include
KML_LIBDIR ?= $(HPCKIT_ROOT)/kml/gcc/lib/sve512/kspblas/multi
KML_LIBS := $(if $(strip $(KML_LIBDIR)),-L"$(KML_LIBDIR)") -lkspblas
CFLAGS ?= -O3 -Wall -Wextra
CXXFLAGS ?= $(CFLAGS)
SDMA_CPPFLAGS ?=
SDMA_LIBS ?= -lsdma_dk -Wl,--no-as-needed -lnuma -Wl,--as-needed
SUBD_ARCH ?= -march=armv8.2-a+sve

UNIGEMM_ROOT ?= $(CURDIR)/lib/unigemm
UNIGEMM_RUNTIME ?= $(UNIGEMM_ROOT)/libgcc_s.so.1
UNIGEMM_LIB := $(UNIGEMM_ROOT)/libunigemm_sme.so
UNIGEMM_HEADER := $(UNIGEMM_ROOT)/unigemm_sme.h
UNIGEMM_LINK := -L"$(UNIGEMM_ROOT)" -Wl,-rpath,"$(UNIGEMM_ROOT)" \
    -Wl,-rpath-link,"$(UNIGEMM_ROOT)" -Wl,-rpath-link,"$(dir $(UNIGEMM_RUNTIME))"
SOURCES := src/nw_bench.c src/full_flow.c src/full_flow_dense.c \
           src/dense_subd_columns.c src/dense_subd_redistribute.c
HEADERS := $(wildcard src/*.h)

.PHONY: all
all: build/nw_bench_kml

build/nw_bench_kml_gemv: CPPFLAGS += -DNWB_GEMV_ONLY

build/nw_bench_kml build/nw_bench_kml_gemv: $(SOURCES) $(HEADERS) build/subd_gather_rows.o \
        build/libxkl_unigemm.so build/libdense_subd_sdma_dk.so $(UNIGEMM_RUNTIME) Makefile
	"$(MPICC)" --version
	"$(MPICC)" $(CPPFLAGS) $(CFLAGS) -std=c11 -fopenmp -pthread -I"$(KML_INCLUDE)" \
		$(SOURCES) build/subd_gather_rows.o -o $@ $(KML_LIBS) $(UNIGEMM_LINK) \
		-Lbuild -Wl,-rpath,'$$ORIGIN' -lxkl_unigemm -Wl,--no-as-needed "$(UNIGEMM_RUNTIME)" \
		-Wl,--as-needed -lm -ldl

build/subd_gather_rows.o: src/subd_gather_rows.c src/subd_gather_rows.h Makefile
	mkdir -p build
	"$(GCC)" $(CFLAGS) $(SUBD_ARCH) -std=c11 -c $< -o $@

build/libxkl_unigemm.so: src/unigemm_wrap.cpp src/unigemm_wrap.h $(UNIGEMM_HEADER) \
        $(UNIGEMM_LIB) $(UNIGEMM_RUNTIME) Makefile
	mkdir -p build
	"$(UNIGEMM_CXX)" --version
	"$(UNIGEMM_CXX)" $(CXXFLAGS) $(UNIGEMM_CXXFLAGS) -std=c++17 -fPIC -shared -I"$(UNIGEMM_ROOT)" $< -o $@ \
		$(UNIGEMM_LINK) -lunigemm_sme -Wl,-z,defs

build/libdense_subd_sdma_dk.so: src/dense_subd_sdma_dk.c src/dense_subd_sdma.h Makefile
	mkdir -p build
	"$(GCC)" $(CFLAGS) $(SDMA_CPPFLAGS) -std=c11 -fPIC -fvisibility=hidden -shared $< -o $@ \
		-Wl,-z,defs $(SDMA_LIBS)
