# Edge-ViT-Gated - command-line C simulation (same code Vitis HLS csim runs).
#
#   make                         build ./vit_csim with the Vitis HLS headers
#   make XILINX_HLS=/path/to/Vitis_HLS/2022.2
#   make SHIM=1 AP_TYPES=/path/to/HLS_arbitrary_Precision_Types/include
#                                build without Vitis (open-source ap_fixed + tools/hls_shim)
#   make synth                   synthetic data in data/synth (numpy only)
#   make test                    synthetic data + dense and gated csim, fails on mismatch
#
# Run:  ./vit_csim DATA_DIR [full|gated] [NUM_FRAMES] [DEBUG_ID]

XILINX_HLS ?= /tools/Xilinx/Vitis_HLS/2022.2
CXX        ?= g++
CXXFLAGS   += -std=c++14 -O2 -w

ifeq ($(SHIM),1)
  AP_TYPES ?= ../HLS_arbitrary_Precision_Types/include
  INCLUDES  = -Itools/hls_shim -I$(AP_TYPES)
else
  INCLUDES  = -I$(XILINX_HLS)/include
endif
INCLUDES += -Iinclude

SRCS = $(wildcard src/*.cpp) testbench/vit_tb.cpp
OBJS = $(patsubst %.cpp,build/%.o,$(SRCS))

vit_csim: $(OBJS)
	$(CXX) $(OBJS) -o $@

build/%.o: %.cpp include/*.hpp testbench/*.hpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(INCLUDES) -c $< -o $@

data/synth/mb_info.txt: scripts/make_synthetic.py scripts/edgevit_io.py
	python3 scripts/make_synthetic.py data/synth --frames 6 --gop 3

synth: data/synth/mb_info.txt

test: vit_csim synth
	./vit_csim data/synth full 6
	./vit_csim data/synth gated 6

clean:
	rm -rf build vit_csim

.PHONY: synth test clean
