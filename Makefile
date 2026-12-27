NVCC      := /usr/local/cuda/bin/nvcc
CXX       := g++
ARCH      := -arch=sm_75
CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -pthread -I/usr/local/cuda/include
NVCCFLAGS := -O3 -std=c++17 $(ARCH) -Xcompiler "-Wall -Wextra -pthread"
LDFLAGS   := -L/usr/local/cuda/lib64 -lcudart -ldl -pthread

TARGET := hubble-mrt-gpu

all: $(TARGET)

build:
	mkdir -p build

build/stream_hst_s3.o: src/stream_hst_s3.cpp src/mrt_types.hpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/main.o: src/main.cpp src/mrt_types.hpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/hubble_mrt_gpu.o: src/hubble_mrt_gpu.cu src/mrt_types.hpp src/df64.cuh src/gpu_postproc.cuh src/brady_frt_gpu.cuh | build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(TARGET): build/stream_hst_s3.o build/main.o build/hubble_mrt_gpu.o
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDFLAGS)

clean:
	rm -rf build $(TARGET)
