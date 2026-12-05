// Check that real CUDA work executes before reserving a GLIM run directory.
#include <cuda_runtime.h>
#include <cstdio>

#define CUDA_CHECK(call) do { \
  cudaError_t err = (call); \
  if (err != cudaSuccess) { \
    std::fprintf(stderr, "CUDA probe failed: %s: %s\n", #call, cudaGetErrorString(err)); \
    return 1; \
  } \
} while (false)

__global__ void probe_kernel(int* output) { *output = 42; }

int main() {
  int count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&count));
  if (count < 1) { std::fprintf(stderr, "CUDA probe failed: no CUDA device\n"); return 1; }
  CUDA_CHECK(cudaSetDevice(0));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
  int* device = nullptr;
  CUDA_CHECK(cudaMalloc(&device, sizeof(int)));
  probe_kernel<<<1, 1>>>(device);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
  int value = 0;
  CUDA_CHECK(cudaMemcpy(&value, device, sizeof(int), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(device));
  if (value != 42) { std::fprintf(stderr, "CUDA probe returned the wrong result\n"); return 1; }
  std::printf("G1_GLIM_CUDA_PROBE device=%s capability=%d.%d kernel=ok\n", prop.name, prop.major, prop.minor);
  return 0;
}
