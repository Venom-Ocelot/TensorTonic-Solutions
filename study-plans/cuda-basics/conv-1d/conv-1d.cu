#include <cuda_runtime.h>

__global__ void conv1d_kernel(const float* input, const float* kernel, float* output, int N, int kN) {
    // Write code here

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    float total = 0.0f;
    if (idx < N - kN + 1) {
        for(int i = 0; i < kN; i++) {
            float value = input[idx + i] * kernel[i];
            total += value;
        }
    }
    output[idx] = total;
    
}

extern "C" void solve(const float* input, const float* kernel, float* output, int N, int kN) {
    int outN = N - kN + 1;
    int threads = 256;
    dim3 blocks((outN + 255) / 256);
    conv1d_kernel<<<blocks, threads>>>(input, kernel, output, N, kN);
    cudaDeviceSynchronize();
}
