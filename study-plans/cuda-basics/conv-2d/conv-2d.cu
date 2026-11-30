#include <cuda_runtime.h>

__global__ void conv2d_kernel(const float* input, const float* kernel, float* output, int H, int W, int kH, int kW) {
    // Write code here

    int col = blockDim.x * blockIdx.x + threadIdx.x;
    int row = blockDim.y * blockIdx.y + threadIdx.y;

    int outH = H - kH + 1;
    int outW = W - kW + 1;

    if (col < outW && row < outH) {

        int idx = row * outW + col;

        float accumulator = 0.0f;
        for (int i = 0; i < kH; i++) {
            for (int j = 0; j < kW; j++) {
                
                int inputCol = col + j;
                int inputRow = row + i;
                int inputIdx = inputRow * W + inputCol;

                int kernel_idx = i * kW + j;
                
                accumulator += input[inputIdx] * kernel[kernel_idx];
                
                
            }
        }
        output[idx] = accumulator;
        
        
        
    }
    


    
}

extern "C" void solve(const float* input, const float* kernel, float* output, int H, int W, int kH, int kW) {
    int outH = H - kH + 1;
    int outW = W - kW + 1;
    dim3 threads(16, 16);
    dim3 blocks((outW + 15) / 16, (outH + 15) / 16);
    conv2d_kernel<<<blocks, threads>>>(input, kernel, output, H, W, kH, kW);
    cudaDeviceSynchronize();
}
