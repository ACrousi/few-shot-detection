#include <cuda_runtime.h>

// Bilinear RGB -> RGBA using the byte pitches supplied by NvBufSurface.
__global__ void rgb_rgba_resize(const unsigned char* input, int width, int height, int pitch,
                                unsigned char* output, int out_width, int out_height, int out_pitch) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= out_width * out_height) return;
    int x = index % out_width, y = index / out_width;
    float fx = (x + .5f) * width / out_width - .5f;
    float fy = (y + .5f) * height / out_height - .5f;
    fx = fminf(fmaxf(fx, 0), width - 1);
    fy = fminf(fmaxf(fy, 0), height - 1);
    int x0 = floorf(fx), y0 = floorf(fy);
    int x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1);
    // Eleven fractional bits per axis keep the weighted sum within int32.
    int ax = __float2int_rn((fx - x0) * 2048);
    int ay = __float2int_rn((fy - y0) * 2048);
    const auto* top = input + y0 * pitch;
    const auto* bottom = input + y1 * pitch;
    auto* dst = output + y * out_pitch + x * 4;
    for (int c = 0; c < 3; ++c) {
        int a = top[x0 * 3 + c] * (2048 - ax) + top[x1 * 3 + c] * ax;
        int b = bottom[x0 * 3 + c] * (2048 - ax) + bottom[x1 * 3 + c] * ax;
        dst[c] = (a * (2048 - ay) + b * ay + (1 << 21)) >> 22;
    }
    dst[3] = 255;
}

extern "C" int resize_rgb_rgba(const void* input, int width, int height, int pitch,
                               void* output, int out_width, int out_height, int out_pitch) {
    int total = out_width * out_height;
    rgb_rgba_resize<<<(total + 255) / 256, 256>>>(
        static_cast<const unsigned char*>(input), width, height, pitch,
        static_cast<unsigned char*>(output), out_width, out_height, out_pitch);
    return cudaGetLastError() == cudaSuccess && cudaStreamSynchronize(nullptr) == cudaSuccess ? 0 : -1;
}
