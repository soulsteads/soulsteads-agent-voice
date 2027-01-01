// GGML Q4_K, one warp per output channel. The input and result stay on
// xn's CUDA stream. Each block contains 256 weights in their GGUF layout.
#include <cuda_fp16.h>

struct Block {
    __half scale, minimum;
    unsigned char meta[12];
    unsigned char quants[128];
};
static_assert(sizeof(Block) == 144, "invalid Q4_K layout");

// Each group of 32 has a 6-bit scale and a 6-bit minimum. Groups 4..7
// borrow the top two bits of the corresponding fields for groups 0..3.
__device__ inline float weight(const Block &b, int group, int q) {
    const auto *s = b.meta;
    const int scale = group < 4 ? s[group] & 63
        : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
    const int minimum = group < 4 ? s[group + 4] & 63
        : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
    return __half2float(b.scale) * (scale * q) - __half2float(b.minimum) * minimum;
}

// Decode a weight once for up to four prompt rows. Single-frame decoding
// uses a separate specialization with no unused accumulators.
template<int Rows>
__device__ inline void project(const float *x, const Block *w, float *y,
                               unsigned m, unsigned n, unsigned k) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned col = blockIdx.x * 4 + threadIdx.x / 32;
    if (col >= n) return;
    const unsigned row = blockIdx.y * Rows;
    float sum[Rows] = {};
    for (unsigned i = 0; i < k / 256; ++i) {
        const Block &b = w[col * (k / 256) + i];
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            const int q = b.quants[pair * 32 + lane];
            const float lo = weight(b, 2 * pair, q & 15);
            const float hi = weight(b, 2 * pair + 1, q >> 4);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                if (row + r < m) {
                    const unsigned j = (row + r) * k + i * 256 + pair * 64 + lane;
                    sum[r] += lo * x[j] + hi * x[j + 32];
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (row + r < m) {
            for (int offset = 16; offset; offset /= 2)
                sum[r] += __shfl_down_sync(0xffffffff, sum[r], offset);
            if (lane == 0) y[(row + r) * n + col] = sum[r];
        }
    }
}

extern "C" __global__ void q4k(const float *x, const Block *w, float *y,
                               unsigned m, unsigned n, unsigned k) {
    if (m == 1) project<1>(x, w, y, m, n, k);
    else project<4>(x, w, y, m, n, k);
}
