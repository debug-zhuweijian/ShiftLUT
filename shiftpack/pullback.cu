// One half warp holds the 16 channels of one pixel. The input and output use NCHW.
// Intermediate feature buffers contain only the rows required by the next block.
typedef signed char I8;
__device__ int bound(int x, int last) { return min(max(x, 0), last); }
__device__ int high(int x) { return bound(x + 32, 63) - 32; }
__device__ int avg(int x, int n) { return __float2int_rn(float(x) / float(64 * n)); }

__device__ int mix(int value, int c, const short *pw, const int *bias) {
    int total = bias[c];
    unsigned mask = 0xffffu << (threadIdx.x & 16);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int a = __shfl_sync(mask, value, i, 16) + 32;
        total += pw[(i * 64 + a) * 16 + c];
    }
    return high(value + avg(total, 16));
}

// mode 0: materialize DW; 1: direct shift into PW; 2: flat offset ablation;
// mode 3: exact pullback, rounding and PW, without an intermediate DW image.
extern "C" __global__ void block_lut(
    const float *raw, const I8 *src, I8 *dst, const short *dw, const int *db,
    const short *pw, const int *pb, const short *low, const int *lb,
    const int *route, int h, int w, int planes, int in0, int inlen,
    int out0, int rows, int first, int mode) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int p = tid >> 4, c = tid & 15;
    if (p >= planes * rows * w) return;
    int x = p % w, y = p / w % rows + out0, n = p / (w * rows);
    int dy = mode ? route[c] : 0, dx = mode ? route[16 + c] : 0;
    // The first clamp belongs to the channel shift, not to the stencil.
    int by = bound(y + dy, h - 1), bx = bound(x + dx, w - 1);
    int center = ((n * inlen + by - in0) * w + bx) * 16 + c;
    if (mode == 1) {
        dst[tid] = mix(src[center], c, pw, pb);
        return;
    }
    int sum = db[c], sum_l = first ? lb[c] : 0;
    int v = 0, l = 0;
    #pragma unroll
    for (int q = 0; q < 9; ++q) {
        int tap = route[32 + q];
        int yy = bound((mode == 2 ? y + dy : by) + q / 3 - 1, h - 1);
        int xx = bound((mode == 2 ? x + dx : bx) + q % 3 - 1, w - 1);
        int a;
        if (first) {
            int z = bound(int(raw[(n * h + yy) * w + xx]), 255);
            a = (z >> 2) - 32;
            sum_l += low[(c * 9 + tap) * 4 + (z & 3)];
            if (q == 4) l = z & 3;
        } else {
            a = src[((n * inlen + yy - in0) * w + xx) * 16 + c];
        }
        sum += dw[(c * 9 + tap) * 64 + a + 32];
        if (q == 4) v = a;
    }
    v += avg(sum, 9);
    if (first) v += bound(l + avg(sum_l, 9), 3);
    v = high(v);
    dst[tid] = mode == 0 ? v : mix(v, c, pw, pb);
}

// Rotation is a permutation of the stencil, the shift and the output phase.
// Write the result in original coordinates, including the 4x subpixel phase.
extern "C" __global__ void head_lut(
    const float *raw, const I8 *src, float *output, const short *table, const int *bias,
    const int *route, int h, int w, int planes, int base, int rows, int scale, int rot) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int count = scale * scale;
    int p = tid / count;
    if (p >= planes * rows * w) return;
    int phase = tid % count, o = scale == 1 ? 0 : route[41 + phase];
    int acc = bias[o];
    #pragma unroll
    for (int i = 0; i < 16; ++i)
        acc += table[(i * 64 + src[16 * p + i] + 32) * count + o];
    int y = p / w % rows + base, x = p % w, n = p / (w * rows);
    int idx = ((n * h + y) * scale + phase / scale) * w * scale + x * scale + phase % scale;
    int v = avg(acc, 16);
    if (scale == 4) v += src[16 * p + o];
    float b = rot ? output[idx] : (scale == 1 ? raw[idx] : 128.f);
    output[idx] = b + bound(v + 128, 255) - 128;
}
