#include "clipstral_cuda.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace nebula {

namespace {

#define CUDA_CHECK(call)                                                                                 \
    do {                                                                                                 \
        cudaError_t err__ = (call);                                                                      \
        if (err__ != cudaSuccess) {                                                                      \
            throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err__) + " at " +  \
                                     __FILE__ + ":" + std::to_string(__LINE__));                         \
        }                                                                                                \
    } while (0)

#define CUBLAS_CHECK(call)                                                                               \
    do {                                                                                                 \
        cublasStatus_t st__ = (call);                                                                    \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                                             \
            throw std::runtime_error(std::string("cuBLASLt error: ") + std::to_string(int(st__)) +       \
                                     " at " + __FILE__ + ":" + std::to_string(__LINE__));                \
        }                                                                                                \
    } while (0)

// ============================================================================
// Lightweight safetensors header parser (zero external JSON dependency)
// ============================================================================

struct TensorEntry {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t offsetStart = 0;
    uint64_t offsetEnd = 0;
};

class MiniJsonParser {
public:
    MiniJsonParser(const char *data, size_t len) : m_data(data), m_len(len) {}

    bool parseSafetensorsHeader(std::unordered_map<std::string, TensorEntry> &out) {
        skipWs();
        if (!consume('{'))
            return false;
        skipWs();
        if (peek() == '}') {
            ++m_pos;
            return true;
        }
        while (m_pos < m_len) {
            skipWs();
            std::string key;
            if (!parseString(key))
                return false;
            skipWs();
            if (!consume(':'))
                return false;
            skipWs();
            if (key == "__metadata__") {
                if (!skipValue())
                    return false;
            } else {
                TensorEntry entry;
                if (!parseTensorObj(entry))
                    return false;
                out.emplace(std::move(key), std::move(entry));
            }
            skipWs();
            if (consume(','))
                continue;
            if (consume('}'))
                return true;
            return false;
        }
        return false;
    }

private:
    char peek() const { return m_pos < m_len ? m_data[m_pos] : '\0'; }
    void skipWs() {
        while (m_pos < m_len && (m_data[m_pos] == ' ' || m_data[m_pos] == '\n' ||
                                 m_data[m_pos] == '\r' || m_data[m_pos] == '\t'))
            ++m_pos;
    }
    bool consume(char c) {
        if (m_pos < m_len && m_data[m_pos] == c) {
            ++m_pos;
            return true;
        }
        return false;
    }
    bool parseString(std::string &out) {
        if (!consume('"'))
            return false;
        out.clear();
        while (m_pos < m_len) {
            char c = m_data[m_pos++];
            if (c == '"')
                return true;
            if (c == '\\' && m_pos < m_len) {
                char e = m_data[m_pos++];
                if (e == '"' || e == '\\' || e == '/')
                    out.push_back(e);
                else if (e == 'n')
                    out.push_back('\n');
                else if (e == 't')
                    out.push_back('\t');
                else if (e == 'r')
                    out.push_back('\r');
                else
                    out.push_back(e);
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parseUint64(uint64_t &out) {
        skipWs();
        if (m_pos >= m_len || m_data[m_pos] < '0' || m_data[m_pos] > '9')
            return false;
        uint64_t v = 0;
        while (m_pos < m_len && m_data[m_pos] >= '0' && m_data[m_pos] <= '9') {
            v = v * 10 + uint64_t(m_data[m_pos] - '0');
            ++m_pos;
        }
        out = v;
        return true;
    }
    bool skipValue() {
        skipWs();
        char c = peek();
        if (c == '"') {
            std::string dummy;
            return parseString(dummy);
        }
        if (c == '{') {
            ++m_pos;
            skipWs();
            if (consume('}'))
                return true;
            while (m_pos < m_len) {
                skipWs();
                std::string k;
                if (!parseString(k))
                    return false;
                skipWs();
                if (!consume(':'))
                    return false;
                if (!skipValue())
                    return false;
                skipWs();
                if (consume(','))
                    continue;
                if (consume('}'))
                    return true;
                return false;
            }
            return false;
        }
        if (c == '[') {
            ++m_pos;
            skipWs();
            if (consume(']'))
                return true;
            while (m_pos < m_len) {
                if (!skipValue())
                    return false;
                skipWs();
                if (consume(','))
                    continue;
                if (consume(']'))
                    return true;
                return false;
            }
            return false;
        }
        while (m_pos < m_len && m_data[m_pos] != ',' && m_data[m_pos] != '}' &&
               m_data[m_pos] != ']' && m_data[m_pos] != ' ' && m_data[m_pos] != '\n')
            ++m_pos;
        return true;
    }
    bool parseTensorObj(TensorEntry &entry) {
        if (!consume('{'))
            return false;
        while (m_pos < m_len) {
            skipWs();
            std::string k;
            if (!parseString(k))
                return false;
            skipWs();
            if (!consume(':'))
                return false;
            skipWs();
            if (k == "dtype") {
                if (!parseString(entry.dtype))
                    return false;
            } else if (k == "shape") {
                if (!consume('['))
                    return false;
                skipWs();
                if (!consume(']')) {
                    while (m_pos < m_len) {
                        uint64_t dim = 0;
                        if (!parseUint64(dim))
                            return false;
                        entry.shape.push_back(static_cast<int64_t>(dim));
                        skipWs();
                        if (consume(','))
                            continue;
                        if (consume(']'))
                            break;
                        return false;
                    }
                }
            } else if (k == "data_offsets") {
                if (!consume('['))
                    return false;
                if (!parseUint64(entry.offsetStart))
                    return false;
                skipWs();
                if (!consume(','))
                    return false;
                if (!parseUint64(entry.offsetEnd))
                    return false;
                skipWs();
                if (!consume(']'))
                    return false;
            } else {
                if (!skipValue())
                    return false;
            }
            skipWs();
            if (consume(','))
                continue;
            if (consume('}'))
                return true;
            return false;
        }
        return false;
    }

    const char *m_data;
    size_t m_len;
    size_t m_pos = 0;
};

// ============================================================================
// Custom Fused CUDA Kernels (BF16 + FP8 E4M3)
// ============================================================================

__device__ __forceinline__ float warpReduceSum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_xor_sync(0xffffffff, val, offset);
    return val;
}

__device__ __forceinline__ float warpReduceMax(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val = fmaxf(val, __shfl_xor_sync(0xffffffff, val, offset));
    return val;
}

// Clipstral RMSNorm: normalizes in fp32, casts back to bf16, then multiplies by weight.
__global__ void rmsnorm_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                    const __nv_bfloat16 *__restrict__ w,
                                    __nv_bfloat16 *__restrict__ out,
                                    int rows, int cols, float eps) {
    int row = blockIdx.x;
    if (row >= rows)
        return;

    const __nv_bfloat16 *xr = x + static_cast<size_t>(row) * cols;
    __nv_bfloat16 *outr = out + static_cast<size_t>(row) * cols;

    float sumSq = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = __bfloat162float(xr[c]);
        sumSq += v * v;
    }
    sumSq = warpReduceSum(sumSq);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0)
        smem[wid] = sumSq;
    __syncthreads();

    int nWarps = (blockDim.x + 31) >> 5;
    float total = (threadIdx.x < nWarps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        total = warpReduceSum(total);
        if (lane == 0)
            smem[0] = rsqrtf(total / float(cols) + eps);
    }
    __syncthreads();

    float invRms = smem[0];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        // Match modeling_mistral_contrastive.py: normalize in fp32 -> cast to bf16 -> multiply weight.
        __nv_bfloat16 normBf16 = __float2bfloat16(__bfloat162float(xr[c]) * invRms);
        outr[c] = __float2bfloat16(__bfloat162float(normBf16) * __bfloat162float(w[c]));
    }
}

// PyTorch nn.LayerNorm (for TemporalAttentionBlock & temporal_encoder.norm).
__global__ void layernorm_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                      const __nv_bfloat16 *__restrict__ w,
                                      const __nv_bfloat16 *__restrict__ b,
                                      __nv_bfloat16 *__restrict__ out,
                                      int rows, int cols, float eps) {
    int row = blockIdx.x;
    if (row >= rows)
        return;

    const __nv_bfloat16 *xr = x + static_cast<size_t>(row) * cols;
    __nv_bfloat16 *outr = out + static_cast<size_t>(row) * cols;

    float sum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x)
        sum += __bfloat162float(xr[c]);
    sum = warpReduceSum(sum);

    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nWarps = (blockDim.x + 31) >> 5;
    if (lane == 0)
        smem[wid] = sum;
    __syncthreads();
    float mean = (threadIdx.x < nWarps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        mean = warpReduceSum(mean);
        if (lane == 0)
            smem[0] = mean / float(cols);
    }
    __syncthreads();
    mean = smem[0];

    float varSum = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float d = __bfloat162float(xr[c]) - mean;
        varSum += d * d;
    }
    varSum = warpReduceSum(varSum);
    if (lane == 0)
        smem[wid] = varSum;
    __syncthreads();
    float var = (threadIdx.x < nWarps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        var = warpReduceSum(var);
        if (lane == 0)
            smem[0] = rsqrtf(var / float(cols) + eps);
    }
    __syncthreads();
    float invStd = smem[0];

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float norm = (__bfloat162float(xr[c]) - mean) * invStd;
        float val = norm * __bfloat162float(w[c]) + __bfloat162float(b[c]);
        outr[c] = __float2bfloat16(val);
    }
}

__global__ void embed_lookup_bf16_kernel(const __nv_bfloat16 *__restrict__ table,
                                         const int32_t *__restrict__ ids,
                                         __nv_bfloat16 *__restrict__ out,
                                         int seqLen, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = seqLen * dim;
    if (idx >= total)
        return;
    int s = idx / dim;
    int d = idx % dim;
    int tok = ids[s];
    out[idx] = table[static_cast<size_t>(tok) * dim + d];
}

__global__ void add_residual_bf16_kernel(__nv_bfloat16 *__restrict__ x,
                                         const __nv_bfloat16 *__restrict__ delta,
                                         int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    x[i] = __float2bfloat16(__bfloat162float(x[i]) + __bfloat162float(delta[i]));
}

__global__ void add_bias_bf16_kernel(__nv_bfloat16 *__restrict__ x,
                                     const __nv_bfloat16 *__restrict__ bias,
                                     int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total)
        return;
    int c = idx % cols;
    x[idx] = __float2bfloat16(__bfloat162float(x[idx]) + __bfloat162float(bias[c]));
}

__global__ void swiglu_bf16_kernel(const __nv_bfloat16 *__restrict__ gate,
                                   const __nv_bfloat16 *__restrict__ up,
                                   __nv_bfloat16 *__restrict__ out,
                                   int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float g = __bfloat162float(gate[i]);
    float u = __bfloat162float(up[i]);
    float silu = g / (1.0f + expf(-g));
    out[i] = __float2bfloat16(silu * u);
}

__global__ void gelu_exact_bf16_kernel(__nv_bfloat16 *__restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float v = __bfloat162float(x[i]);
    float res = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    x[i] = __float2bfloat16(res);
}

// 1D RoPE (interleaved adjacent pairs) for Text Tower, operating in-place on [B, S, H, D].
__global__ void rope_1d_bf16_kernel(__nv_bfloat16 *__restrict__ q,
                                    __nv_bfloat16 *__restrict__ k,
                                    int seqLen, int nHeads, int headDim, float theta) {
    int half = headDim >> 1;
    int totalPairs = seqLen * nHeads * half;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= totalPairs)
        return;

    int j = idx % half;
    int tmp = idx / half;
    int h = tmp % nHeads;
    int s = tmp / nHeads;

    float freq = 1.0f / powf(theta, float(2 * j) / float(headDim));
    float angle = float(s) * freq;
    float c = cosf(angle);
    float sn = sinf(angle);

    int base = (s * nHeads + h) * headDim + 2 * j;
    float q0 = __bfloat162float(q[base]);
    float q1 = __bfloat162float(q[base + 1]);
    q[base]     = __float2bfloat16(q0 * c - q1 * sn);
    q[base + 1] = __float2bfloat16(q0 * sn + q1 * c);

    float k0 = __bfloat162float(k[base]);
    float k1 = __bfloat162float(k[base + 1]);
    k[base]     = __float2bfloat16(k0 * c - k1 * sn);
    k[base + 1] = __float2bfloat16(k0 * sn + k1 * c);
}

// 2D RoPE (interleaved adjacent pairs, first half=H even freqs, second half=W odd freqs)
// Operating in-place on [B, gh*gw, H, D].
__global__ void rope_2d_bf16_kernel(__nv_bfloat16 *__restrict__ q,
                                    __nv_bfloat16 *__restrict__ k,
                                    int batch, int gridH, int gridW, int nHeads, int headDim, float theta) {
    int seqLen = gridH * gridW;
    int half = headDim >> 1;
    int quarter = half >> 1;
    size_t totalPairs = static_cast<size_t>(batch) * seqLen * nHeads * half;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= totalPairs)
        return;

    int j = static_cast<int>(idx % half);
    size_t tmp = idx / half;
    int h = static_cast<int>(tmp % nHeads);
    tmp /= nHeads;
    int s = static_cast<int>(tmp % seqLen);
    int b = static_cast<int>(tmp / seqLen);

    int py = s / gridW;
    int px = s % gridW;

    float angle;
    if (j < quarter) {
        // freqs[::2] -> original index = 2 * j -> exponent = (2 * (2*j)) / headDim
        float freq = 1.0f / powf(theta, float(4 * j) / float(headDim));
        angle = float(py) * freq;
    } else {
        int jw = j - quarter;
        // freqs[1::2] -> original index = 2 * jw + 1 -> exponent = (2 * (2*jw + 1)) / headDim
        float freq = 1.0f / powf(theta, float(4 * jw + 2) / float(headDim));
        angle = float(px) * freq;
    }
    float c = cosf(angle);
    float sn = sinf(angle);

    size_t base = ((static_cast<size_t>(b) * seqLen + s) * nHeads + h) * headDim + 2 * j;
    float q0 = __bfloat162float(q[base]);
    float q1 = __bfloat162float(q[base + 1]);
    q[base]     = __float2bfloat16(q0 * c - q1 * sn);
    q[base + 1] = __float2bfloat16(q0 * sn + q1 * c);

    float k0 = __bfloat162float(k[base]);
    float k1 = __bfloat162float(k[base + 1]);
    k[base]     = __float2bfloat16(k0 * c - k1 * sn);
    k[base + 1] = __float2bfloat16(k0 * sn + k1 * c);
}

// 3D Temporal RoPE (rotate-half: first half [0..63] paired with second half [64..127])
// Operating in-place on [1, nFrames * gridH * gridW, nHeads, headDim].
__global__ void rope_3d_temporal_bf16_kernel(__nv_bfloat16 *__restrict__ q,
                                             __nv_bfloat16 *__restrict__ k,
                                             int nFrames, int gridH, int gridW,
                                             int nHeads, int headDim, float theta) {
    int nPatches = gridH * gridW;
    int seqLen = nFrames * nPatches;
    int half = headDim >> 1;
    int nH = half / 3;
    int nW = half / 3;
    int nT = half - nH - nW;

    size_t totalPairs = static_cast<size_t>(seqLen) * nHeads * half;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= totalPairs)
        return;

    int j = static_cast<int>(idx % half);
    size_t tmp = idx / half;
    int h = static_cast<int>(tmp % nHeads);
    int s = static_cast<int>(tmp / nHeads);

    int tPos = s / nPatches;
    int p = s % nPatches;
    int hPos = p / gridW;
    int wPos = p % gridW;

    float angle;
    if (j < nT) {
        angle = float(tPos) * powf(theta, -float(j) / float(nT));
    } else if (j < nT + nH) {
        angle = float(hPos) * powf(theta, -float(j - nT) / float(nH));
    } else {
        angle = float(wPos) * powf(theta, -float(j - nT - nH) / float(nW));
    }
    float c = cosf(angle);
    float sn = sinf(angle);

    size_t base = (static_cast<size_t>(s) * nHeads + h) * headDim;
    float q0 = __bfloat162float(q[base + j]);
    float q1 = __bfloat162float(q[base + j + half]);
    q[base + j]        = __float2bfloat16(q0 * c - q1 * sn);
    q[base + j + half] = __float2bfloat16(q0 * sn + q1 * c);

    float k0 = __bfloat162float(k[base + j]);
    float k1 = __bfloat162float(k[base + j + half]);
    k[base + j]        = __float2bfloat16(k0 * c - k1 * sn);
    k[base + j + half] = __float2bfloat16(k0 * sn + k1 * c);
}

// Tiled Online-Softmax FlashAttention for head_dim = 128 directly on [B, S, H, 128].
// 4 warps (128 threads) per block -> 4 query rows per block, Bc = 16 keys per shared tile.
constexpr int kAttnWarps = 4;
constexpr int kAttnBc = 16;
constexpr int kHeadDim = 128;

__global__ void flash_attn_d128_bf16_kernel(const __nv_bfloat16 *__restrict__ Q,
                                            const __nv_bfloat16 *__restrict__ K,
                                            const __nv_bfloat16 *__restrict__ V,
                                            __nv_bfloat16 *__restrict__ O,
                                            int batch, int seqLen, int nHeads, bool isCausal) {
    int bh = blockIdx.y;
    int b = bh / nHeads;
    int h = bh % nHeads;

    int wid = threadIdx.x >> 5;   // 0..3
    int lane = threadIdx.x & 31;  // 0..31
    int qRow = blockIdx.x * kAttnWarps + wid;

    const float scale = 0.08838834764831844f; // 1.0f / sqrtf(128.0f)
    const size_t strideS = static_cast<size_t>(nHeads) * kHeadDim;
    const size_t baseBH = (static_cast<size_t>(b) * seqLen * nHeads + h) * kHeadDim;

    float qReg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (qRow < seqLen) {
        const __nv_bfloat16 *qPtr = Q + baseBH + static_cast<size_t>(qRow) * strideS + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            qReg[i] = __bfloat162float(qPtr[i]) * scale;
    }

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float m_i = -1e30f;
    float l_i = 0.0f;

    __shared__ __nv_bfloat16 Ks[kAttnBc][kHeadDim];
    __shared__ __nv_bfloat16 Vs[kAttnBc][kHeadDim];

    int maxKBlock = isCausal ? min(seqLen, (blockIdx.x + 1) * kAttnWarps) : seqLen;

    for (int kStart = 0; kStart < maxKBlock; kStart += kAttnBc) {
        int tileCols = min(kAttnBc, maxKBlock - kStart);

        // Cooperatively load K and V tiles into shared memory (128 threads load 16*128 bf16 = 16 elems/thread).
        for (int elem = threadIdx.x; elem < kAttnBc * kHeadDim; elem += blockDim.x) {
            int r = elem >> 7;   // / 128
            int c = elem & 127;  // % 128
            if (r < tileCols) {
                size_t off = baseBH + static_cast<size_t>(kStart + r) * strideS + c;
                Ks[r][c] = K[off];
                Vs[r][c] = V[off];
            } else {
                Ks[r][c] = __float2bfloat16(0.0f);
                Vs[r][c] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        if (qRow < seqLen) {
            int limit = isCausal ? min(tileCols, qRow - kStart + 1) : tileCols;
            for (int j = 0; j < limit; ++j) {
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    dot += qReg[i] * __bfloat162float(Ks[j][lane * 4 + i]);
                dot = warpReduceSum(dot);

                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p = expf(dot - m_new);
                l_i = l_i * alpha + p;
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    acc[i] = acc[i] * alpha + p * __bfloat162float(Vs[j][lane * 4 + i]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (qRow < seqLen) {
        float invL = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __nv_bfloat16 *oPtr = O + baseBH + static_cast<size_t>(qRow) * strideS + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            oPtr[i] = __float2bfloat16(acc[i] * invL);
    }
}

// Convert contiguous [B, H, W, 3] RGB uint8 frames directly to normalized BF16 patches
// laid out as [B * gh * gw, 3 * 14 * 14] in CHW patch order matching Conv2d weight [1024, 3, 14, 14].
__global__ void rgb_to_patches_bf16_kernel(const uint8_t *__restrict__ rgb,
                                           __nv_bfloat16 *__restrict__ patches,
                                           int batch, int height, int width) {
    int gh = height / 14;
    int gw = width / 14;
    constexpr int patchDim = 3 * 14 * 14; // 588
    size_t total = static_cast<size_t>(batch) * gh * gw * patchDim;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;

    int pd = static_cast<int>(idx % patchDim);
    size_t pIdx = idx / patchDim;
    int px = pd % 14;
    int py = (pd / 14) % 14;
    int ch = pd / 196;

    int gx = static_cast<int>(pIdx % gw);
    size_t tmp = pIdx / gw;
    int gy = static_cast<int>(tmp % gh);
    int b = static_cast<int>(tmp / gh);

    int y = gy * 14 + py;
    int x = gx * 14 + px;
    uint8_t u = rgb[((static_cast<size_t>(b) * height + y) * width + x) * 3 + ch];

    const float mean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
    const float stdv[3] = {0.26862954f, 0.26130258f, 0.27577711f};
    float val = (float(u) / 255.0f - mean[ch]) / stdv[ch];
    patches[idx] = __float2bfloat16(val);
}

// Exact match for PatchMerger's F.unfold channel ordering: (c, kh, kw) -> c*4 + kh*2 + kw.
// x: [B, gh * gw, dim] -> out: [B, (gh/2) * (gw/2), dim * 4].
__global__ void patch_merge_unfold_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                               __nv_bfloat16 *__restrict__ out,
                                               int batch, int gh, int gw, int dim) {
    int mh = gh / 2;
    int mw = gw / 2;
    int outDim = dim * 4;
    size_t total = static_cast<size_t>(batch) * mh * mw * outDim;
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total)
        return;

    int od = static_cast<int>(idx % outDim);
    size_t tmp = idx / outDim;
    int ox = static_cast<int>(tmp % mw);
    tmp /= mw;
    int oy = static_cast<int>(tmp % mh);
    int b = static_cast<int>(tmp / mh);

    int c = od >> 2;
    int sub = od & 3;
    int kh = sub >> 1;
    int kw = sub & 1;

    int iy = oy * 2 + kh;
    int ix = ox * 2 + kw;
    size_t srcIdx = ((static_cast<size_t>(b) * gh + iy) * gw + ix) * dim + c;
    out[idx] = x[srcIdx];
}

// Amax pooling over rows: x [rows, dim] -> out [dim].
__global__ void amax_pool_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                      __nv_bfloat16 *__restrict__ out,
                                      int rows, int dim) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= dim)
        return;
    float best = -1e30f;
    for (int r = 0; r < rows; ++r) {
        float v = __bfloat162float(x[static_cast<size_t>(r) * dim + c]);
        if (v > best)
            best = v;
    }
    out[c] = __float2bfloat16(best);
}

// L2 normalize [dim] BF16 -> [dim] FP32.
__global__ void l2_norm_bf16_to_fp32_kernel(const __nv_bfloat16 *__restrict__ in,
                                            float *__restrict__ out, int dim) {
    float sumSq = 0.0f;
    for (int c = threadIdx.x; c < dim; c += blockDim.x) {
        float v = __bfloat162float(in[c]);
        sumSq += v * v;
    }
    sumSq = warpReduceSum(sumSq);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nWarps = (blockDim.x + 31) >> 5;
    if (lane == 0)
        smem[wid] = sumSq;
    __syncthreads();
    float total = (threadIdx.x < nWarps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        total = warpReduceSum(total);
        if (lane == 0)
            smem[0] = rsqrtf(fmaxf(total, 1e-12f));
    }
    __syncthreads();
    float invNorm = smem[0];
    for (int c = threadIdx.x; c < dim; c += blockDim.x)
        out[c] = __bfloat162float(in[c]) * invNorm;
}

// ============================================================================
// FP8 (E4M3) Per-Tensor Dynamic Quantization Kernels
// ============================================================================

__global__ void compute_absmax_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                           float *__restrict__ dMax, size_t n) {
    float localMax = 0.0f;
    size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
        float v = fabsf(__bfloat162float(x[i]));
        if (v > localMax)
            localMax = v;
    }
    localMax = warpReduceMax(localMax);
    __shared__ float smem[32];
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    int nWarps = (blockDim.x + 31) >> 5;
    if (lane == 0)
        smem[wid] = localMax;
    __syncthreads();
    float blockMax = (threadIdx.x < nWarps) ? smem[lane] : 0.0f;
    if (wid == 0) {
        blockMax = warpReduceMax(blockMax);
        if (lane == 0) {
            // Atomic float max via unsigned int CAS (non-negative values preserve order).
            unsigned int *addr = reinterpret_cast<unsigned int *>(dMax);
            unsigned int val = __float_as_uint(blockMax);
            unsigned int old = *addr;
            while (val > old) {
                unsigned int prev = atomicCAS(addr, old, val);
                if (prev == old)
                    break;
                old = prev;
            }
        }
    }
}

__global__ void finalize_fp8_scale_kernel(float *__restrict__ dMaxToScale) {
    float amax = *dMaxToScale;
    float scale = amax / 448.0f;
    if (scale < 1e-12f)
        scale = 1e-12f;
    *dMaxToScale = scale;
}

__global__ void quantize_bf16_to_fp8_kernel(const __nv_bfloat16 *__restrict__ in,
                                            __nv_fp8_e4m3 *__restrict__ out,
                                            const float *__restrict__ dScale,
                                            size_t n) {
    float invScale = 1.0f / (*dScale);
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float scaled = __bfloat162float(in[i]) * invScale;
    out[i] = __nv_fp8_e4m3(scaled);
}

__global__ void dequantize_fp8_to_bf16_kernel(const __nv_fp8_e4m3 *__restrict__ in,
                                              __nv_bfloat16 *__restrict__ out,
                                              const float *__restrict__ dScale,
                                              size_t n) {
    float scale = *dScale;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    out[i] = __float2bfloat16(float(in[i]) * scale);
}

// ============================================================================
// Engine Implementation
// ============================================================================

struct LinearWeight {
    const __nv_bfloat16 *bf16 = nullptr;
    const __nv_bfloat16 *bias = nullptr;
    __nv_fp8_e4m3 *fp8 = nullptr;
    float *fp8Scale = nullptr; // device pointer to 1 float
    int outFeatures = 0;
    int inFeatures = 0;
};

struct TransformerLayerWeights {
    const __nv_bfloat16 *inNorm = nullptr;
    LinearWeight qProj, kProj, vProj, oProj;
    const __nv_bfloat16 *postNorm = nullptr;
    LinearWeight gateProj, upProj, downProj;
};

struct TemporalBlockWeights {
    const __nv_bfloat16 *norm1W = nullptr, *norm1B = nullptr;
    LinearWeight qProj, kProj, vProj, outProj;
    const __nv_bfloat16 *norm2W = nullptr, *norm2B = nullptr;
    LinearWeight cFc, cProj;
};

struct ScratchBuffer {
    void *ptr = nullptr;
    size_t cap = 0;
    void ensure(size_t bytes) {
        if (bytes > cap) {
            if (ptr)
                cudaFree(ptr);
            size_t allocBytes = std::max(bytes, cap * 2);
            CUDA_CHECK(cudaMalloc(&ptr, allocBytes));
            cap = allocBytes;
        }
    }
    ~ScratchBuffer() {
        if (ptr)
            cudaFree(ptr);
    }
};

} // namespace

struct ClipstralEngine::Impl {
    // Fixed Clipstral 1.24B architecture constants (validated against loaded safetensors)
    static constexpr int kTextVocab = 131072;
    static constexpr int kTextDim = 1792;
    static constexpr int kTextHeads = 14;
    static constexpr int kTextHeadDim = 128;
    static constexpr int kTextInter = 4864;
    static constexpr int kTextLayers = 14;
    static constexpr float kTextRopeTheta = 1000000.0f;

    static constexpr int kVisDim = 1024;
    static constexpr int kVisHeads = 8;
    static constexpr int kVisHeadDim = 128;
    static constexpr int kVisInter = 4096;
    static constexpr int kVisLayers = 24;
    static constexpr float kVisRopeTheta = 10000.0f;

    static constexpr int kTempLayers = 4;
    static constexpr int kTempHeads = 8;
    static constexpr int kTempInter = 4096;
    static constexpr float kTempRopeTheta = 10000.0f;
    static constexpr float kNormEps = 1e-5f;

    std::mutex mutex;
    bool loaded = false;
    GpuInfo gpu;
    Precision precision = Precision::BF16;
    float logitScale = 2.659260036932778f;

    cudaStream_t stream = nullptr;
    cublasLtHandle_t ltHandle = nullptr;
    void *ltWorkspace = nullptr;
    static constexpr size_t kLtWorkspaceBytes = 32 * 1024 * 1024;

    // Single contiguous GPU buffer holding all BF16 weights from model.safetensors
    uint8_t *dWeightsBase = nullptr;
    size_t weightsBytes = 0;

    // Optional FP8 quantized weight pool + device scale array
    uint8_t *dFp8Base = nullptr;
    float *dFp8Scales = nullptr;
    bool fp8Ready = false;

    // Model weight handles
    const __nv_bfloat16 *textEmbed = nullptr;
    TransformerLayerWeights textLayers[kTextLayers];
    const __nv_bfloat16 *textNorm = nullptr;
    LinearWeight textProj;

    LinearWeight visPatchConv;
    const __nv_bfloat16 *visLnPre = nullptr;
    TransformerLayerWeights visLayers[kVisLayers];
    const __nv_bfloat16 *visPreMmNorm = nullptr;
    LinearWeight visPatchMerger;
    const __nv_bfloat16 *visContrastivePreNorm = nullptr;
    LinearWeight visProj;

    TemporalBlockWeights tempBlocks[kTempLayers];
    const __nv_bfloat16 *tempNormW = nullptr, *tempNormB = nullptr;

    // Reusable activation scratch buffers (zero per-call mallocs after warmup!)
    ScratchBuffer bufA, bufB, bufQ, bufK, bufV, bufAttn, bufGate, bufUp, bufRaw, bufFp8Act, bufDequant, bufIds, bufOut;
    float *dActScale = nullptr;
    bool fp8OnlyWeights = false;

    struct AlgoEntry {
        bool valid = false;
        cublasLtMatmulAlgo_t algo{};
    };
    std::unordered_map<uint64_t, AlgoEntry> algoCache;

    static uint64_t algoKey(bool fp8, int M, int N, int K) {
        return (uint64_t(fp8 ? 1 : 0) << 62) ^
               (uint64_t(M & 0xFFFFF) << 40) ^
               (uint64_t(N & 0xFFFFF) << 20) ^
               uint64_t(K & 0xFFFFF);
    }

    ~Impl() {
        release();
    }

    void release() {
        if (gpu.deviceIndex >= 0)
            cudaSetDevice(gpu.deviceIndex);
        if (dWeightsBase) { cudaFree(dWeightsBase); dWeightsBase = nullptr; }
        if (dFp8Base) { cudaFree(dFp8Base); dFp8Base = nullptr; }
        if (dFp8Scales) { cudaFree(dFp8Scales); dFp8Scales = nullptr; }
        if (dActScale) { cudaFree(dActScale); dActScale = nullptr; }
        if (ltWorkspace) { cudaFree(ltWorkspace); ltWorkspace = nullptr; }
        if (ltHandle) { cublasLtDestroy(ltHandle); ltHandle = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        algoCache.clear();
        loaded = false;
        fp8Ready = false;
    }

    // Row-major linear: Y[M, N] = X[M, K] * W[N, K]^T (+ optional bias[N])
    void linear(const __nv_bfloat16 *X, const LinearWeight &W, __nv_bfloat16 *Y, int M) {
        const int N = W.outFeatures;
        const int K = W.inFeatures;

        bool useFp8 = (precision == Precision::FP8 && fp8Ready && W.fp8 != nullptr &&
                       (M >= 16) && (M % 16 == 0) && (N % 16 == 0) && (K % 16 == 0));

        if (useFp8) {
            size_t xElems = static_cast<size_t>(M) * K;
            bufFp8Act.ensure(xElems);
            __nv_fp8_e4m3 *xFp8 = static_cast<__nv_fp8_e4m3 *>(bufFp8Act.ptr);

            CUDA_CHECK(cudaMemsetAsync(dActScale, 0, sizeof(float), stream));
            int blocks = static_cast<int>(std::min<size_t>((xElems + 255) / 256, 512));
            compute_absmax_bf16_kernel<<<blocks, 256, 0, stream>>>(X, dActScale, xElems);
            finalize_fp8_scale_kernel<<<1, 1, 0, stream>>>(dActScale);
            int qBlocks = static_cast<int>((xElems + 255) / 256);
            quantize_bf16_to_fp8_kernel<<<qBlocks, 256, 0, stream>>>(X, xFp8, dActScale, xElems);

            cublasLtMatmulDesc_t opDesc = nullptr;
            cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr, dDesc = nullptr;
            CUBLAS_CHECK(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
            cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
            int8_t fastAccum = 1;
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fastAccum, sizeof(fastAccum)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &W.fp8Scale, sizeof(W.fp8Scale)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dActScale, sizeof(dActScale)));

            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M, K));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, N, M, N));
            CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&dDesc, CUDA_R_16BF, N, M, N));

            uint64_t key = algoKey(true, M, N, K);
            auto it = algoCache.find(key);
            if (it == algoCache.end()) {
                cublasLtMatmulPreference_t pref = nullptr;
                CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
                size_t wsSize = kLtWorkspaceBytes;
                CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
                cublasLtMatmulHeuristicResult_t heur{};
                int found = 0;
                cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(ltHandle, opDesc, aDesc, bDesc, cDesc, dDesc, pref, 1, &heur, &found);
                cublasLtMatmulPreferenceDestroy(pref);
                AlgoEntry entry;
                if (hst == CUBLAS_STATUS_SUCCESS && found > 0) {
                    entry.valid = true;
                    entry.algo = heur.algo;
                }
                it = algoCache.emplace(key, entry).first;
            }

            bool ranFp8 = false;
            if (it->second.valid) {
                float alpha = 1.0f, beta = 0.0f;
                cublasStatus_t mst = cublasLtMatmul(ltHandle, opDesc, &alpha, W.fp8, aDesc, xFp8, bDesc,
                                                    &beta, Y, cDesc, Y, dDesc, &it->second.algo,
                                                    ltWorkspace, kLtWorkspaceBytes, stream);
                if (mst == CUBLAS_STATUS_SUCCESS)
                    ranFp8 = true;
            }
            cublasLtMatrixLayoutDestroy(aDesc);
            cublasLtMatrixLayoutDestroy(bDesc);
            cublasLtMatrixLayoutDestroy(cDesc);
            cublasLtMatrixLayoutDestroy(dDesc);
            cublasLtMatmulDescDestroy(opDesc);

            if (ranFp8) {
                if (W.bias) {
                    int total = M * N;
                    add_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, W.bias, M, N);
                }
                return;
            }
        }

        // Standard BF16 Tensor Core GEMM via cuBLASLt (FP32 accumulation)
        const __nv_bfloat16 *wBf16 = W.bf16;
        if (!wBf16 && W.fp8 && W.fp8Scale) {
            size_t elems = static_cast<size_t>(N) * K;
            bufDequant.ensure(elems * sizeof(__nv_bfloat16));
            __nv_bfloat16 *tmpW = static_cast<__nv_bfloat16 *>(bufDequant.ptr);
            dequantize_fp8_to_bf16_kernel<<<static_cast<int>((elems + 255) / 256), 256, 0, stream>>>(
                W.fp8, tmpW, W.fp8Scale, elems);
            wBf16 = tmpW;
        }
        cublasLtMatmulDesc_t opDesc = nullptr;
        cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));

        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_16BF, K, N, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_16BF, K, M, K));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF, N, M, N));

        uint64_t key = algoKey(false, M, N, K);
        auto it = algoCache.find(key);
        if (it == algoCache.end()) {
            cublasLtMatmulPreference_t pref = nullptr;
            CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
            size_t wsSize = kLtWorkspaceBytes;
            CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize)));
            cublasLtMatmulHeuristicResult_t heur{};
            int found = 0;
            CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(ltHandle, opDesc, aDesc, bDesc, cDesc, cDesc, pref, 1, &heur, &found));
            cublasLtMatmulPreferenceDestroy(pref);
            AlgoEntry entry;
            if (found > 0) {
                entry.valid = true;
                entry.algo = heur.algo;
            }
            it = algoCache.emplace(key, entry).first;
        }
        float alpha = 1.0f, beta = 0.0f;
        CUBLAS_CHECK(cublasLtMatmul(ltHandle, opDesc, &alpha, wBf16, aDesc, X, bDesc,
                                    &beta, Y, cDesc, Y, cDesc, it->second.valid ? &it->second.algo : nullptr,
                                    ltWorkspace, kLtWorkspaceBytes, stream));

        cublasLtMatrixLayoutDestroy(aDesc);
        cublasLtMatrixLayoutDestroy(bDesc);
        cublasLtMatrixLayoutDestroy(cDesc);
        cublasLtMatmulDescDestroy(opDesc);

        if (W.bias) {
            int total = M * N;
            add_bias_bf16_kernel<<<(total + 255) / 256, 256, 0, stream>>>(Y, W.bias, M, N);
        }
    }

    void buildFp8Weights() {
        if (!gpu.supportsFp8 || fp8Ready)
            return;
        std::vector<LinearWeight *> list;
        auto addLayer = [&](TransformerLayerWeights &L) {
            list.push_back(&L.qProj);
            list.push_back(&L.kProj);
            list.push_back(&L.vProj);
            list.push_back(&L.oProj);
            list.push_back(&L.gateProj);
            list.push_back(&L.upProj);
            list.push_back(&L.downProj);
        };
        for (int i = 0; i < kTextLayers; ++i)
            addLayer(textLayers[i]);
        for (int i = 0; i < kVisLayers; ++i)
            addLayer(visLayers[i]);
        list.push_back(&visPatchMerger);
        for (int i = 0; i < kTempLayers; ++i) {
            list.push_back(&tempBlocks[i].qProj);
            list.push_back(&tempBlocks[i].kProj);
            list.push_back(&tempBlocks[i].vProj);
            list.push_back(&tempBlocks[i].outProj);
            list.push_back(&tempBlocks[i].cFc);
            list.push_back(&tempBlocks[i].cProj);
        }

        size_t totalBytes = 0;
        for (auto *w : list) {
            size_t elems = static_cast<size_t>(w->outFeatures) * w->inFeatures;
            totalBytes = (totalBytes + 255) & ~size_t(255);
            totalBytes += elems;
        }

        CUDA_CHECK(cudaMalloc(&dFp8Base, totalBytes));
        CUDA_CHECK(cudaMalloc(&dFp8Scales, list.size() * sizeof(float)));
        CUDA_CHECK(cudaMemsetAsync(dFp8Scales, 0, list.size() * sizeof(float), stream));

        size_t off = 0;
        for (size_t idx = 0; idx < list.size(); ++idx) {
            auto *w = list[idx];
            off = (off + 255) & ~size_t(255);
            size_t elems = static_cast<size_t>(w->outFeatures) * w->inFeatures;
            w->fp8 = reinterpret_cast<__nv_fp8_e4m3 *>(dFp8Base + off);
            w->fp8Scale = dFp8Scales + idx;
            off += elems;

            int blocks = static_cast<int>(std::min<size_t>((elems + 255) / 256, 512));
            compute_absmax_bf16_kernel<<<blocks, 256, 0, stream>>>(w->bf16, w->fp8Scale, elems);
            finalize_fp8_scale_kernel<<<1, 1, 0, stream>>>(w->fp8Scale);
            int qBlocks = static_cast<int>((elems + 255) / 256);
            quantize_bf16_to_fp8_kernel<<<qBlocks, 256, 0, stream>>>(w->bf16, w->fp8, w->fp8Scale, elems);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        fp8Ready = true;
    }

    // Shared encode_patches path for both single image (B=1) and video frames (B=T).
    // Returns pointer to merged patches [B, (gh/2)*(gw/2), kVisDim] inside bufA.
    __nv_bfloat16 *encodePatchesInternal(const uint8_t *rgb, int batch, int height, int width,
                                         int &outMergedH, int &outMergedW) {
        int gh = height / kPatchSize;
        int gw = width / kPatchSize;
        int seqLen = gh * gw;
        int totalTokens = batch * seqLen;

        size_t rawBytes = static_cast<size_t>(batch) * height * width * 3;
        bufRaw.ensure(rawBytes);
        CUDA_CHECK(cudaMemcpyAsync(bufRaw.ptr, rgb, rawBytes, cudaMemcpyHostToDevice, stream));

        // Convert RGB uint8 -> normalized BF16 patches [totalTokens, 588]
        size_t patchBytes = static_cast<size_t>(totalTokens) * (3 * 14 * 14) * sizeof(__nv_bfloat16);
        bufB.ensure(patchBytes);
        {
            size_t totalElems = static_cast<size_t>(totalTokens) * 588;
            int blocks = static_cast<int>((totalElems + 255) / 256);
            rgb_to_patches_bf16_kernel<<<blocks, 256, 0, stream>>>(
                static_cast<const uint8_t *>(bufRaw.ptr),
                static_cast<__nv_bfloat16 *>(bufB.ptr),
                batch, height, width);
        }

        size_t actBytes = static_cast<size_t>(totalTokens) * kVisDim * sizeof(__nv_bfloat16);
        size_t mlpBytes = static_cast<size_t>(totalTokens) * kVisInter * sizeof(__nv_bfloat16);
        bufA.ensure(actBytes);
        bufQ.ensure(actBytes);
        bufK.ensure(actBytes);
        bufV.ensure(actBytes);
        bufAttn.ensure(actBytes);
        bufGate.ensure(mlpBytes);
        bufUp.ensure(mlpBytes);

        __nv_bfloat16 *x = static_cast<__nv_bfloat16 *>(bufA.ptr);
        __nv_bfloat16 *normed = static_cast<__nv_bfloat16 *>(bufB.ptr); // after patch_conv we reuse bufB

        // patch_conv: [totalTokens, 588] * [1024, 588]^T -> [totalTokens, 1024]
        linear(static_cast<const __nv_bfloat16 *>(bufB.ptr), visPatchConv, x, totalTokens);
        bufB.ensure(actBytes);
        normed = static_cast<__nv_bfloat16 *>(bufB.ptr);

        // ln_pre in-place via normed -> x
        rmsnorm_bf16_kernel<<<totalTokens, 256, 0, stream>>>(x, visLnPre, normed, totalTokens, kVisDim, kNormEps);
        std::swap(x, normed);

        __nv_bfloat16 *q = static_cast<__nv_bfloat16 *>(bufQ.ptr);
        __nv_bfloat16 *k = static_cast<__nv_bfloat16 *>(bufK.ptr);
        __nv_bfloat16 *v = static_cast<__nv_bfloat16 *>(bufV.ptr);
        __nv_bfloat16 *attnOut = static_cast<__nv_bfloat16 *>(bufAttn.ptr);
        __nv_bfloat16 *gate = static_cast<__nv_bfloat16 *>(bufGate.ptr);
        __nv_bfloat16 *up = static_cast<__nv_bfloat16 *>(bufUp.ptr);

        size_t ropePairs = static_cast<size_t>(batch) * seqLen * kVisHeads * (kVisHeadDim / 2);
        int ropeBlocks = static_cast<int>((ropePairs + 255) / 256);
        dim3 attnGrid((seqLen + kAttnWarps - 1) / kAttnWarps, batch * kVisHeads);
        int resBlocks = (totalTokens * kVisDim + 255) / 256;
        int mlpElems = totalTokens * kVisInter;
        int mlpBlocks = (mlpElems + 255) / 256;

        for (int l = 0; l < kVisLayers; ++l) {
            const auto &L = visLayers[l];
            rmsnorm_bf16_kernel<<<totalTokens, 256, 0, stream>>>(x, L.inNorm, normed, totalTokens, kVisDim, kNormEps);
            linear(normed, L.qProj, q, totalTokens);
            linear(normed, L.kProj, k, totalTokens);
            linear(normed, L.vProj, v, totalTokens);

            rope_2d_bf16_kernel<<<ropeBlocks, 256, 0, stream>>>(q, k, batch, gh, gw, kVisHeads, kVisHeadDim, kVisRopeTheta);
            flash_attn_d128_bf16_kernel<<<attnGrid, 128, 0, stream>>>(q, k, v, attnOut, batch, seqLen, kVisHeads, false);

            linear(attnOut, L.oProj, normed, totalTokens);
            add_residual_bf16_kernel<<<resBlocks, 256, 0, stream>>>(x, normed, totalTokens * kVisDim);

            rmsnorm_bf16_kernel<<<totalTokens, 256, 0, stream>>>(x, L.postNorm, normed, totalTokens, kVisDim, kNormEps);
            linear(normed, L.gateProj, gate, totalTokens);
            linear(normed, L.upProj, up, totalTokens);
            swiglu_bf16_kernel<<<mlpBlocks, 256, 0, stream>>>(gate, up, gate, mlpElems);
            linear(gate, L.downProj, normed, totalTokens);
            add_residual_bf16_kernel<<<resBlocks, 256, 0, stream>>>(x, normed, totalTokens * kVisDim);
        }

        // pre_mm_projector_norm
        rmsnorm_bf16_kernel<<<totalTokens, 256, 0, stream>>>(x, visPreMmNorm, normed, totalTokens, kVisDim, kNormEps);

        // patch_merger: unfold 2x2 -> [batch * mh * mw, 4096] -> merging_layer -> [batch * mh * mw, 1024]
        outMergedH = gh / kSpatialMerge;
        outMergedW = gw / kSpatialMerge;
        int mergedTokens = batch * outMergedH * outMergedW;
        size_t unfoldElems = static_cast<size_t>(mergedTokens) * (kVisDim * 4);
        bufGate.ensure(unfoldElems * sizeof(__nv_bfloat16));
        __nv_bfloat16 *unfolded = static_cast<__nv_bfloat16 *>(bufGate.ptr);
        patch_merge_unfold_bf16_kernel<<<static_cast<int>((unfoldElems + 255) / 256), 256, 0, stream>>>(
            normed, unfolded, batch, gh, gw, kVisDim);

        // Write merged output into bufA.ptr cleanly
        __nv_bfloat16 *mergedOut = static_cast<__nv_bfloat16 *>(bufA.ptr);
        linear(unfolded, visPatchMerger, mergedOut, mergedTokens);
        return mergedOut;
    }
};

ClipstralEngine::ClipstralEngine() : m_impl(std::make_unique<Impl>()) {}
ClipstralEngine::~ClipstralEngine() = default;

GpuInfo ClipstralEngine::detectBestGpu() {
    GpuInfo best;
    size_t bestFree = 0;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
        return best;

    constexpr size_t kComfortableFp8Bytes = size_t(2450) * 1024 * 1024;
    constexpr size_t kComfortableBf16Bytes = size_t(3200) * 1024 * 1024;

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess)
            continue;
        size_t freeMem = 0, totalMem = prop.totalGlobalMem;
        if (cudaSetDevice(i) == cudaSuccess)
            cudaMemGetInfo(&freeMem, &totalMem);
        bool fp8 = (prop.major > 8) || (prop.major == 8 && prop.minor >= 9);
        size_t needed = fp8 ? kComfortableFp8Bytes : kComfortableBf16Bytes;
        bool curFits = (freeMem >= needed);
        bool bestFits = (best.deviceIndex >= 0) &&
                        (bestFree >= (best.supportsFp8 ? kComfortableFp8Bytes : kComfortableBf16Bytes));

        bool better = false;
        if (best.deviceIndex < 0) {
            better = true;
        } else if (curFits != bestFits) {
            better = curFits;
        } else if (curFits) {
            if (prop.major > best.smMajor ||
                (prop.major == best.smMajor && prop.minor > best.smMinor) ||
                (prop.major == best.smMajor && prop.minor == best.smMinor && freeMem > bestFree))
                better = true;
        } else if (freeMem > bestFree) {
            better = true;
        }
        if (better) {
            best.deviceIndex = i;
            best.name = prop.name;
            best.smMajor = prop.major;
            best.smMinor = prop.minor;
            best.totalMemoryBytes = totalMem;
            best.supportsFp8 = fp8;
            bestFree = freeMem;
        }
    }
    return best;
}

int ClipstralEngine::bestCudaDeviceForMemory(size_t preferredFreeBytes) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0)
        return -1;

    int bestIdx = -1;
    int bestSm = -1;
    size_t bestFree = 0;
    bool bestFits = false;

    for (int i = 0; i < count; ++i) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, i) != cudaSuccess)
            continue;
        size_t freeMem = 0, totalMem = prop.totalGlobalMem;
        if (cudaSetDevice(i) == cudaSuccess)
            cudaMemGetInfo(&freeMem, &totalMem);
        int sm = prop.major * 10 + prop.minor;
        bool fits = (freeMem >= preferredFreeBytes);

        bool better = false;
        if (bestIdx < 0) {
            better = true;
        } else if (fits != bestFits) {
            better = fits;
        } else if (fits) {
            if (sm > bestSm || (sm == bestSm && freeMem > bestFree))
                better = true;
        } else if (freeMem > bestFree) {
            better = true;
        }

        if (better) {
            bestIdx = i;
            bestSm = sm;
            bestFree = freeMem;
            bestFits = fits;
        }
    }
    return bestIdx;
}

bool ClipstralEngine::load(const std::string &modelDir, Precision precision, std::string &errorOut) {
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    m_impl->release();

    try {
        m_impl->gpu = detectBestGpu();
        if (m_impl->gpu.deviceIndex < 0) {
            errorOut = "No CUDA GPU detected";
            return false;
        }
        CUDA_CHECK(cudaSetDevice(m_impl->gpu.deviceIndex));
        CUDA_CHECK(cudaStreamCreate(&m_impl->stream));
        CUBLAS_CHECK(cublasLtCreate(&m_impl->ltHandle));
        CUDA_CHECK(cudaMalloc(&m_impl->ltWorkspace, Impl::kLtWorkspaceBytes));
        CUDA_CHECK(cudaMalloc(&m_impl->dActScale, sizeof(float)));

        const std::string sfPath = modelDir + "/model.safetensors";
        int fd = ::open(sfPath.c_str(), O_RDONLY);
        if (fd < 0) {
            errorOut = "Could not open " + sfPath;
            return false;
        }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) {
            ::close(fd);
            errorOut = "Invalid safetensors file: " + sfPath;
            return false;
        }
        size_t fileSize = static_cast<size_t>(st.st_size);
        void *mapped = mmap(nullptr, fileSize, PROT_READ, MAP_PRIVATE, fd, 0);
        ::close(fd);
        if (mapped == MAP_FAILED) {
            errorOut = "mmap failed for " + sfPath;
            return false;
        }

        const uint8_t *bytes = static_cast<const uint8_t *>(mapped);
        uint64_t headerLen = 0;
        std::memcpy(&headerLen, bytes, sizeof(uint64_t));
        if (8 + headerLen >= fileSize) {
            munmap(mapped, fileSize);
            errorOut = "Corrupt safetensors header length";
            return false;
        }

        std::unordered_map<std::string, TensorEntry> entries;
        MiniJsonParser parser(reinterpret_cast<const char *>(bytes + 8), headerLen);
        if (!parser.parseSafetensorsHeader(entries)) {
            munmap(mapped, fileSize);
            errorOut = "Failed to parse safetensors JSON header";
            return false;
        }

        size_t payloadOffset = 8 + headerLen;

        // Read scalar logit_scale on host before unmapping.
        if (auto it = entries.find("logit_scale"); it != entries.end()) {
            std::memcpy(&m_impl->logitScale, bytes + payloadOffset + it->second.offsetStart, sizeof(float));
        }

        // Check free VRAM: if loading FP8 on a GPU with < 4.5 GB free, stream linear
        // weights straight into compact FP8 (~1.48 GB total VRAM instead of 3.6 GB!).
        size_t freeVram = 0, totalVram = 0;
        cudaMemGetInfo(&freeVram, &totalVram);
        bool compactFp8 = (precision == Precision::FP8 && m_impl->gpu.supportsFp8 &&
                           freeVram < size_t(4500) * 1024 * 1024);
        m_impl->fp8OnlyWeights = compactFp8;

        auto isFp8QuantizableLinear = [](const std::string &name) -> bool {
            if (name.size() < 7 || name.substr(name.size() - 7) != ".weight")
                return false;
            return name.find(".self_attn.") != std::string::npos ||
                   name.find(".mlp.") != std::string::npos ||
                   name.find("patch_merger.merging_layer") != std::string::npos ||
                   (name.find("temporal_encoder.blocks.") != std::string::npos &&
                    (name.find("q_proj") != std::string::npos ||
                     name.find("k_proj") != std::string::npos ||
                     name.find("v_proj") != std::string::npos ||
                     name.find("out_proj") != std::string::npos));
        };

        std::unordered_map<std::string, size_t> bf16Offsets;
        std::unordered_map<std::string, std::pair<size_t, size_t>> fp8Slots; // name -> (byteOff, scaleIdx)
        size_t totalBf16Bytes = 0;
        size_t totalFp8Bytes = 0;
        size_t fp8Count = 0;

        for (const auto &kv : entries) {
            size_t len = kv.second.offsetEnd - kv.second.offsetStart;
            if (compactFp8 && isFp8QuantizableLinear(kv.first)) {
                totalFp8Bytes = (totalFp8Bytes + 255) & ~size_t(255);
                fp8Slots[kv.first] = {totalFp8Bytes, fp8Count++};
                totalFp8Bytes += len / 2; // BF16 (2B) -> FP8 (1B)
            } else {
                totalBf16Bytes = (totalBf16Bytes + 255) & ~size_t(255);
                bf16Offsets[kv.first] = totalBf16Bytes;
                totalBf16Bytes += len;
            }
        }

        CUDA_CHECK(cudaMalloc(&m_impl->dWeightsBase, std::max<size_t>(totalBf16Bytes, 256)));
        for (const auto &kv : bf16Offsets) {
            const auto &e = entries.at(kv.first);
            size_t len = e.offsetEnd - e.offsetStart;
            CUDA_CHECK(cudaMemcpyAsync(m_impl->dWeightsBase + kv.second,
                                       bytes + payloadOffset + e.offsetStart,
                                       len, cudaMemcpyHostToDevice, m_impl->stream));
        }

        if (compactFp8 && fp8Count > 0) {
            CUDA_CHECK(cudaMalloc(&m_impl->dFp8Base, totalFp8Bytes));
            CUDA_CHECK(cudaMalloc(&m_impl->dFp8Scales, fp8Count * sizeof(float)));
            CUDA_CHECK(cudaMemsetAsync(m_impl->dFp8Scales, 0, fp8Count * sizeof(float), m_impl->stream));

            size_t maxTensorBytes = 0;
            for (const auto &kv : fp8Slots) {
                const auto &e = entries.at(kv.first);
                maxTensorBytes = std::max<size_t>(maxTensorBytes, e.offsetEnd - e.offsetStart);
            }
            __nv_bfloat16 *dStage = nullptr;
            CUDA_CHECK(cudaMalloc(&dStage, maxTensorBytes));

            for (const auto &kv : fp8Slots) {
                const auto &e = entries.at(kv.first);
                size_t len = e.offsetEnd - e.offsetStart;
                size_t elems = len / sizeof(__nv_bfloat16);
                CUDA_CHECK(cudaMemcpyAsync(dStage, bytes + payloadOffset + e.offsetStart,
                                           len, cudaMemcpyHostToDevice, m_impl->stream));
                float *dScale = m_impl->dFp8Scales + kv.second.second;
                __nv_fp8_e4m3 *dDst = reinterpret_cast<__nv_fp8_e4m3 *>(m_impl->dFp8Base + kv.second.first);
                int blocks = static_cast<int>(std::min<size_t>((elems + 255) / 256, 512));
                compute_absmax_bf16_kernel<<<blocks, 256, 0, m_impl->stream>>>(dStage, dScale, elems);
                finalize_fp8_scale_kernel<<<1, 1, 0, m_impl->stream>>>(dScale);
                quantize_bf16_to_fp8_kernel<<<static_cast<int>((elems + 255) / 256), 256, 0, m_impl->stream>>>(
                    dStage, dDst, dScale, elems);
            }
            CUDA_CHECK(cudaStreamSynchronize(m_impl->stream));
            cudaFree(dStage);
            m_impl->fp8Ready = true;
        } else {
            CUDA_CHECK(cudaStreamSynchronize(m_impl->stream));
        }
        m_impl->weightsBytes = totalBf16Bytes + totalFp8Bytes;
        munmap(mapped, fileSize);

        auto getBf16 = [&](const std::string &name) -> const __nv_bfloat16 * {
            auto it = bf16Offsets.find(name);
            if (it == bf16Offsets.end())
                throw std::runtime_error("Missing tensor in safetensors: " + name);
            return reinterpret_cast<const __nv_bfloat16 *>(m_impl->dWeightsBase + it->second);
        };
        auto bindLinear = [&](LinearWeight &lw, const std::string &prefix, int outF, int inF, bool withBias = false) {
            const std::string wName = prefix + ".weight";
            if (auto it = bf16Offsets.find(wName); it != bf16Offsets.end()) {
                lw.bf16 = reinterpret_cast<const __nv_bfloat16 *>(m_impl->dWeightsBase + it->second);
            } else if (auto fit = fp8Slots.find(wName); fit != fp8Slots.end()) {
                lw.bf16 = nullptr;
                lw.fp8 = reinterpret_cast<__nv_fp8_e4m3 *>(m_impl->dFp8Base + fit->second.first);
                lw.fp8Scale = m_impl->dFp8Scales + fit->second.second;
            } else {
                throw std::runtime_error("Missing linear weight: " + wName);
            }
            lw.bias = withBias ? getBf16(prefix + ".bias") : nullptr;
            lw.outFeatures = outF;
            lw.inFeatures = inF;
        };

        // Bind Text Tower
        m_impl->textEmbed = getBf16("text_model.embed_tokens.weight");
        for (int i = 0; i < Impl::kTextLayers; ++i) {
            std::string p = "text_model.layers." + std::to_string(i);
            auto &L = m_impl->textLayers[i];
            L.inNorm = getBf16(p + ".input_layernorm.weight");
            bindLinear(L.qProj, p + ".self_attn.q_proj", Impl::kTextDim, Impl::kTextDim);
            bindLinear(L.kProj, p + ".self_attn.k_proj", Impl::kTextDim, Impl::kTextDim);
            bindLinear(L.vProj, p + ".self_attn.v_proj", Impl::kTextDim, Impl::kTextDim);
            bindLinear(L.oProj, p + ".self_attn.o_proj", Impl::kTextDim, Impl::kTextDim);
            L.postNorm = getBf16(p + ".post_attention_layernorm.weight");
            bindLinear(L.gateProj, p + ".mlp.gate_proj", Impl::kTextInter, Impl::kTextDim);
            bindLinear(L.upProj, p + ".mlp.up_proj", Impl::kTextInter, Impl::kTextDim);
            bindLinear(L.downProj, p + ".mlp.down_proj", Impl::kTextDim, Impl::kTextInter);
        }
        m_impl->textNorm = getBf16("text_model.norm.weight");
        bindLinear(m_impl->textProj, "text_model.text_projection", kEmbedDim, Impl::kTextDim);

        // Bind Vision Tower
        bindLinear(m_impl->visPatchConv, "vision_model.patch_conv", Impl::kVisDim, 3 * 14 * 14);
        m_impl->visLnPre = getBf16("vision_model.ln_pre.weight");
        for (int i = 0; i < Impl::kVisLayers; ++i) {
            std::string p = "vision_model.layers." + std::to_string(i);
            auto &L = m_impl->visLayers[i];
            L.inNorm = getBf16(p + ".input_layernorm.weight");
            bindLinear(L.qProj, p + ".self_attn.q_proj", Impl::kVisDim, Impl::kVisDim);
            bindLinear(L.kProj, p + ".self_attn.k_proj", Impl::kVisDim, Impl::kVisDim);
            bindLinear(L.vProj, p + ".self_attn.v_proj", Impl::kVisDim, Impl::kVisDim);
            bindLinear(L.oProj, p + ".self_attn.o_proj", Impl::kVisDim, Impl::kVisDim);
            L.postNorm = getBf16(p + ".post_attention_layernorm.weight");
            bindLinear(L.gateProj, p + ".mlp.gate_proj", Impl::kVisInter, Impl::kVisDim);
            bindLinear(L.upProj, p + ".mlp.up_proj", Impl::kVisInter, Impl::kVisDim);
            bindLinear(L.downProj, p + ".mlp.down_proj", Impl::kVisDim, Impl::kVisInter);
        }
        m_impl->visPreMmNorm = getBf16("vision_model.pre_mm_projector_norm.weight");
        bindLinear(m_impl->visPatchMerger, "vision_model.patch_merger.merging_layer", Impl::kVisDim, Impl::kVisDim * 4);
        m_impl->visContrastivePreNorm = getBf16("vision_model.contrastive_pre_norm.weight");
        bindLinear(m_impl->visProj, "vision_model.visual_projection", kEmbedDim, Impl::kVisDim);

        // Bind Temporal Encoder
        for (int i = 0; i < Impl::kTempLayers; ++i) {
            std::string p = "temporal_encoder.blocks." + std::to_string(i);
            auto &B = m_impl->tempBlocks[i];
            B.norm1W = getBf16(p + ".norm1.weight");
            B.norm1B = getBf16(p + ".norm1.bias");
            bindLinear(B.qProj, p + ".q_proj", Impl::kVisDim, Impl::kVisDim, true);
            bindLinear(B.kProj, p + ".k_proj", Impl::kVisDim, Impl::kVisDim, true);
            bindLinear(B.vProj, p + ".v_proj", Impl::kVisDim, Impl::kVisDim, true);
            bindLinear(B.outProj, p + ".out_proj", Impl::kVisDim, Impl::kVisDim, true);
            B.norm2W = getBf16(p + ".norm2.weight");
            B.norm2B = getBf16(p + ".norm2.bias");
            bindLinear(B.cFc, p + ".mlp.c_fc", Impl::kTempInter, Impl::kVisDim, true);
            bindLinear(B.cProj, p + ".mlp.c_proj", Impl::kVisDim, Impl::kTempInter, true);
        }
        m_impl->tempNormW = getBf16("temporal_encoder.norm.weight");
        m_impl->tempNormB = getBf16("temporal_encoder.norm.bias");

        m_impl->precision = (precision == Precision::FP8 && m_impl->gpu.supportsFp8) ? Precision::FP8 : Precision::BF16;
        if (m_impl->gpu.supportsFp8 && precision == Precision::FP8 && !m_impl->fp8Ready) {
            m_impl->buildFp8Weights();
        }
        m_impl->loaded = true;
        return true;
    } catch (const std::exception &ex) {
        errorOut = ex.what();
        m_impl->release();
        return false;
    }
}

bool ClipstralEngine::isLoaded() const {
    return m_impl->loaded;
}

void ClipstralEngine::setPrecision(Precision precision) {
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    if (!m_impl->loaded) {
        m_impl->precision = precision;
        return;
    }
    CUDA_CHECK(cudaSetDevice(m_impl->gpu.deviceIndex));
    if (precision == Precision::FP8 && m_impl->gpu.supportsFp8) {
        m_impl->buildFp8Weights();
        m_impl->precision = Precision::FP8;
    } else {
        m_impl->precision = Precision::BF16;
    }
}

Precision ClipstralEngine::precision() const {
    return m_impl->precision;
}

GpuInfo ClipstralEngine::gpuInfo() const {
    return m_impl->gpu;
}

float ClipstralEngine::logitScaleExp() const {
    return std::exp(m_impl->logitScale);
}

std::vector<float> ClipstralEngine::encodeText(const std::vector<int32_t> &tokenIds) {
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    if (!m_impl->loaded || tokenIds.empty())
        return {};

    CUDA_CHECK(cudaSetDevice(m_impl->gpu.deviceIndex));
    const int seqLen = static_cast<int>(tokenIds.size());
    constexpr int D = Impl::kTextDim;
    constexpr int I = Impl::kTextInter;

    // Find first EOS token (id == 2) for EOS pooling.
    int eosIdx = seqLen - 1;
    for (int i = 0; i < seqLen; ++i) {
        if (tokenIds[i] == 2) {
            eosIdx = i;
            break;
        }
    }

    m_impl->bufIds.ensure(seqLen * sizeof(int32_t));
    CUDA_CHECK(cudaMemcpyAsync(m_impl->bufIds.ptr, tokenIds.data(), seqLen * sizeof(int32_t),
                               cudaMemcpyHostToDevice, m_impl->stream));

    size_t actBytes = static_cast<size_t>(seqLen) * D * sizeof(__nv_bfloat16);
    size_t mlpBytes = static_cast<size_t>(seqLen) * I * sizeof(__nv_bfloat16);
    m_impl->bufA.ensure(actBytes);
    m_impl->bufB.ensure(actBytes);
    m_impl->bufQ.ensure(actBytes);
    m_impl->bufK.ensure(actBytes);
    m_impl->bufV.ensure(actBytes);
    m_impl->bufAttn.ensure(actBytes);
    m_impl->bufGate.ensure(mlpBytes);
    m_impl->bufUp.ensure(mlpBytes);

    __nv_bfloat16 *x = static_cast<__nv_bfloat16 *>(m_impl->bufA.ptr);
    __nv_bfloat16 *normed = static_cast<__nv_bfloat16 *>(m_impl->bufB.ptr);
    __nv_bfloat16 *q = static_cast<__nv_bfloat16 *>(m_impl->bufQ.ptr);
    __nv_bfloat16 *k = static_cast<__nv_bfloat16 *>(m_impl->bufK.ptr);
    __nv_bfloat16 *v = static_cast<__nv_bfloat16 *>(m_impl->bufV.ptr);
    __nv_bfloat16 *attnOut = static_cast<__nv_bfloat16 *>(m_impl->bufAttn.ptr);
    __nv_bfloat16 *gate = static_cast<__nv_bfloat16 *>(m_impl->bufGate.ptr);
    __nv_bfloat16 *up = static_cast<__nv_bfloat16 *>(m_impl->bufUp.ptr);

    embed_lookup_bf16_kernel<<<(seqLen * D + 255) / 256, 256, 0, m_impl->stream>>>(
        m_impl->textEmbed, static_cast<const int32_t *>(m_impl->bufIds.ptr), x, seqLen, D);

    int ropePairs = seqLen * Impl::kTextHeads * (Impl::kTextHeadDim / 2);
    int ropeBlocks = (ropePairs + 255) / 256;
    dim3 attnGrid((seqLen + kAttnWarps - 1) / kAttnWarps, Impl::kTextHeads);
    int resBlocks = (seqLen * D + 255) / 256;
    int mlpElems = seqLen * I;
    int mlpBlocks = (mlpElems + 255) / 256;

    for (int l = 0; l < Impl::kTextLayers; ++l) {
        const auto &L = m_impl->textLayers[l];
        rmsnorm_bf16_kernel<<<seqLen, 256, 0, m_impl->stream>>>(x, L.inNorm, normed, seqLen, D, Impl::kNormEps);
        m_impl->linear(normed, L.qProj, q, seqLen);
        m_impl->linear(normed, L.kProj, k, seqLen);
        m_impl->linear(normed, L.vProj, v, seqLen);

        rope_1d_bf16_kernel<<<ropeBlocks, 256, 0, m_impl->stream>>>(q, k, seqLen, Impl::kTextHeads, Impl::kTextHeadDim, Impl::kTextRopeTheta);
        flash_attn_d128_bf16_kernel<<<attnGrid, 128, 0, m_impl->stream>>>(q, k, v, attnOut, 1, seqLen, Impl::kTextHeads, true);

        m_impl->linear(attnOut, L.oProj, normed, seqLen);
        add_residual_bf16_kernel<<<resBlocks, 256, 0, m_impl->stream>>>(x, normed, seqLen * D);

        rmsnorm_bf16_kernel<<<seqLen, 256, 0, m_impl->stream>>>(x, L.postNorm, normed, seqLen, D, Impl::kNormEps);
        m_impl->linear(normed, L.gateProj, gate, seqLen);
        m_impl->linear(normed, L.upProj, up, seqLen);
        swiglu_bf16_kernel<<<mlpBlocks, 256, 0, m_impl->stream>>>(gate, up, gate, mlpElems);
        m_impl->linear(gate, L.downProj, normed, seqLen);
        add_residual_bf16_kernel<<<resBlocks, 256, 0, m_impl->stream>>>(x, normed, seqLen * D);
    }

    // Final RMSNorm only needed for the EOS token row!
    rmsnorm_bf16_kernel<<<1, 256, 0, m_impl->stream>>>(x + static_cast<size_t>(eosIdx) * D, m_impl->textNorm, normed, 1, D, Impl::kNormEps);
    // Project [1, 1792] -> [1, 1024]
    m_impl->linear(normed, m_impl->textProj, attnOut, 1);

    m_impl->bufOut.ensure(kEmbedDim * sizeof(float));
    l2_norm_bf16_to_fp32_kernel<<<1, 256, 0, m_impl->stream>>>(attnOut, static_cast<float *>(m_impl->bufOut.ptr), kEmbedDim);

    std::vector<float> result(kEmbedDim);
    CUDA_CHECK(cudaMemcpyAsync(result.data(), m_impl->bufOut.ptr, kEmbedDim * sizeof(float),
                               cudaMemcpyDeviceToHost, m_impl->stream));
    CUDA_CHECK(cudaStreamSynchronize(m_impl->stream));
    return result;
}

std::vector<float> ClipstralEngine::encodeImageRgb(const uint8_t *rgb, int height, int width) {
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    if (!m_impl->loaded || !rgb || height <= 0 || width <= 0 ||
        (height % kGridUnit) != 0 || (width % kGridUnit) != 0)
        return {};

    CUDA_CHECK(cudaSetDevice(m_impl->gpu.deviceIndex));
    int mh = 0, mw = 0;
    __nv_bfloat16 *merged = m_impl->encodePatchesInternal(rgb, 1, height, width, mh, mw);
    int mergedTokens = mh * mw;

    __nv_bfloat16 *normed = static_cast<__nv_bfloat16 *>(m_impl->bufB.ptr);
    __nv_bfloat16 *pooled = static_cast<__nv_bfloat16 *>(m_impl->bufQ.ptr);
    __nv_bfloat16 *proj = static_cast<__nv_bfloat16 *>(m_impl->bufAttn.ptr);

    rmsnorm_bf16_kernel<<<mergedTokens, 256, 0, m_impl->stream>>>(merged, m_impl->visContrastivePreNorm, normed, mergedTokens, Impl::kVisDim, Impl::kNormEps);
    amax_pool_bf16_kernel<<<(Impl::kVisDim + 255) / 256, 256, 0, m_impl->stream>>>(normed, pooled, mergedTokens, Impl::kVisDim);
    m_impl->linear(pooled, m_impl->visProj, proj, 1);

    m_impl->bufOut.ensure(kEmbedDim * sizeof(float));
    l2_norm_bf16_to_fp32_kernel<<<1, 256, 0, m_impl->stream>>>(proj, static_cast<float *>(m_impl->bufOut.ptr), kEmbedDim);

    std::vector<float> result(kEmbedDim);
    CUDA_CHECK(cudaMemcpyAsync(result.data(), m_impl->bufOut.ptr, kEmbedDim * sizeof(float),
                               cudaMemcpyDeviceToHost, m_impl->stream));
    CUDA_CHECK(cudaStreamSynchronize(m_impl->stream));
    return result;
}

std::vector<float> ClipstralEngine::encodeVideoRgb(const uint8_t *framesRgb, int numFrames, int height, int width) {
    std::lock_guard<std::mutex> lock(m_impl->mutex);
    if (!m_impl->loaded || !framesRgb || numFrames <= 0 || height <= 0 || width <= 0 ||
        (height % kGridUnit) != 0 || (width % kGridUnit) != 0)
        return {};

    CUDA_CHECK(cudaSetDevice(m_impl->gpu.deviceIndex));
    int mh = 0, mw = 0;
    __nv_bfloat16 *x = m_impl->encodePatchesInternal(framesRgb, numFrames, height, width, mh, mw);
    int seqLen = numFrames * mh * mw;
    constexpr int D = Impl::kVisDim;
    constexpr int I = Impl::kTempInter;

    size_t actBytes = static_cast<size_t>(seqLen) * D * sizeof(__nv_bfloat16);
    size_t mlpBytes = static_cast<size_t>(seqLen) * I * sizeof(__nv_bfloat16);
    m_impl->bufB.ensure(actBytes);
    m_impl->bufQ.ensure(actBytes);
    m_impl->bufK.ensure(actBytes);
    m_impl->bufV.ensure(actBytes);
    m_impl->bufAttn.ensure(actBytes);
    m_impl->bufGate.ensure(mlpBytes);

    __nv_bfloat16 *normed = static_cast<__nv_bfloat16 *>(m_impl->bufB.ptr);
    __nv_bfloat16 *q = static_cast<__nv_bfloat16 *>(m_impl->bufQ.ptr);
    __nv_bfloat16 *k = static_cast<__nv_bfloat16 *>(m_impl->bufK.ptr);
    __nv_bfloat16 *v = static_cast<__nv_bfloat16 *>(m_impl->bufV.ptr);
    __nv_bfloat16 *attnOut = static_cast<__nv_bfloat16 *>(m_impl->bufAttn.ptr);
    __nv_bfloat16 *mlpBuf = static_cast<__nv_bfloat16 *>(m_impl->bufGate.ptr);

    size_t ropePairs = static_cast<size_t>(seqLen) * Impl::kTempHeads * (kHeadDim / 2);
    int ropeBlocks = static_cast<int>((ropePairs + 255) / 256);
    dim3 attnGrid((seqLen + kAttnWarps - 1) / kAttnWarps, Impl::kTempHeads);
    int resBlocks = (seqLen * D + 255) / 256;
    int mlpElems = seqLen * I;
    int mlpBlocks = (mlpElems + 255) / 256;

    for (int l = 0; l < Impl::kTempLayers; ++l) {
        const auto &B = m_impl->tempBlocks[l];
        layernorm_bf16_kernel<<<seqLen, 256, 0, m_impl->stream>>>(x, B.norm1W, B.norm1B, normed, seqLen, D, Impl::kNormEps);
        m_impl->linear(normed, B.qProj, q, seqLen);
        m_impl->linear(normed, B.kProj, k, seqLen);
        m_impl->linear(normed, B.vProj, v, seqLen);

        rope_3d_temporal_bf16_kernel<<<ropeBlocks, 256, 0, m_impl->stream>>>(
            q, k, numFrames, mh, mw, Impl::kTempHeads, kHeadDim, Impl::kTempRopeTheta);
        flash_attn_d128_bf16_kernel<<<attnGrid, 128, 0, m_impl->stream>>>(
            q, k, v, attnOut, 1, seqLen, Impl::kTempHeads, false);

        m_impl->linear(attnOut, B.outProj, normed, seqLen);
        add_residual_bf16_kernel<<<resBlocks, 256, 0, m_impl->stream>>>(x, normed, seqLen * D);

        layernorm_bf16_kernel<<<seqLen, 256, 0, m_impl->stream>>>(x, B.norm2W, B.norm2B, normed, seqLen, D, Impl::kNormEps);
        m_impl->linear(normed, B.cFc, mlpBuf, seqLen);
        gelu_exact_bf16_kernel<<<mlpBlocks, 256, 0, m_impl->stream>>>(mlpBuf, mlpElems);
        m_impl->linear(mlpBuf, B.cProj, normed, seqLen);
        add_residual_bf16_kernel<<<resBlocks, 256, 0, m_impl->stream>>>(x, normed, seqLen * D);
    }

    // temporal_encoder.norm -> contrastive_pre_norm -> amax -> visual_projection -> L2 norm
    layernorm_bf16_kernel<<<seqLen, 256, 0, m_impl->stream>>>(x, m_impl->tempNormW, m_impl->tempNormB, normed, seqLen, D, Impl::kNormEps);
    rmsnorm_bf16_kernel<<<seqLen, 256, 0, m_impl->stream>>>(normed, m_impl->visContrastivePreNorm, x, seqLen, D, Impl::kNormEps);
    amax_pool_bf16_kernel<<<(D + 255) / 256, 256, 0, m_impl->stream>>>(x, q, seqLen, D);
    m_impl->linear(q, m_impl->visProj, attnOut, 1);

    m_impl->bufOut.ensure(kEmbedDim * sizeof(float));
    l2_norm_bf16_to_fp32_kernel<<<1, 256, 0, m_impl->stream>>>(attnOut, static_cast<float *>(m_impl->bufOut.ptr), kEmbedDim);

    std::vector<float> result(kEmbedDim);
    CUDA_CHECK(cudaMemcpyAsync(result.data(), m_impl->bufOut.ptr, kEmbedDim * sizeof(float),
                               cudaMemcpyDeviceToHost, m_impl->stream));
    CUDA_CHECK(cudaStreamSynchronize(m_impl->stream));
    return result;
}

BenchmarkResult ClipstralEngine::benchmark() {
    BenchmarkResult res;
    if (!isLoaded())
        return res;

    std::vector<int32_t> ids = {1, 12840, 27754, 20478, 1302, 1294, 1278, 19475, 66851, 17144, 2};
    // 16:9 448px keep_ratio = 252x448
    constexpr int H = 252, W = 448;
    std::vector<uint8_t> img(static_cast<size_t>(H) * W * 3, 120);
    std::vector<uint8_t> vid(static_cast<size_t>(16) * H * W * 3, 120);
    for (size_t i = 0; i < img.size(); ++i)
        img[i] = static_cast<uint8_t>((i * 17) & 255);
    for (size_t i = 0; i < vid.size(); ++i)
        vid[i] = static_cast<uint8_t>((i * 31) & 255);

    // Warmup
    auto eTextCur = encodeText(ids);
    auto eImgCur = encodeImageRgb(img.data(), H, W);
    auto eVidCur = encodeVideoRgb(vid.data(), 16, H, W);

    auto measure = [](auto fn, int iters) {
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i)
            fn();
        auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    };

    res.textMs = measure([&] { encodeText(ids); }, 5);
    res.imageMs = measure([&] { encodeImageRgb(img.data(), H, W); }, 5);
    res.video16fMs = measure([&] { encodeVideoRgb(vid.data(), 16, H, W); }, 3);

    if (m_impl->gpu.supportsFp8) {
        Precision orig = precision();
        setPrecision(Precision::BF16);
        auto tBf16 = encodeText(ids);
        auto vBf16 = encodeVideoRgb(vid.data(), 16, H, W);
        setPrecision(Precision::FP8);
        auto tFp8 = encodeText(ids);
        auto vFp8 = encodeVideoRgb(vid.data(), 16, H, W);
        setPrecision(orig);

        auto dot = [](const std::vector<float> &a, const std::vector<float> &b) {
            double s = 0.0;
            for (size_t i = 0; i < a.size(); ++i)
                s += double(a[i]) * double(b[i]);
            return s;
        };
        res.bf16Fp8TextCosSim = dot(tBf16, tFp8);
        res.bf16Fp8VideoCosSim = dot(vBf16, vFp8);
    }
    return res;
}

void ClipstralEngine::computeKeepRatioSize(int srcHeight, int srcWidth, int maxSize, int &outHeight, int &outWidth) {
    if (srcHeight <= 0 || srcWidth <= 0) {
        outHeight = maxSize;
        outWidth = maxSize;
        return;
    }
    double scale = double(maxSize) / double(std::max(srcHeight, srcWidth));
    int newH = std::max<int>(static_cast<int>(std::llround(srcHeight * scale)), 1);
    int newW = std::max<int>(static_cast<int>(std::llround(srcWidth * scale)), 1);
    outHeight = ((newH - 1) / kGridUnit + 1) * kGridUnit;
    outWidth = ((newW - 1) / kGridUnit + 1) * kGridUnit;
}

} // namespace nebula
