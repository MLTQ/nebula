#include "umap_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_map>

namespace nebula {

namespace {

// GPU kernel computing pairwise cosine distance (1 - dot) for unit-normalized embeddings.
__global__ void cosine_dist_matrix_kernel(const float *__restrict__ E,
                                          float *__restrict__ D,
                                          int n, int dim) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n)
        return;
    if (i == j) {
        D[static_cast<size_t>(i) * n + j] = 0.0f;
        return;
    }
    const float *ei = E + static_cast<size_t>(i) * dim;
    const float *ej = E + static_cast<size_t>(j) * dim;
    float dot = 0.0f;
    for (int d = 0; d < dim; ++d)
        dot += ei[d] * ej[d];
    float dist = 1.0f - dot;
    if (dist < 0.0f)
        dist = 0.0f;
    D[static_cast<size_t>(i) * n + j] = dist;
}

// One GPU thread per edge applies attractive force + negative-sampled repulsive forces in 3D.
__global__ void umap_sgd_epoch_kernel(float *__restrict__ coords,
                                      const int *__restrict__ head,
                                      const int *__restrict__ tail,
                                      const float *__restrict__ weights,
                                      int nEdges, int nItems,
                                      float a, float b, float alpha,
                                      int negRate, uint32_t epochSeed) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nEdges)
        return;

    uint32_t state = epochSeed ^ (static_cast<uint32_t>(e) * 747796405u + 2891336453u);
    auto nextFloat = [&]() -> float {
        state = state * 747796405u + 2891336453u;
        uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        word = (word >> 22u) ^ word;
        return float(word & 0xFFFFFFu) / float(0x1000000u);
    };
    auto nextInt = [&](int bound) -> int {
        state = state * 747796405u + 2891336453u;
        uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        word = (word >> 22u) ^ word;
        return static_cast<int>(word % static_cast<uint32_t>(bound));
    };

    if (nextFloat() > weights[e])
        return;

    int i = head[e];
    int j = tail[e];

    float xi = coords[i * 3 + 0], yi = coords[i * 3 + 1], zi = coords[i * 3 + 2];
    float xj = coords[j * 3 + 0], yj = coords[j * 3 + 1], zj = coords[j * 3 + 2];

    float dx = xi - xj, dy = yi - yj, dz = zi - zj;
    float distSq = dx * dx + dy * dy + dz * dz + 1e-6f;
    float gradCoeff = -2.0f * a * b * powf(distSq, b - 1.0f) / (1.0f + a * powf(distSq, b));

    auto clip = [](float g) { return fmaxf(-4.0f, fminf(4.0f, g)); };
    float gx = clip(gradCoeff * dx) * alpha;
    float gy = clip(gradCoeff * dy) * alpha;
    float gz = clip(gradCoeff * dz) * alpha;

    atomicAdd(&coords[i * 3 + 0], gx);
    atomicAdd(&coords[i * 3 + 1], gy);
    atomicAdd(&coords[i * 3 + 2], gz);
    atomicAdd(&coords[j * 3 + 0], -gx);
    atomicAdd(&coords[j * 3 + 1], -gy);
    atomicAdd(&coords[j * 3 + 2], -gz);

    for (int s = 0; s < negRate; ++s) {
        int k = nextInt(nItems);
        if (k == i)
            continue;
        float xk = coords[k * 3 + 0], yk = coords[k * 3 + 1], zk = coords[k * 3 + 2];
        float rx = xi - xk, ry = yi - yk, rz = zi - zk;
        float rDistSq = rx * rx + ry * ry + rz * rz + 1e-6f;
        float repCoeff = 2.0f * b / ((0.001f + rDistSq) * (1.0f + a * powf(rDistSq, b)));
        float rgx = clip(repCoeff * rx) * alpha;
        float rgy = clip(repCoeff * ry) * alpha;
        float rgz = clip(repCoeff * rz) * alpha;
        atomicAdd(&coords[i * 3 + 0], rgx);
        atomicAdd(&coords[i * 3 + 1], rgy);
        atomicAdd(&coords[i * 3 + 2], rgz);
    }
}

// Deterministic PCA projection into top `nComp` components via power iteration.
void computePcaSubspace(const std::vector<float> &emb, int n, int dim, int nComp,
                        std::vector<float> &projOut) {
    projOut.assign(static_cast<size_t>(n) * nComp, 0.0f);
    if (n <= 1 || nComp <= 0)
        return;

    std::vector<float> mean(dim, 0.0f);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < dim; ++d)
            mean[d] += emb[static_cast<size_t>(i) * dim + d];
    for (int d = 0; d < dim; ++d)
        mean[d] /= float(n);

    std::vector<float> centered(static_cast<size_t>(n) * dim);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < dim; ++d)
            centered[static_cast<size_t>(i) * dim + d] = emb[static_cast<size_t>(i) * dim + d] - mean[d];

    std::vector<std::vector<float>> basis;
    std::mt19937 rng(1337);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int comp = 0; comp < nComp; ++comp) {
        std::vector<float> v(dim);
        for (int d = 0; d < dim; ++d)
            v[d] = nd(rng);

        auto orthogonalize = [&](std::vector<float> &vec) {
            for (const auto &b : basis) {
                double dot = 0.0;
                for (int d = 0; d < dim; ++d)
                    dot += double(vec[d]) * double(b[d]);
                for (int d = 0; d < dim; ++d)
                    vec[d] -= float(dot) * b[d];
            }
            double norm = 0.0;
            for (int d = 0; d < dim; ++d)
                norm += double(vec[d]) * double(vec[d]);
            norm = std::sqrt(std::max(norm, 1e-12));
            for (int d = 0; d < dim; ++d)
                vec[d] /= float(norm);
        };

        orthogonalize(v);
        std::vector<float> proj(n), nextV(dim);
        for (int it = 0; it < 22; ++it) {
            for (int i = 0; i < n; ++i) {
                double s = 0.0;
                const float *row = &centered[static_cast<size_t>(i) * dim];
                for (int d = 0; d < dim; ++d)
                    s += double(row[d]) * double(v[d]);
                proj[i] = float(s);
            }
            std::fill(nextV.begin(), nextV.end(), 0.0f);
            for (int i = 0; i < n; ++i) {
                float p = proj[i];
                const float *row = &centered[static_cast<size_t>(i) * dim];
                for (int d = 0; d < dim; ++d)
                    nextV[d] += p * row[d];
            }
            orthogonalize(nextV);
            v.swap(nextV);
        }

        basis.push_back(v);
        for (int i = 0; i < n; ++i) {
            double s = 0.0;
            const float *row = &centered[static_cast<size_t>(i) * dim];
            for (int d = 0; d < dim; ++d)
                s += double(row[d]) * double(v[d]);
            projOut[static_cast<size_t>(i) * nComp + comp] = float(s);
        }
    }
}

void initPca3D(const std::vector<float> &emb, int n, int dim, std::vector<float> &coordsOut) {
    computePcaSubspace(emb, n, dim, 3, coordsOut);
    double sumSq = 0.0;
    for (float c : coordsOut)
        sumSq += double(c) * double(c);
    double rms = std::sqrt(sumSq / std::max<size_t>(coordsOut.size(), 1));
    if (rms > 1e-6) {
        float scale = float(1.5 / rms);
        for (float &c : coordsOut)
            c *= scale;
    }
}

int selectUmapCudaDevice(size_t requiredBytes) {
    int devCount = 0;
    if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0)
        return -1;
    int bestDev = -1;
    size_t bestFree = 0;
    for (int d = 0; d < devCount; ++d) {
        if (cudaSetDevice(d) != cudaSuccess)
            continue;
        size_t freeB = 0, totalB = 0;
        if (cudaMemGetInfo(&freeB, &totalB) != cudaSuccess)
            continue;
        if (freeB >= requiredBytes && freeB > bestFree) {
            bestFree = freeB;
            bestDev = d;
        }
    }
    if (bestDev >= 0) {
        if (cudaSetDevice(bestDev) != cudaSuccess)
            return -1;
    }
    return bestDev;
}

void computePairwiseCosineDist(const std::vector<float> &emb, int n, int dim, std::vector<float> &distOut) {
    distOut.resize(static_cast<size_t>(n) * n);

    size_t eBytes = static_cast<size_t>(n) * dim * sizeof(float);
    size_t dBytes = static_cast<size_t>(n) * n * sizeof(float);
    if (n >= 16 && selectUmapCudaDevice(eBytes + dBytes + (size_t(32) << 20)) >= 0) {
        float *dE = nullptr, *dD = nullptr;
        bool ok = false;
        if (cudaMalloc(&dE, eBytes) == cudaSuccess && cudaMalloc(&dD, dBytes) == cudaSuccess) {
            if (cudaMemcpy(dE, emb.data(), eBytes, cudaMemcpyHostToDevice) == cudaSuccess) {
                dim3 block(16, 16);
                dim3 grid((n + 15) / 16, (n + 15) / 16);
                cosine_dist_matrix_kernel<<<grid, block>>>(dE, dD, n, dim);
                if (cudaGetLastError() == cudaSuccess &&
                    cudaDeviceSynchronize() == cudaSuccess &&
                    cudaMemcpy(distOut.data(), dD, dBytes, cudaMemcpyDeviceToHost) == cudaSuccess) {
                    ok = true;
                }
            }
        }
        if (dE) cudaFree(dE);
        if (dD) cudaFree(dD);
        if (ok)
            return;
        cudaGetLastError(); // clear sticky error before CPU fallback
    }

    for (int i = 0; i < n; ++i) {
        distOut[static_cast<size_t>(i) * n + i] = 0.0f;
        const float *ei = &emb[static_cast<size_t>(i) * dim];
        for (int j = i + 1; j < n; ++j) {
            const float *ej = &emb[static_cast<size_t>(j) * dim];
            float dot = 0.0f;
            for (int d = 0; d < dim; ++d)
                dot += ei[d] * ej[d];
            float dist = std::max(0.0f, 1.0f - dot);
            distOut[static_cast<size_t>(i) * n + j] = dist;
            distOut[static_cast<size_t>(j) * n + i] = dist;
        }
    }
}

} // namespace

std::vector<std::array<float, 3>> computeUmap3D(const std::vector<float> &embeddingsFlat,
                                                int nItems, int dim,
                                                const UmapParams &params) {
    std::vector<std::array<float, 3>> result(static_cast<size_t>(std::max(nItems, 0)), {0.0f, 0.0f, 0.0f});
    if (nItems <= 0 || dim <= 0 || static_cast<int>(embeddingsFlat.size()) < nItems * dim)
        return result;
    if (nItems == 1)
        return result;
    if (nItems == 2) {
        result[0] = {-0.5f, 0.0f, 0.0f};
        result[1] = {0.5f, 0.0f, 0.0f};
        return result;
    }

    std::vector<float> coords;
    initPca3D(embeddingsFlat, nItems, dim, coords);

    if (nItems <= 4) {
        float maxAbs = 1e-6f;
        for (float v : coords)
            maxAbs = std::max(maxAbs, std::fabs(v));
        for (int i = 0; i < nItems; ++i)
            result[i] = {coords[i * 3 + 0] / maxAbs * 0.8f,
                         coords[i * 3 + 1] / maxAbs * 0.8f,
                         coords[i * 3 + 2] / maxAbs * 0.8f};
        return result;
    }

    std::vector<float> distMat;
    computePairwiseCosineDist(embeddingsFlat, nItems, dim, distMat);

    const int k = std::clamp(params.nNeighbors, 2, nItems - 1);
    const float targetLogK = std::log2(float(k));

    std::unordered_map<uint64_t, float> directedP;
    directedP.reserve(static_cast<size_t>(nItems) * k * 2);
    auto edgeKey = [](int u, int v) -> uint64_t {
        return (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(v);
    };

    std::vector<std::pair<float, int>> neighbors(nItems - 1);
    for (int i = 0; i < nItems; ++i) {
        int idx = 0;
        for (int j = 0; j < nItems; ++j) {
            if (j == i) continue;
            neighbors[idx++] = {distMat[static_cast<size_t>(i) * nItems + j], j};
        }
        std::nth_element(neighbors.begin(), neighbors.begin() + k, neighbors.end());
        std::sort(neighbors.begin(), neighbors.begin() + k);

        float rho = neighbors[0].first;
        float lo = 1e-5f, hi = 100.0f, sigma = 1.0f;
        for (int iter = 0; iter < 32; ++iter) {
            sigma = 0.5f * (lo + hi);
            float sum = 0.0f;
            for (int r = 0; r < k; ++r) {
                float d = neighbors[r].first - rho;
                sum += (d <= 0.0f) ? 1.0f : std::exp(-d / sigma);
            }
            if (sum > targetLogK) hi = sigma;
            else lo = sigma;
        }
        for (int r = 0; r < k; ++r) {
            float d = neighbors[r].first - rho;
            float p = (d <= 0.0f) ? 1.0f : std::exp(-d / std::max(sigma, 1e-5f));
            directedP[edgeKey(i, neighbors[r].second)] = p;
        }
    }

    std::vector<int> head, tail;
    std::vector<float> weights;
    head.reserve(directedP.size());
    tail.reserve(directedP.size());
    weights.reserve(directedP.size());

    for (const auto &kv : directedP) {
        int i = static_cast<int>(kv.first >> 32);
        int j = static_cast<int>(kv.first & 0xFFFFFFFFu);
        if (i < j) {
            float pij = kv.second;
            auto itRev = directedP.find(edgeKey(j, i));
            float pji = (itRev != directedP.end()) ? itRev->second : 0.0f;
            float w = pij + pji - pij * pji;
            if (w > 1e-4f) {
                head.push_back(i);
                tail.push_back(j);
                weights.push_back(w);
            }
        } else if (directedP.find(edgeKey(j, i)) == directedP.end()) {
            float w = kv.second;
            if (w > 1e-4f) {
                head.push_back(j);
                tail.push_back(i);
                weights.push_back(w);
            }
        }
    }

    const float a = 1.57694346f;
    const float b = 0.89506088f;
    const int nEdges = static_cast<int>(head.size());

    bool ranOnGpu = false;
    const size_t gpuNeed = coords.size() * sizeof(float) +
                           static_cast<size_t>(nEdges) * (2 * sizeof(int) + sizeof(float)) +
                           (size_t(32) << 20);
    if (nEdges > 0 && selectUmapCudaDevice(gpuNeed) >= 0) {
        float *dCoords = nullptr, *dWeights = nullptr;
        int *dHead = nullptr, *dTail = nullptr;
        if (cudaMalloc(&dCoords, coords.size() * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&dHead, nEdges * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&dTail, nEdges * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&dWeights, nEdges * sizeof(float)) == cudaSuccess) {
            bool ok = (cudaMemcpy(dCoords, coords.data(), coords.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(dHead, head.data(), nEdges * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(dTail, tail.data(), nEdges * sizeof(int), cudaMemcpyHostToDevice) == cudaSuccess &&
                       cudaMemcpy(dWeights, weights.data(), nEdges * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);

            if (ok) {
                int blocks = (nEdges + 255) / 256;
                for (int epoch = 0; epoch < params.epochs; ++epoch) {
                    float alpha = 1.0f * (1.0f - float(epoch) / float(params.epochs));
                    uint32_t seed = params.seed + static_cast<uint32_t>(epoch) * 1664525u + 1013904223u;
                    umap_sgd_epoch_kernel<<<blocks, 256>>>(dCoords, dHead, dTail, dWeights,
                                                           nEdges, nItems, a, b, alpha,
                                                           params.negativeSampleRate, seed);
                }
                if (cudaGetLastError() == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess) {
                    std::vector<float> gpuCoords(coords.size());
                    if (cudaMemcpy(gpuCoords.data(), dCoords, gpuCoords.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess) {
                        coords.swap(gpuCoords);
                        ranOnGpu = true;
                    }
                }
            }
        }
        if (dCoords) cudaFree(dCoords);
        if (dHead) cudaFree(dHead);
        if (dTail) cudaFree(dTail);
        if (dWeights) cudaFree(dWeights);
        if (!ranOnGpu)
            cudaGetLastError(); // clear sticky error before CPU fallback
    }

    if (!ranOnGpu && nEdges > 0) {
        std::mt19937 rng(params.seed);
        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
        std::uniform_int_distribution<int> ui(0, nItems - 1);
        auto clip = [](float g) { return std::max(-4.0f, std::min(4.0f, g)); };

        for (int epoch = 0; epoch < params.epochs; ++epoch) {
            float alpha = 1.0f * (1.0f - float(epoch) / float(params.epochs));
            for (int e = 0; e < nEdges; ++e) {
                if (uf(rng) > weights[e]) continue;
                int i = head[e], j = tail[e];
                float dx = coords[i * 3 + 0] - coords[j * 3 + 0];
                float dy = coords[i * 3 + 1] - coords[j * 3 + 1];
                float dz = coords[i * 3 + 2] - coords[j * 3 + 2];
                float distSq = dx * dx + dy * dy + dz * dz + 1e-6f;
                float gc = -2.0f * a * b * std::pow(distSq, b - 1.0f) / (1.0f + a * std::pow(distSq, b));
                float gx = clip(gc * dx) * alpha;
                float gy = clip(gc * dy) * alpha;
                float gz = clip(gc * dz) * alpha;
                coords[i * 3 + 0] += gx; coords[i * 3 + 1] += gy; coords[i * 3 + 2] += gz;
                coords[j * 3 + 0] -= gx; coords[j * 3 + 1] -= gy; coords[j * 3 + 2] -= gz;

                for (int s = 0; s < params.negativeSampleRate; ++s) {
                    int kIdx = ui(rng);
                    if (kIdx == i) continue;
                    float rx = coords[i * 3 + 0] - coords[kIdx * 3 + 0];
                    float ry = coords[i * 3 + 1] - coords[kIdx * 3 + 1];
                    float rz = coords[i * 3 + 2] - coords[kIdx * 3 + 2];
                    float rdSq = rx * rx + ry * ry + rz * rz + 1e-6f;
                    float rc = 2.0f * b / ((0.001f + rdSq) * (1.0f + a * std::pow(rdSq, b)));
                    coords[i * 3 + 0] += clip(rc * rx) * alpha;
                    coords[i * 3 + 1] += clip(rc * ry) * alpha;
                    coords[i * 3 + 2] += clip(rc * rz) * alpha;
                }
            }
        }
    }

    float mean[3] = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < nItems; ++i) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(coords[i * 3 + c]))
                coords[i * 3 + c] = 0.0f;
            mean[c] += coords[i * 3 + c];
        }
    }
    for (int c = 0; c < 3; ++c)
        mean[c] /= float(nItems);

    float maxAbs = 1e-5f;
    for (int i = 0; i < nItems; ++i)
        for (int c = 0; c < 3; ++c)
            maxAbs = std::max(maxAbs, std::fabs(coords[i * 3 + c] - mean[c]));

    for (int i = 0; i < nItems; ++i) {
        result[i] = {
            (coords[i * 3 + 0] - mean[0]) / maxAbs * 0.92f,
            (coords[i * 3 + 1] - mean[1]) / maxAbs * 0.92f,
            (coords[i * 3 + 2] - mean[2]) / maxAbs * 0.92f,
        };
    }
    return result;
}

std::array<float, 3> projectIntoUmap3D(const std::vector<float> &sectionEmbed,
                                       const std::vector<float> &parentEmbed,
                                       const std::array<float, 3> &parentPos3D,
                                       const std::vector<float> &refEmbeddingsFlat,
                                       const std::vector<std::array<float, 3>> &refCoords3D,
                                       int nRef, int dim, int sectionIndex, int totalSections) {
    if (sectionEmbed.size() != static_cast<size_t>(dim) || nRef <= 0)
        return parentPos3D;

    auto dot = [&](const float *a, const float *b) {
        float s = 0.0f;
        for (int d = 0; d < dim; ++d)
            s += a[d] * b[d];
        return s;
    };

    // Softmax-weighted k-NN barycentric projection into the 3D UMAP manifold
    const int k = std::min(5, nRef);
    std::vector<std::pair<float, int>> sims(nRef);
    for (int i = 0; i < nRef; ++i)
        sims[i] = {dot(sectionEmbed.data(), &refEmbeddingsFlat[static_cast<size_t>(i) * dim]), i};
    std::partial_sort(sims.begin(), sims.begin() + k, sims.end(),
                      [](const auto &a, const auto &b) { return a.first > b.first; });

    float maxSim = sims[0].first;
    float wSum = 0.0f;
    std::array<float, 3> bary = {0.0f, 0.0f, 0.0f};
    const float temp = 0.08f; // sharp attraction to semantically matching regions in 3D space
    for (int r = 0; r < k; ++r) {
        float w = std::exp((sims[r].first - maxSim) / temp);
        wSum += w;
        int idx = sims[r].second;
        bary[0] += w * refCoords3D[idx][0];
        bary[1] += w * refCoords3D[idx][1];
        bary[2] += w * refCoords3D[idx][2];
    }
    if (wSum > 1e-8f) {
        bary[0] /= wSum;
        bary[1] /= wSum;
        bary[2] /= wSum;
    } else {
        bary = parentPos3D;
    }

    // Add a smooth deterministic 4th-dimension (time) spiral micro-offset around the
    // semantic anchor so even visually static scenes unfurl into a clear, pickable 4D snake!
    float tNorm = (totalSections > 1) ? (float(sectionIndex) / float(totalSections - 1) - 0.5f) : 0.0f;
    float drift = (parentEmbed.size() == static_cast<size_t>(dim))
        ? std::clamp(1.0f - dot(sectionEmbed.data(), parentEmbed.data()), 0.0f, 1.0f)
        : 0.25f;

    float angle = tNorm * 3.8f;
    float spiralR = 0.14f + 0.12f * drift;
    std::array<float, 3> out = {
        bary[0] * 0.72f + parentPos3D[0] * 0.28f + std::cos(angle) * spiralR,
        bary[1] * 0.72f + parentPos3D[1] * 0.28f + tNorm * 0.42f,
        bary[2] * 0.72f + parentPos3D[2] * 0.28f + std::sin(angle) * spiralR,
    };
    for (int c = 0; c < 3; ++c)
        out[c] = std::clamp(out[c], -1.15f, 1.15f);
    return out;
}

// ============================================================================
// Diagonal-Covariance Gaussian Mixture Model (EM) + Akaike Information Criterion
// ============================================================================

ClusterResult clusterEmbeddingsGmmAic(const std::vector<float> &embeddingsFlat,
                                      int nItems, int dim, int requestedK) {
    ClusterResult best;
    if (nItems <= 0 || dim <= 0 || static_cast<int>(embeddingsFlat.size()) < nItems * dim)
        return best;
    if (nItems == 1) {
        best.assignments = {0};
        best.responsibilities = {1.0f};
        best.numClusters = 1;
        best.centroids.emplace_back(embeddingsFlat.begin(), embeddingsFlat.begin() + dim);
        return best;
    }

    // Project into the top 3 PCA dimensions (matching the 3D manifold) and fit
    // per-component isotropic Gaussians N(mu_k, sigma_k^2 I) via EM, selecting K by
    // exact Akaike Information Criterion: AIC(K) = 2 * p(K) - 2 * logLik(K),
    // where p(K) = K * (subDim + 2) - 1 (mean, variance, mixing weight per component).
    const int subDim = std::clamp(std::min(dim, 3), 1, std::min(dim, nItems - 1));
    std::vector<float> X;
    computePcaSubspace(embeddingsFlat, nItems, dim, subDim, X);

    // Normalize subspace scale to unit RMS per dimension for well-scaled log-likelihoods
    double totalVar = 0.0;
    for (float v : X)
        totalVar += double(v) * double(v);
    double invScale = 1.0 / std::sqrt(std::max(totalVar / double(X.size()), 1e-8));
    for (float &v : X)
        v = static_cast<float>(v * invScale);

    constexpr double kTwoPi = 6.28318530717958647692;
    constexpr double kVarFloor = 0.02;

    struct GmmFit {
        int K = 1;
        double logLik = -1e30;
        double aic = 1e30;
        std::vector<int> assignments;
        std::vector<float> responsibilities;
    };

    auto fitSingleK = [&](int K, uint32_t seed) -> GmmFit {
        GmmFit fit;
        fit.K = K;
        fit.assignments.assign(nItems, 0);
        fit.responsibilities.assign(nItems, 1.0f);

        std::vector<double> weights(K, 1.0 / K);
        std::vector<std::vector<double>> mu(K, std::vector<double>(subDim, 0.0));
        std::vector<double> var(K, 0.5);

        // K-Means++ initialization in PCA subspace
        std::mt19937 rng(seed);
        int first = static_cast<int>(rng() % static_cast<uint32_t>(nItems));
        for (int d = 0; d < subDim; ++d)
            mu[0][d] = X[static_cast<size_t>(first) * subDim + d];

        std::vector<double> minD2(nItems, 1e30);
        for (int c = 1; c < K; ++c) {
            double total = 0.0;
            for (int i = 0; i < nItems; ++i) {
                double d2 = 0.0;
                for (int d = 0; d < subDim; ++d) {
                    double diff = X[static_cast<size_t>(i) * subDim + d] - mu[c - 1][d];
                    d2 += diff * diff;
                }
                if (d2 < minD2[i]) minD2[i] = d2;
                total += minD2[i];
            }
            int picked = c % nItems;
            if (total > 1e-12) {
                std::uniform_real_distribution<double> u(0.0, total);
                double r = u(rng), acc = 0.0;
                for (int i = 0; i < nItems; ++i) {
                    acc += minD2[i];
                    if (acc >= r) { picked = i; break; }
                }
            }
            for (int d = 0; d < subDim; ++d)
                mu[c][d] = X[static_cast<size_t>(picked) * subDim + d];
        }

        // EM iterations
        std::vector<std::vector<double>> gamma(nItems, std::vector<double>(K, 1.0 / K));
        double prevLL = -1e30;

        for (int iter = 0; iter < 60; ++iter) {
            double ll = 0.0;
            for (int i = 0; i < nItems; ++i) {
                const float *xi = &X[static_cast<size_t>(i) * subDim];
                double maxLogP = -1e30;
                std::vector<double> logP(K);
                for (int k = 0; k < K; ++k) {
                    double v = std::max(var[k], kVarFloor);
                    double sq = 0.0;
                    for (int d = 0; d < subDim; ++d) {
                        double diff = double(xi[d]) - mu[k][d];
                        sq += diff * diff;
                    }
                    double lp = std::log(std::max(weights[k], 1e-8)) -
                                0.5 * (double(subDim) * std::log(kTwoPi * v) + sq / v);
                    logP[k] = lp;
                    if (lp > maxLogP) maxLogP = lp;
                }
                double sumExp = 0.0;
                for (int k = 0; k < K; ++k)
                    sumExp += std::exp(logP[k] - maxLogP);
                double logDenom = maxLogP + std::log(std::max(sumExp, 1e-30));
                ll += logDenom;
                for (int k = 0; k < K; ++k)
                    gamma[i][k] = std::exp(logP[k] - logDenom);
            }

            fit.logLik = ll;
            if (iter > 2 && std::fabs(ll - prevLL) < 1e-4)
                break;
            prevLL = ll;

            for (int k = 0; k < K; ++k) {
                double nk = 0.0;
                for (int i = 0; i < nItems; ++i)
                    nk += gamma[i][k];
                if (nk < 1e-4) {
                    weights[k] = 1e-4;
                    continue;
                }
                weights[k] = nk / double(nItems);
                for (int d = 0; d < subDim; ++d) {
                    double m = 0.0;
                    for (int i = 0; i < nItems; ++i)
                        m += gamma[i][k] * X[static_cast<size_t>(i) * subDim + d];
                    mu[k][d] = m / nk;
                }
                double vSum = 0.0;
                for (int i = 0; i < nItems; ++i) {
                    double sq = 0.0;
                    for (int d = 0; d < subDim; ++d) {
                        double diff = X[static_cast<size_t>(i) * subDim + d] - mu[k][d];
                        sq += diff * diff;
                    }
                    vSum += gamma[i][k] * sq;
                }
                var[k] = std::max(vSum / (nk * double(subDim)), kVarFloor);
            }
        }

        for (int i = 0; i < nItems; ++i) {
            int bestC = 0;
            double bestG = -1.0;
            for (int k = 0; k < K; ++k) {
                if (gamma[i][k] > bestG) {
                    bestG = gamma[i][k];
                    bestC = k;
                }
            }
            fit.assignments[i] = bestC;
            fit.responsibilities[i] = static_cast<float>(bestG);
        }

        // Textbook Akaike Information Criterion: AIC = 2 * p - 2 * logLik
        const double p = double(K * (subDim + 2) - 1);
        fit.aic = 2.0 * p - 2.0 * fit.logLik;
        return fit;
    };

    auto bestFitForK = [&](int K) -> GmmFit {
        GmmFit bestK;
        const int restarts = (K == 1) ? 1 : 4;
        for (int r = 0; r < restarts; ++r) {
            GmmFit cand = fitSingleK(K, 1009u + uint32_t(K) * 97u + uint32_t(r) * 7919u);
            if (cand.logLik > bestK.logLik)
                bestK = std::move(cand);
        }
        return bestK;
    };

    GmmFit chosen;
    if (requestedK > 0) {
        int K = std::clamp(requestedK, 1, nItems);
        chosen = bestFitForK(K);
        best.aicByK = {chosen.aic};
    } else {
        int maxK = std::min(std::max(2, int(std::sqrt(double(nItems)) + 2.0)), std::min(10, std::max(1, nItems / 2)));
        chosen.aic = std::numeric_limits<double>::infinity();
        for (int K = 1; K <= maxK; ++K) {
            GmmFit cand = bestFitForK(K);
            best.aicByK.push_back(cand.aic);
            if (cand.aic < chosen.aic)
                chosen = std::move(cand);
        }
    }

    // Compact any empty components so cluster IDs are contiguous 0..numClusters-1
    std::vector<int> remap(chosen.K, -1);
    int nextId = 0;
    for (int i = 0; i < nItems; ++i) {
        int c = chosen.assignments[i];
        if (remap[c] < 0)
            remap[c] = nextId++;
        chosen.assignments[i] = remap[c];
    }

    best.numClusters = nextId;
    best.assignments = std::move(chosen.assignments);
    best.responsibilities = std::move(chosen.responsibilities);
    best.bestAic = chosen.aic;
    best.logLikelihood = chosen.logLik;

    // Compute unit-normalized cluster centroids in the original 1024-dim space
    best.centroids.assign(best.numClusters, std::vector<float>(dim, 0.0f));
    std::vector<int> counts(best.numClusters, 0);
    for (int i = 0; i < nItems; ++i) {
        int c = best.assignments[i];
        counts[c]++;
        const float *e = &embeddingsFlat[static_cast<size_t>(i) * dim];
        for (int d = 0; d < dim; ++d)
            best.centroids[c][d] += e[d];
    }
    for (int c = 0; c < best.numClusters; ++c) {
        if (counts[c] == 0) continue;
        double norm = 0.0;
        for (int d = 0; d < dim; ++d)
            norm += double(best.centroids[c][d]) * double(best.centroids[c][d]);
        norm = std::sqrt(std::max(norm, 1e-12));
        for (int d = 0; d < dim; ++d)
            best.centroids[c][d] /= float(norm);
    }
    return best;
}

} // namespace nebula
