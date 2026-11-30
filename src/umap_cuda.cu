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

// One GPU thread per edge applies attractive force + negative-sampled repulsive forces
// in 3D using atomicAdd (standard parallel Hogwild UMAP SGD).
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

    // Fast stateless PRNG (PCG-style hash)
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

    // Sample edge probabilistically by its fuzzy membership weight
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

    // Negative sampling repulsion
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

// Deterministic 3D PCA initialization via power iteration on centered data.
void initPca3D(const std::vector<float> &emb, int n, int dim, std::vector<float> &coordsOut) {
    coordsOut.assign(static_cast<size_t>(n) * 3, 0.0f);
    if (n <= 1)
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

    for (int comp = 0; comp < 3; ++comp) {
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
        for (int it = 0; it < 20; ++it) {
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
            coordsOut[static_cast<size_t>(i) * 3 + comp] = float(s);
        }
    }

    // Scale initial coordinates to std ~ 1.5 for stable UMAP SGD convergence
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

void computePairwiseCosineDist(const std::vector<float> &emb, int n, int dim, std::vector<float> &distOut) {
    distOut.resize(static_cast<size_t>(n) * n);

    int devCount = 0;
    if (n >= 16 && cudaGetDeviceCount(&devCount) == cudaSuccess && devCount > 0) {
        // Use GPU when available
        float *dE = nullptr, *dD = nullptr;
        size_t eBytes = static_cast<size_t>(n) * dim * sizeof(float);
        size_t dBytes = static_cast<size_t>(n) * n * sizeof(float);
        if (cudaMalloc(&dE, eBytes) == cudaSuccess && cudaMalloc(&dD, dBytes) == cudaSuccess) {
            cudaMemcpy(dE, emb.data(), eBytes, cudaMemcpyHostToDevice);
            dim3 block(16, 16);
            dim3 grid((n + 15) / 16, (n + 15) / 16);
            cosine_dist_matrix_kernel<<<grid, block>>>(dE, dD, n, dim);
            cudaMemcpy(distOut.data(), dD, dBytes, cudaMemcpyDeviceToHost);
            cudaFree(dE);
            cudaFree(dD);
            return;
        }
        if (dE) cudaFree(dE);
        if (dD) cudaFree(dD);
    }

    // CPU fallback for tiny libraries or headless tests without GPU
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
        // PCA alone is already exact for <= 4 points
        float maxAbs = 1e-6f;
        for (float v : coords)
            maxAbs = std::max(maxAbs, std::fabs(v));
        for (int i = 0; i < nItems; ++i)
            result[i] = {coords[i * 3 + 0] / maxAbs * 0.8f,
                         coords[i * 3 + 1] / maxAbs * 0.8f,
                         coords[i * 3 + 2] / maxAbs * 0.8f};
        return result;
    }

    // 1. Pairwise cosine distance matrix (GPU accelerated)
    std::vector<float> distMat;
    computePairwiseCosineDist(embeddingsFlat, nItems, dim, distMat);

    // 2. Smooth k-NN fuzzy simplicial set graph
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
            if (j == i)
                continue;
            neighbors[idx++] = {distMat[static_cast<size_t>(i) * nItems + j], j};
        }
        std::nth_element(neighbors.begin(), neighbors.begin() + k, neighbors.end());
        std::sort(neighbors.begin(), neighbors.begin() + k);

        float rho = neighbors[0].first;
        // Binary search for sigma such that sum exp(-(d - rho)/sigma) == log2(k)
        float lo = 1e-5f, hi = 100.0f, sigma = 1.0f;
        for (int iter = 0; iter < 32; ++iter) {
            sigma = 0.5f * (lo + hi);
            float sum = 0.0f;
            for (int r = 0; r < k; ++r) {
                float d = neighbors[r].first - rho;
                sum += (d <= 0.0f) ? 1.0f : std::exp(-d / sigma);
            }
            if (sum > targetLogK)
                hi = sigma;
            else
                lo = sigma;
        }
        for (int r = 0; r < k; ++r) {
            float d = neighbors[r].first - rho;
            float p = (d <= 0.0f) ? 1.0f : std::exp(-d / std::max(sigma, 1e-5f));
            directedP[edgeKey(i, neighbors[r].second)] = p;
        }
    }

    // Symmetrize: w_ij = p_ij + p_ji - p_ij * p_ji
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
        } else {
            // Only add if (j, i) wasn't present
            if (directedP.find(edgeKey(j, i)) == directedP.end()) {
                float w = kv.second;
                if (w > 1e-4f) {
                    head.push_back(j);
                    tail.push_back(i);
                    weights.push_back(w);
                }
            }
        }
    }

    // Standard UMAP curve parameters for min_dist ~ 0.15-0.25, spread = 1.0
    const float a = 1.57694346f;
    const float b = 0.89506088f;
    const int nEdges = static_cast<int>(head.size());

    // 3. GPU-parallel SGD optimization (with automatic CPU fallback)
    bool ranOnGpu = false;
    int devCount = 0;
    if (nEdges > 0 && cudaGetDeviceCount(&devCount) == cudaSuccess && devCount > 0) {
        float *dCoords = nullptr, *dWeights = nullptr;
        int *dHead = nullptr, *dTail = nullptr;
        if (cudaMalloc(&dCoords, coords.size() * sizeof(float)) == cudaSuccess &&
            cudaMalloc(&dHead, nEdges * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&dTail, nEdges * sizeof(int)) == cudaSuccess &&
            cudaMalloc(&dWeights, nEdges * sizeof(float)) == cudaSuccess) {
            cudaMemcpy(dCoords, coords.data(), coords.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(dHead, head.data(), nEdges * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(dTail, tail.data(), nEdges * sizeof(int), cudaMemcpyHostToDevice);
            cudaMemcpy(dWeights, weights.data(), nEdges * sizeof(float), cudaMemcpyHostToDevice);

            int blocks = (nEdges + 255) / 256;
            for (int epoch = 0; epoch < params.epochs; ++epoch) {
                float alpha = 1.0f * (1.0f - float(epoch) / float(params.epochs));
                uint32_t seed = params.seed + static_cast<uint32_t>(epoch) * 1664525u + 1013904223u;
                umap_sgd_epoch_kernel<<<blocks, 256>>>(dCoords, dHead, dTail, dWeights,
                                                       nEdges, nItems, a, b, alpha,
                                                       params.negativeSampleRate, seed);
            }
            cudaMemcpy(coords.data(), dCoords, coords.size() * sizeof(float), cudaMemcpyDeviceToHost);
            ranOnGpu = true;
        }
        if (dCoords) cudaFree(dCoords);
        if (dHead) cudaFree(dHead);
        if (dTail) cudaFree(dTail);
        if (dWeights) cudaFree(dWeights);
    }

    if (!ranOnGpu && nEdges > 0) {
        std::mt19937 rng(params.seed);
        std::uniform_real_distribution<float> uf(0.0f, 1.0f);
        std::uniform_int_distribution<int> ui(0, nItems - 1);
        auto clip = [](float g) { return std::max(-4.0f, std::min(4.0f, g)); };

        for (int epoch = 0; epoch < params.epochs; ++epoch) {
            float alpha = 1.0f * (1.0f - float(epoch) / float(params.epochs));
            for (int e = 0; e < nEdges; ++e) {
                if (uf(rng) > weights[e])
                    continue;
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

    // Center & normalize into [-0.92, 0.92]^3 for crisp 3D viewport framing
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

ClusterResult clusterEmbeddings(const std::vector<float> &embeddingsFlat,
                                int nItems, int dim, int requestedK) {
    ClusterResult res;
    if (nItems <= 0 || dim <= 0 || static_cast<int>(embeddingsFlat.size()) < nItems * dim)
        return res;
    if (nItems == 1) {
        res.assignments = {0};
        res.numClusters = 1;
        res.centroids.emplace_back(embeddingsFlat.begin(), embeddingsFlat.begin() + dim);
        return res;
    }

    auto dot = [&](const float *a, const float *b) {
        float s = 0.0f;
        for (int d = 0; d < dim; ++d)
            s += a[d] * b[d];
        return s;
    };

    auto runKMeans = [&](int k) -> ClusterResult {
        ClusterResult cur;
        cur.numClusters = k;
        cur.assignments.assign(nItems, 0);
        cur.centroids.assign(k, std::vector<float>(dim, 0.0f));

        // Deterministic K-Means++ initialization
        std::mt19937 rng(42 + k);
        int first = 0;
        std::copy_n(&embeddingsFlat[static_cast<size_t>(first) * dim], dim, cur.centroids[0].begin());

        std::vector<float> minDist(nItems, 2.0f);
        for (int c = 1; c < k; ++c) {
            float total = 0.0f;
            for (int i = 0; i < nItems; ++i) {
                float d = std::max(0.0f, 1.0f - dot(&embeddingsFlat[static_cast<size_t>(i) * dim], cur.centroids[c - 1].data()));
                if (d < minDist[i])
                    minDist[i] = d;
                total += minDist[i];
            }
            int picked = c % nItems;
            if (total > 1e-8f) {
                std::uniform_real_distribution<float> dist(0.0f, total);
                float r = dist(rng);
                float acc = 0.0f;
                for (int i = 0; i < nItems; ++i) {
                    acc += minDist[i];
                    if (acc >= r) {
                        picked = i;
                        break;
                    }
                }
            }
            std::copy_n(&embeddingsFlat[static_cast<size_t>(picked) * dim], dim, cur.centroids[c].begin());
        }

        for (int iter = 0; iter < 30; ++iter) {
            bool changed = false;
            for (int i = 0; i < nItems; ++i) {
                const float *e = &embeddingsFlat[static_cast<size_t>(i) * dim];
                int bestC = 0;
                float bestSim = -2.0f;
                for (int c = 0; c < k; ++c) {
                    float sim = dot(e, cur.centroids[c].data());
                    if (sim > bestSim) {
                        bestSim = sim;
                        bestC = c;
                    }
                }
                if (cur.assignments[i] != bestC) {
                    cur.assignments[i] = bestC;
                    changed = true;
                }
            }
            if (!changed && iter > 0)
                break;

            std::vector<int> counts(k, 0);
            for (int c = 0; c < k; ++c)
                std::fill(cur.centroids[c].begin(), cur.centroids[c].end(), 0.0f);
            for (int i = 0; i < nItems; ++i) {
                int c = cur.assignments[i];
                counts[c]++;
                const float *e = &embeddingsFlat[static_cast<size_t>(i) * dim];
                for (int d = 0; d < dim; ++d)
                    cur.centroids[c][d] += e[d];
            }
            for (int c = 0; c < k; ++c) {
                if (counts[c] == 0)
                    continue;
                double norm = 0.0;
                for (int d = 0; d < dim; ++d)
                    norm += double(cur.centroids[c][d]) * double(cur.centroids[c][d]);
                norm = std::sqrt(std::max(norm, 1e-12));
                for (int d = 0; d < dim; ++d)
                    cur.centroids[c][d] /= float(norm);
            }
        }
        return cur;
    };

    if (requestedK > 0) {
        return runKMeans(std::clamp(requestedK, 1, nItems));
    }

    // Automatic k selection via mean cosine silhouette score
    int maxK = std::min(std::max(2, int(std::sqrt(double(nItems)) + 1.0)), std::min(10, nItems));
    if (nItems <= 3)
        return runKMeans(std::min(2, nItems));

    std::vector<float> distMat;
    computePairwiseCosineDist(embeddingsFlat, nItems, dim, distMat);

    double bestSil = -2.0;
    ClusterResult bestRes;
    for (int k = 2; k <= maxK; ++k) {
        ClusterResult cand = runKMeans(k);
        double silSum = 0.0;
        for (int i = 0; i < nItems; ++i) {
            int ci = cand.assignments[i];
            std::vector<double> sumDist(k, 0.0);
            std::vector<int> cnt(k, 0);
            for (int j = 0; j < nItems; ++j) {
                if (j == i) continue;
                int cj = cand.assignments[j];
                sumDist[cj] += distMat[static_cast<size_t>(i) * nItems + j];
                cnt[cj]++;
            }
            double aVal = (cnt[ci] > 0) ? (sumDist[ci] / cnt[ci]) : 0.0;
            double bVal = 2.0;
            for (int c = 0; c < k; ++c) {
                if (c == ci || cnt[c] == 0) continue;
                bVal = std::min(bVal, sumDist[c] / cnt[c]);
            }
            double denom = std::max(aVal, bVal);
            silSum += (denom > 1e-8) ? ((bVal - aVal) / denom) : 0.0;
        }
        double meanSil = silSum / double(nItems);
        if (meanSil > bestSil) {
            bestSil = meanSil;
            bestRes = std::move(cand);
        }
    }
    return bestRes;
}

} // namespace nebula
