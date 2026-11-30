#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace nebula {

struct UmapParams {
    int nNeighbors = 12;
    int epochs = 250;
    float minDist = 0.18f;
    float spread = 1.0f;
    int negativeSampleRate = 5;
    uint32_t seed = 42;
};

struct ClusterResult {
    std::vector<int> assignments; // cluster index per item
    int numClusters = 0;
    std::vector<std::vector<float>> centroids; // [numClusters][dim]
};

// Projects N unit-normalized D-dimensional embeddings into 3D coordinates in [-1, 1]^3
// using GPU-accelerated cosine k-NN + fuzzy simplicial graph + parallel UMAP SGD layout
// initialized with deterministic 3D PCA.
std::vector<std::array<float, 3>> computeUmap3D(const std::vector<float> &embeddingsFlat,
                                                int nItems, int dim,
                                                const UmapParams &params = {});

// Deterministic Cosine K-Means++ clustering in embedding space.
// If requestedK <= 0, automatically selects k in [2, min(10, sqrt(N)+1)] via silhouette score.
ClusterResult clusterEmbeddings(const std::vector<float> &embeddingsFlat,
                                int nItems, int dim, int requestedK = 0);

} // namespace nebula
