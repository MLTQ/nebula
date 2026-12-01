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
    std::vector<int> assignments;              // hard cluster index per item
    std::vector<float> responsibilities;       // posterior P(c_i | x_i) per item
    int numClusters = 0;
    double bestAic = 0.0;
    double logLikelihood = 0.0;
    std::vector<double> aicByK;                // AIC value evaluated for K = 1..maxK
    std::vector<std::vector<float>> centroids; // [numClusters][dim] unit-normalized centroids in original space
};

// Projects N unit-normalized D-dimensional embeddings into 3D coordinates in [-1, 1]^3
// using GPU-accelerated cosine k-NN + fuzzy simplicial graph + parallel UMAP SGD layout
// initialized with deterministic 3D PCA.
std::vector<std::array<float, 3>> computeUmap3D(const std::vector<float> &embeddingsFlat,
                                                int nItems, int dim,
                                                const UmapParams &params = {});

// Projects a new high-dimensional embedding (e.g. a video time-section along a 4D snake)
// into the existing 3D UMAP space using cosine k-NN barycentric interpolation + local
// semantic offset so sections trace meaningful paths through the manifold.
std::array<float, 3> projectIntoUmap3D(const std::vector<float> &sectionEmbed,
                                       const std::vector<float> &parentEmbed,
                                       const std::array<float, 3> &parentPos3D,
                                       const std::vector<float> &refEmbeddingsFlat,
                                       const std::vector<std::array<float, 3>> &refCoords3D,
                                       int nRef, int dim, int sectionIndex, int totalSections);

// Fits a diagonal-covariance Gaussian Mixture Model via EM in a centered PCA subspace
// and automatically selects the optimal number of clusters K using the Akaike Information
// Criterion (with small-sample AICc correction when N is small).
// If requestedK > 0, fits a GMM with that exact K.
ClusterResult clusterEmbeddingsGmmAic(const std::vector<float> &embeddingsFlat,
                                      int nItems, int dim, int requestedK = 0);

// Alias preserved for compatibility with existing callers/tests.
inline ClusterResult clusterEmbeddings(const std::vector<float> &embeddingsFlat,
                                       int nItems, int dim, int requestedK = 0) {
    return clusterEmbeddingsGmmAic(embeddingsFlat, nItems, dim, requestedK);
}

} // namespace nebula
