#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace nebula {

enum class Precision {
    BF16 = 0,
    FP8 = 1,
};

struct GpuInfo {
    int deviceIndex = -1;
    std::string name;
    int smMajor = 0;
    int smMinor = 0;
    size_t totalMemoryBytes = 0;
    bool supportsFp8 = false;
};

struct BenchmarkResult {
    double textMs = 0.0;
    double imageMs = 0.0;
    double video16fMs = 0.0;
    double bf16Fp8TextCosSim = 1.0;
    double bf16Fp8VideoCosSim = 1.0;
};

// Native C++/CUDA inference engine for Mistral-Multimodal-Embed-1B (Clipstral).
// Loads model.safetensors directly via mmap onto the fastest available CUDA GPU
// and supports both full BF16 and Ada/Hopper FP8 (E4M3) Tensor Core paths.
class ClipstralEngine {
public:
    static constexpr int kEmbedDim = 1024;
    static constexpr int kPatchSize = 14;
    static constexpr int kSpatialMerge = 2;
    static constexpr int kGridUnit = kPatchSize * kSpatialMerge; // 28

    ClipstralEngine();
    ~ClipstralEngine();

    ClipstralEngine(const ClipstralEngine &) = delete;
    ClipstralEngine &operator=(const ClipstralEngine &) = delete;

    // Selects the best CUDA device (highest SM capability, then highest VRAM).
    static GpuInfo detectBestGpu();

    // Returns the CUDA device index with the most free VRAM (preferring higher SM when
    // free VRAM >= preferredFreeBytes), or -1 if no CUDA GPU is available.
    static int bestCudaDeviceForMemory(size_t preferredFreeBytes);

    // Loads weights from a directory containing model.safetensors.
    // Returns false and populates errorOut on failure.
    bool load(const std::string &modelDir, Precision precision, std::string &errorOut);
    bool isLoaded() const;

    void setPrecision(Precision precision);
    Precision precision() const;
    GpuInfo gpuInfo() const;
    float logitScaleExp() const;

    // Encodes a tokenized sequence (must include BOS=1 and EOS=2).
    // Returns a 1024-dim L2-normalized float32 vector.
    std::vector<float> encodeText(const std::vector<int32_t> &tokenIds);

    // Encodes an RGB uint8 image of dimensions (height, width) where both are
    // multiples of 28 (keep_ratio grid unit).
    std::vector<float> encodeImageRgb(const uint8_t *rgb, int height, int width);

    // Encodes a video clip of numFrames RGB uint8 frames, each (height, width),
    // stacked contiguously as [numFrames, height, width, 3].
    std::vector<float> encodeVideoRgb(const uint8_t *framesRgb, int numFrames, int height, int width);

    // Runs a quick synthetic benchmark comparing BF16 and FP8 latency & cosine similarity.
    BenchmarkResult benchmark();

    // Computes keep_ratio dimensions matching Clipstral's image_transforms.py:
    // scale longest side to maxSize, round UP both dimensions to multiples of 28.
    static void computeKeepRatioSize(int srcHeight, int srcWidth, int maxSize, int &outHeight, int &outWidth);

private:
    struct Impl;
    std::unique_ptr<Impl> m_impl;
};

} // namespace nebula
