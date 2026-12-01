#pragma once

#include "bpe_tokenizer.h"
#include "clipstral_cuda.h"
#include "media_store.h"

#include <QString>
#include <QStringList>
#include <atomic>
#include <functional>
#include <utility>
#include <vector>

namespace nebula {

struct LlmConfig {
    bool enabled = false;
    QString endpoint = QStringLiteral("http://127.0.0.1:8080/v1");
    QString model; // Auto-detected via GET /models when empty
    QString apiKey;
    bool useVision = true;
    int timeoutMs = 45000;
};

struct LlmTestResult {
    bool ok = false;
    QString detectedModel;
    QStringList availableModels;
    double latencyMs = 0.0;
    QString error;
};

struct ClusterLabelResult {
    int clusterId = 0;
    QString label;
    QString source; // "llm", "ctfidf", or "taxonomy"
    QStringList keyphrases;
};

// Three-tier fine-grained semantic labeler (100% native C++, zero Python):
//   Tier 1: Data-driven c-TF-IDF keyphrase extraction from transcripts & filenames,
//           reranked by Clipstral's 1024-dim text encoder against each cluster centroid.
//   Tier 2: ~220-concept fine-grained visual & content taxonomy (embeddings cached in SQLite)
//           for silent videos, visual-only scenes, and 4D-snake sections.
//   Tier 3: Optional local OpenAI-compatible LLM / VLM (/v1/chat/completions) synthesizing
//           specific 2-4 word titles from filenames, transcript excerpts, keywords, and thumbnails.
class SemanticLabeler {
public:
    SemanticLabeler(ClipstralEngine *engine = nullptr,
                    BpeTokenizer *tokenizer = nullptr,
                    MediaStore *store = nullptr);

    // Full ~220-concept fine-grained taxonomy used by Tier 2.
    static const QStringList &fineGrainedTaxonomy();

    // Ensures taxonomy embeddings are loaded (from SQLite cache or encoded once via Clipstral).
    void ensureTaxonomyLoaded();

    // Tier 2: Best single fine-grained visual/content concept for an embedding.
    std::pair<QString, float> bestVisualConcept(const std::vector<float> &embed) const;

    // Tier 2: Top-K fine-grained visual/content concepts for an embedding.
    std::vector<std::pair<QString, float>> topVisualConcepts(const std::vector<float> &embed, int topK = 3) const;

    // Tier 1: Pure-C++ c-TF-IDF distinctive keyphrases per cluster (indexed by clusterId).
    // Works completely offline with no LLM and even without Clipstral loaded.
    static QHash<int, QStringList> extractClusterKeyphrases(const std::vector<MediaItem> &items,
                                                            int topPerCluster = 16);

    // Tier 1 + Tier 2 offline labeling for a set of GMM clusters.
    // Uses c-TF-IDF + Clipstral centroid reranking when transcripts/titles are strong,
    // and falls back gracefully to the fine-grained ~220-concept taxonomy.
    std::vector<ClusterLabelResult> labelClustersOffline(
        const std::vector<MediaItem> &items,
        const std::vector<ClusterInfo> &clusters,
        const QString &embeddingMode = QStringLiteral("combined"));

    // Tier 1 + Tier 2 fine-grained label for a single 4D-snake video section.
    std::pair<QString, float> labelSectionOffline(const VideoSection &sec,
                                                  const std::vector<float> &secEmbed) const;

    // Tier 3: Test connectivity to an OpenAI-compatible local server and discover available models.
    static LlmTestResult testLlmConnection(const LlmConfig &cfg);

    // Tier 3: Label clusters with a local OpenAI-compatible LLM / VLM, using Tier 1+2 results
    // as rich context and automatic fallback if any cluster request fails or is cancelled.
    std::vector<ClusterLabelResult> labelClustersWithLlm(
        const std::vector<MediaItem> &items,
        const std::vector<ClusterInfo> &clusters,
        const QString &embeddingMode,
        const LlmConfig &cfg,
        std::atomic<bool> &cancelFlag,
        const std::function<void(int done, int total, const ClusterLabelResult &latest)> &onClusterLabeled = nullptr);

    // Tier 3: Refine all 4D-snake section labels for one video in a single LLM/VLM call.
    bool labelVideoSectionsWithLlm(const MediaItem &item,
                                   const LlmConfig &cfg,
                                   std::vector<QString> &labelsOut,
                                   QString &errorOut,
                                   std::atomic<bool> &cancelFlag);

    // Utility: strip <think>...</think> reasoning tags, quotes, numbering, and normalize a short label.
    static QString cleanLlmLabel(const QString &raw);

private:
    struct ConceptEntry {
        QString label;
        std::vector<float> embed;
    };

    static QStringList tokenizeWords(const QString &text);
    static QString titleCasePhrase(const QString &phrase);

    ClipstralEngine *m_engine = nullptr;
    BpeTokenizer *m_tokenizer = nullptr;
    MediaStore *m_store = nullptr;
    std::vector<ConceptEntry> m_taxonomy;
};

} // namespace nebula
