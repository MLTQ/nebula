#pragma once

#include "bpe_tokenizer.h"
#include "clipstral_cuda.h"
#include "media_store.h"

#include <QString>
#include <atomic>
#include <functional>
#include <vector>

namespace nebula {

struct IndexOptions {
    int maxImageSide = 448;
    int videoFrames = 16;
    int videoSections = 8;        // Number of 4D snake time sections per video
    bool transcribeSpeech = true; // Whisper speech-to-text enabled by default
    bool includeImages = true;
    bool forceReindex = false;
    QString whisperModel = "base";
};

struct IndexProgress {
    int current = 0;
    int total = 0;
    int indexed = 0;
    int skipped = 0;
    int failed = 0;
    bool layoutUpdated = false;
    QString currentFile;
    QString stage;
};

struct ParsedCue {
    double startSec = 0.0;
    double endSec = 0.0;
    QString text;
};

// Recursively scans media directories, extracts keyframes, per-section 4D snake
// embeddings & labels, thumbnails via ffmpeg/ffprobe, reads subtitles or runs
// Whisper transcription by default, and computes 3D UMAP + GMM-AIC clusters.
class MediaIndexer {
public:
    MediaIndexer(ClipstralEngine &engine, BpeTokenizer &tokenizer, MediaStore &store);

    static std::vector<ParsedCue> parseSubtitlesToChunks(const QString &rawText,
                                                         double targetChunkSec = 45.0,
                                                         int maxChunkChars = 480);

    bool indexDirectory(const QString &rootDir,
                        const IndexOptions &options,
                        std::atomic<bool> &cancelFlag,
                        const std::function<void(const IndexProgress &)> &onProgress,
                        QString &errorOut);

    // Recomputes 3D UMAP layout, GMM+AIC clusters + labels, and 4D snake section paths.
    bool recomputeLayout(const QString &rootDir, const QString &embeddingMode, QString &errorOut);

    // Upgrades generic "Cluster N" labels to zero-shot semantic labels once Clipstral is loaded,
    // without moving any existing 3D coordinates.
    bool relabelClustersFromEmbeddings(const QString &rootDir, const QString &embeddingMode, QString &errorOut);

    static bool isVideoFile(const QString &path);
    static bool isImageFile(const QString &path);
    static QString findWhisperExecutable();
    static QString findWhisperModelPath();

private:
    struct ConceptEntry {
        QString label;
        std::vector<float> embed;
    };

    void ensureConceptBank();
    std::pair<QString, float> bestConceptLabel(const std::vector<float> &embed) const;

    bool probeMedia(const QString &path, double &durationSec, int &width, int &height, bool &hasSubtitles);
    QByteArray extractThumbnail(const QString &path, double seekSec, bool isImage);
    static QByteArray encodeRgbFrameToJpeg(const uint8_t *rgb, int width, int height);
    bool extractVideoFramesRgb(const QString &path, double durationSec, int numFrames,
                               int targetW, int targetH, std::vector<uint8_t> &outRgb, int &actualFrames);
    bool extractImageRgb(const QString &path, int targetW, int targetH, std::vector<uint8_t> &outRgb);
    QString extractSubtitlesOrTranscript(const QString &path, bool hasEmbeddedSubs,
                                         const IndexOptions &options,
                                         std::atomic<bool> &cancelFlag,
                                         const std::function<void(const QString &)> &onStage);

    ClipstralEngine &m_engine;
    BpeTokenizer &m_tokenizer;
    MediaStore &m_store;
    std::vector<ConceptEntry> m_concepts;
};

} // namespace nebula
