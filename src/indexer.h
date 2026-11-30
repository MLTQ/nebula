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
    bool transcribeSpeech = false;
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
    QString currentFile;
    QString stage;
};

struct ParsedCue {
    double startSec = 0.0;
    double endSec = 0.0;
    QString text;
};

// Recursively scans media directories, extracts keyframes and thumbnails via
// ffmpeg/ffprobe, reads subtitles or runs Whisper transcription, embeds via
// ClipstralEngine on CUDA, and updates MediaStore + 3D UMAP layout.
class MediaIndexer {
public:
    MediaIndexer(ClipstralEngine &engine, BpeTokenizer &tokenizer, MediaStore &store);

    // Parses SRT or WebVTT subtitle content into merged ~45s semantic chunks.
    static std::vector<ParsedCue> parseSubtitlesToChunks(const QString &rawText,
                                                         double targetChunkSec = 45.0,
                                                         int maxChunkChars = 480);

    // Indexes a directory synchronously (safe to run on a worker thread).
    bool indexDirectory(const QString &rootDir,
                        const IndexOptions &options,
                        std::atomic<bool> &cancelFlag,
                        const std::function<void(const IndexProgress &)> &onProgress,
                        QString &errorOut);

    // Recomputes 3D UMAP layout and cluster IDs for all items under rootDir
    // using the chosen embedding space ("combined", "visual", or "transcript").
    bool recomputeLayout(const QString &rootDir, const QString &embeddingMode, QString &errorOut);

    static bool isVideoFile(const QString &path);
    static bool isImageFile(const QString &path);
    static QString findWhisperExecutable();

private:
    bool probeMedia(const QString &path, double &durationSec, int &width, int &height, bool &hasSubtitles);
    QByteArray extractThumbnail(const QString &path, double seekSec, bool isImage);
    bool extractVideoFramesRgb(const QString &path, double durationSec, int numFrames,
                               int targetW, int targetH, std::vector<uint8_t> &outRgb, int &actualFrames);
    bool extractImageRgb(const QString &path, int targetW, int targetH, std::vector<uint8_t> &outRgb);
    QString extractSubtitlesOrTranscript(const QString &path, bool hasEmbeddedSubs,
                                         const IndexOptions &options);

    ClipstralEngine &m_engine;
    BpeTokenizer &m_tokenizer;
    MediaStore &m_store;
};

} // namespace nebula
