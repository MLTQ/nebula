#pragma once

#include "bpe_tokenizer.h"
#include "clipstral_cuda.h"
#include "media_store.h"

#include <QString>
#include <QStringList>
#include <vector>

namespace nebula {

struct PlannedMove {
    int64_t mediaId = 0;
    QString filename;
    QString srcPath;
    QString dstPath;
    QString bucketName;
    float score = 0.0f;
    bool collisionRenamed = false;
};

struct MovePlan {
    QString description;
    std::vector<PlannedMove> moves;
};

struct DuplicatePair {
    int indexA = -1;
    int indexB = -1;
    int64_t idA = 0;
    int64_t idB = 0;
    QString filenameA;
    QString filenameB;
    QString pathA;
    QString pathB;
    float similarity = 0.0f;
    double durationA = 0.0;
    double durationB = 0.0;
    int64_t sizeA = 0;
    int64_t sizeB = 0;
};

// Organizer engine: builds dry-run file move plans (from auto-clusters,
// prompt-based semantic buckets, or manual 3D selections), executes atomic
// moves with collision safety, and provides full persistent undo/redo.
class Organizer {
public:
    Organizer(MediaStore &store, ClipstralEngine *engine = nullptr, BpeTokenizer *tokenizer = nullptr);

    // Builds an auto-cluster move plan using each item's embedding cluster and
    // zero-shot topic labels (or fallback Cluster_N labels when offline/in tests).
    MovePlan planAutoClusters(const std::vector<MediaItem> &items,
                              const QString &targetRootDir,
                              const QString &embeddingMode = "combined",
                              int requestedK = 0);

    // Builds a prompt-bucket move plan: each prompt defines a subfolder name,
    // and items scoring >= minScore are assigned to their highest-scoring bucket.
    MovePlan planPromptBuckets(const std::vector<MediaItem> &items,
                               const QString &targetRootDir,
                               const QStringList &bucketPrompts,
                               float minScore = 0.20f);

    // Builds a plan moving the chosen media IDs into a single named subfolder.
    MovePlan planManualSelection(const std::vector<MediaItem> &items,
                                 const std::vector<int64_t> &selectedIds,
                                 const QString &targetRootDir,
                                 const QString &folderName);

    // Executes the move plan atomically, updates SQLite paths, and records an undo batch.
    bool applyPlan(const MovePlan &plan, int &movedCountOut, QString &errorOut);

    // Reverts the latest applied move batch.
    bool undoLatest(int &restoredCountOut, QString &descriptionOut, QString &errorOut);

    // Re-applies the latest undone move batch.
    bool redoLatest(int &movedCountOut, QString &descriptionOut, QString &errorOut);

    // Scans library embeddings for near-duplicate / re-encoded video pairs.
    static std::vector<DuplicatePair> findNearDuplicates(const std::vector<MediaItem> &items,
                                                         float minSimilarity = 0.94f,
                                                         int maxPairs = 120);

    // Exports a list of items as an #EXTM3U playlist playable directly in mpv / vlc.
    static bool exportPlaylistM3u(const std::vector<MediaItem> &items,
                                  const QString &playlistPath,
                                  QString &errorOut);

    // Creates a folder of POSIX symlinks pointing to original media files (zero disk duplication).
    static bool exportSymlinks(const std::vector<MediaItem> &items,
                               const QString &targetRootDir,
                               const QString &folderName,
                               int &createdCountOut,
                               QString &errorOut);

    static QString sanitizeFolderName(const QString &name);

private:
    static QString resolveCollisionFreePath(const QString &desiredPath, std::vector<QString> &reservedPaths);
    static bool moveFileAtomic(const QString &src, const QString &dst, QString &errorOut);
    static float scoreItemAgainstQuery(const MediaItem &item, const std::vector<float> &queryEmbed);

    MediaStore &m_store;
    ClipstralEngine *m_engine = nullptr;
    BpeTokenizer *m_tokenizer = nullptr;
};

} // namespace nebula
