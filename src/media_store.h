#pragma once

#include <QByteArray>
#include <QString>
#include <cstdint>
#include <vector>

struct sqlite3;

namespace nebula {

struct TranscriptChunk {
    int64_t id = 0;
    int64_t mediaId = 0;
    double startSec = 0.0;
    double endSec = 0.0;
    QString text;
    std::vector<float> embed;
};

struct MediaItem {
    int64_t id = 0;
    QString path;
    QString filename;
    QString folder;
    int64_t mtime = 0;
    int64_t sizeBytes = 0;
    double durationSec = 0.0;
    int width = 0;
    int height = 0;
    QString mediaType; // "video" or "image"
    QByteArray thumbnailJpg;
    std::vector<float> visualEmbed;
    std::vector<float> textEmbed;
    std::vector<float> combinedEmbed;
    QString transcriptPreview;
    float posX = 0.0f;
    float posY = 0.0f;
    float posZ = 0.0f;
    int clusterId = -1;
    std::vector<TranscriptChunk> chunks;
};

struct MoveEntry {
    int64_t mediaId = 0;
    QString srcPath;
    QString dstPath;
};

struct MoveBatch {
    int64_t batchId = 0;
    QString createdAt;
    QString description;
    bool undone = false;
    std::vector<MoveEntry> entries;
};

// SQLite-backed library storing media metadata, thumbnails, visual & transcript
// embeddings, 3D UMAP coordinates, and atomic organizer undo history.
class MediaStore {
public:
    MediaStore();
    ~MediaStore();

    MediaStore(const MediaStore &) = delete;
    MediaStore &operator=(const MediaStore &) = delete;

    bool open(const QString &dbPath, QString &errorOut);
    void close();
    bool isOpen() const { return m_db != nullptr; }

    // Returns true if a file with exact (path, mtime, sizeBytes) is already indexed.
    bool isUpToDate(const QString &path, int64_t mtime, int64_t sizeBytes, bool requireTranscript) const;

    // Inserts or replaces a media item and its transcript chunks atomically.
    int64_t upsertItem(const MediaItem &item);

    // Loads all media items (optionally filtered to a root directory prefix).
    std::vector<MediaItem> loadAll(const QString &rootDirPrefix = {}) const;

    // Updates 3D UMAP coordinates & cluster assignments in a single transaction.
    bool updateLayoutAndClusters(const std::vector<int64_t> &ids,
                                 const std::vector<float> &posX,
                                 const std::vector<float> &posY,
                                 const std::vector<float> &posZ,
                                 const std::vector<int> &clusters);

    // Updates a file's path/folder/filename after an organizer move.
    bool updateItemPath(int64_t mediaId, const QString &newPath);

    // Records a completed move batch for persistent undo.
    int64_t recordMoveBatch(const QString &description, const std::vector<MoveEntry> &entries);
    bool latestUndoableBatch(MoveBatch &out) const;
    bool latestRedoableBatch(MoveBatch &out) const;
    bool markBatchUndone(int64_t batchId, bool undone);
    int undoableBatchCount() const;
    int redoableBatchCount() const;

    // Removes entries whose files no longer exist on disk.
    int pruneMissingFiles(const QString &rootDirPrefix = {});

private:
    bool execSql(const char *sql, QString &errorOut);

    sqlite3 *m_db = nullptr;
};

} // namespace nebula
