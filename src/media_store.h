#pragma once

#include <QByteArray>
#include <QHash>
#include <QString>
#include <cstdint>
#include <mutex>
#include <utility>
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

struct VideoSection {
    int64_t id = 0;
    int64_t mediaId = 0;
    int sectionIndex = 0;
    double startSec = 0.0;
    double endSec = 0.0;
    QByteArray thumbnailJpg;
    std::vector<float> visualEmbed;
    std::vector<float> textEmbed;
    std::vector<float> combinedEmbed;
    QString semanticLabel;
    float labelScore = 0.0f;
    QString snippet;
    float posX = 0.0f;
    float posY = 0.0f;
    float posZ = 0.0f;
};

struct ClusterInfo {
    int clusterId = 0;
    QString label;
    int memberCount = 0;
    float centerX = 0.0f;
    float centerY = 0.0f;
    float centerZ = 0.0f;
    float radius = 0.25f;
    double aicScore = 0.0;
    bool locked = false;
};

struct LibraryInfo {
    QString rootDir;
    QString name;
    int itemCount = 0;
    QString lastOpened;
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
    float clusterProb = 1.0f;
    QString clusterLabel;
    std::vector<TranscriptChunk> chunks;
    std::vector<VideoSection> sections;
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
// embeddings, 4D snake video sections, GMM+AIC clusters, and atomic undo history.
class MediaStore {
public:
    MediaStore();
    ~MediaStore();

    MediaStore(const MediaStore &) = delete;
    MediaStore &operator=(const MediaStore &) = delete;

    bool open(const QString &dbPath, QString &errorOut);
    void close();
    bool isOpen() const { return m_db != nullptr; }

    // Returns true if a file with exact (path, mtime, sizeBytes) is already indexed
    // and (when requireSections is true for videos) already has 4D snake sections.
    bool isUpToDate(const QString &path, int64_t mtime, int64_t sizeBytes,
                    bool requireSections = true) const;

    // Inserts or replaces a media item, its transcript chunks, and its video sections atomically.
    int64_t upsertItem(const MediaItem &item);

    // Loads all media items (optionally filtered to a root directory prefix).
    std::vector<MediaItem> loadAll(const QString &rootDirPrefix = {}) const;

    // Updates 3D UMAP coordinates, GMM cluster assignments/posteriors/labels, and section 3D paths.
    bool updateLayoutAndClusters(const std::vector<int64_t> &ids,
                                 const std::vector<float> &posX,
                                 const std::vector<float> &posY,
                                 const std::vector<float> &posZ,
                                 const std::vector<int> &clusters,
                                 const std::vector<float> &clusterProbs = {},
                                 const std::vector<QString> &clusterLabels = {});

    // Updates 3D coordinates for video sections (4D snake trajectories) in a single transaction.
    bool updateSectionPositions(const std::vector<int64_t> &sectionIds,
                                const std::vector<float> &posX,
                                const std::vector<float> &posY,
                                const std::vector<float> &posZ);

    // Updates semantic labels (and optional confidence scores) for video sections in one transaction.
    bool updateSectionLabels(const std::vector<int64_t> &sectionIds,
                             const std::vector<QString> &labels,
                             const std::vector<float> &scores = {});

    // Caches precomputed Clipstral text embeddings for the fine-grained visual taxonomy.
    QHash<QString, std::vector<float>> loadConceptEmbeddings() const;
    bool saveConceptEmbeddings(const std::vector<std::pair<QString, std::vector<float>>> &entries);

    // Saves/loads GMM+AIC cluster summary metadata, and supports manual rename/lock & merge.
    bool saveClusterSummary(const QString &rootDir, double aicScore, const std::vector<ClusterInfo> &clusters);
    std::vector<ClusterInfo> loadClusterSummary(const QString &rootDir) const;
    bool renameCluster(const QString &rootDir, int clusterId, const QString &newLabel, bool lock = true);
    bool mergeClusters(const QString &rootDir, int srcClusterId, int dstClusterId);

    // Multi-library workspace profiles (separate indexed folders in the same DB).
    bool registerLibrary(const QString &rootDir, const QString &name = {});
    std::vector<LibraryInfo> listLibraries() const;
    bool removeLibrary(const QString &rootDir);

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

    // Clears all cached media embeddings, thumbnails, sections, clusters, move history, and root setting.
    bool clearAll();

    // Persists lightweight app preferences (such as the last opened root directory).
    QString getSetting(const QString &key, const QString &defaultValue = {}) const;
    bool setSetting(const QString &key, const QString &value);

private:
    bool execSql(const char *sql, QString &errorOut);
    void ensureColumn(const char *table, const char *colName, const char *colDef);

    mutable std::recursive_mutex m_mu;
    sqlite3 *m_db = nullptr;
};

} // namespace nebula
