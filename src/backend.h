#pragma once

#include "bpe_tokenizer.h"
#include "clipstral_cuda.h"
#include "filepicker.h"
#include "indexer.h"
#include "labeler.h"
#include "media_store.h"
#include "organizer.h"

#include <QFileSystemWatcher>
#include <QImage>
#include <QObject>
#include <QSet>
#include <QString>
#include <QTimer>
#include <QVariantList>
#include <QVariantMap>
#include <atomic>
#include <thread>
#include <vector>

// Main C++ controller exposed to QML as "backend".
// Owns the CUDA Clipstral engine, SQLite media library, async indexer thread
// (with Whisper on by default), live semantic search, 4D Snake video blow-up,
// GMM+AIC cluster folder browsing, and atomic Disk Organizer move plans.
class Backend : public QObject {
    Q_OBJECT

    Q_PROPERTY(bool modelReady READ modelReady NOTIFY engineChanged)
    Q_PROPERTY(bool modelLoading READ modelLoading NOTIFY engineChanged)
    Q_PROPERTY(QString gpuName READ gpuName NOTIFY engineChanged)
    Q_PROPERTY(bool fp8Supported READ fp8Supported NOTIFY engineChanged)
    Q_PROPERTY(bool fp8Enabled READ fp8Enabled WRITE setFp8Enabled NOTIFY engineChanged)
    Q_PROPERTY(QString modelStatus READ modelStatus NOTIFY engineChanged)

    Q_PROPERTY(QString rootDir READ rootDir NOTIFY libraryChanged)
    Q_PROPERTY(QVariantList libraries READ libraries NOTIFY librariesChanged)
    Q_PROPERTY(bool autoWatchEnabled READ autoWatchEnabled WRITE setAutoWatchEnabled NOTIFY autoWatchChanged)
    Q_PROPERTY(int itemCount READ itemCount NOTIFY libraryChanged)
    Q_PROPERTY(int matchingCount READ matchingCount NOTIFY searchResultsChanged)
    Q_PROPERTY(QString searchQuery READ searchQuery WRITE setSearchQuery NOTIFY searchResultsChanged)
    Q_PROPERTY(QString similarSourceLabel READ similarSourceLabel NOTIFY searchResultsChanged)
    Q_PROPERTY(QVariantList searchMatches READ searchMatches NOTIFY searchResultsChanged)
    Q_PROPERTY(double searchThreshold READ searchThreshold WRITE setSearchThreshold NOTIFY searchResultsChanged)
    Q_PROPERTY(double lastQueryMs READ lastQueryMs NOTIFY searchResultsChanged)

    Q_PROPERTY(QString embeddingMode READ embeddingMode WRITE setEmbeddingMode NOTIFY embeddingModeChanged)
    Q_PROPERTY(QString projectionMode READ projectionMode NOTIFY layoutModeChanged)
    Q_PROPERTY(QString axisXExpr READ axisXExpr NOTIFY layoutModeChanged)
    Q_PROPERTY(QString axisYExpr READ axisYExpr NOTIFY layoutModeChanged)
    Q_PROPERTY(QString axisZExpr READ axisZExpr NOTIFY layoutModeChanged)
    Q_PROPERTY(QString guidedTopic READ guidedTopic NOTIFY layoutModeChanged)
    Q_PROPERTY(QVariantMap axisMeta READ axisMeta NOTIFY layoutModeChanged)
    Q_PROPERTY(bool transcribeSpeech READ transcribeSpeech WRITE setTranscribeSpeech NOTIFY transcribeSpeechChanged)
    Q_PROPERTY(bool whisperAvailable READ whisperAvailable CONSTANT)

    Q_PROPERTY(bool indexing READ indexing NOTIFY indexingChanged)
    Q_PROPERTY(int indexCurrent READ indexCurrent NOTIFY indexingChanged)
    Q_PROPERTY(int indexTotal READ indexTotal NOTIFY indexingChanged)
    Q_PROPERTY(QString indexStage READ indexStage NOTIFY indexingChanged)
    Q_PROPERTY(QString indexFile READ indexFile NOTIFY indexingChanged)

    Q_PROPERTY(QVariantMap hoveredInfo READ hoveredInfo NOTIFY hoveredChanged)

    // 4D Snake inspection state (blow up a video into its embedded frame sections)
    Q_PROPERTY(int inspectedIndex READ inspectedIndex NOTIFY snakeChanged)
    Q_PROPERTY(QVariantMap inspectedVideoInfo READ inspectedVideoInfo NOTIFY snakeChanged)
    Q_PROPERTY(QVariantList inspectedSections READ inspectedSections NOTIFY snakeChanged)

    // GMM + AIC clusters & clickable folder view state
    Q_PROPERTY(QVariantList gmmClusters READ gmmClusters NOTIFY clustersChanged)
    Q_PROPERTY(double gmmAicScore READ gmmAicScore NOTIFY clustersChanged)
    Q_PROPERTY(int activeClusterId READ activeClusterId NOTIFY activeClusterChanged)
    Q_PROPERTY(QVariantMap activeClusterInfo READ activeClusterInfo NOTIFY activeClusterChanged)
    Q_PROPERTY(QVariantList activeClusterMembers READ activeClusterMembers NOTIFY activeClusterChanged)

    Q_PROPERTY(int selectedCount READ selectedCount NOTIFY selectionChanged)
    Q_PROPERTY(QVariantList plannedMoves READ plannedMoves NOTIFY planChanged)
    Q_PROPERTY(QString planSummary READ planSummary NOTIFY planChanged)
    Q_PROPERTY(QVariantList duplicatePairs READ duplicatePairs NOTIFY duplicatesChanged)
    Q_PROPERTY(bool canUndo READ canUndo NOTIFY historyChanged)
    Q_PROPERTY(bool canRedo READ canRedo NOTIFY historyChanged)

    Q_PROPERTY(QString statusBanner READ statusBanner NOTIFY statusBannerChanged)
    Q_PROPERTY(bool statusIsError READ statusIsError NOTIFY statusBannerChanged)

    // 3-tier fine-grained labeling & optional local OpenAI-compatible LLM / VLM config
    Q_PROPERTY(bool llmEnabled READ llmEnabled WRITE setLlmEnabled NOTIFY llmConfigChanged)
    Q_PROPERTY(QString llmEndpoint READ llmEndpoint WRITE setLlmEndpoint NOTIFY llmConfigChanged)
    Q_PROPERTY(QString llmModel READ llmModel WRITE setLlmModel NOTIFY llmConfigChanged)
    Q_PROPERTY(QString llmApiKey READ llmApiKey WRITE setLlmApiKey NOTIFY llmConfigChanged)
    Q_PROPERTY(bool llmUseVision READ llmUseVision WRITE setLlmUseVision NOTIFY llmConfigChanged)
    Q_PROPERTY(QString llmStatus READ llmStatus NOTIFY llmConfigChanged)
    Q_PROPERTY(bool llmConnected READ llmConnected NOTIFY llmConfigChanged)
    Q_PROPERTY(QStringList llmAvailableModels READ llmAvailableModels NOTIFY llmConfigChanged)
    Q_PROPERTY(bool relabeling READ relabeling NOTIFY relabelingChanged)

public:
    explicit Backend(const QString &dbPath = {},
                     const QString &modelDir = {},
                     FilePicker *picker = nullptr,
                     QObject *parent = nullptr);
    ~Backend() override;

    // Accessors for NebulaViewport, ImageProvider, & tests
    const std::vector<nebula::MediaItem> &items() const { return m_items; }
    const std::vector<nebula::ClusterInfo> &clusters() const { return m_clusters; }
    const std::vector<float> &matchScores() const { return m_matchScores; }
    const std::vector<bool> &matchFlags() const { return m_matchFlags; }
    const QSet<int64_t> &selectedIds() const { return m_selectedIds; }
    nebula::ClipstralEngine &engine() { return m_engine; }
    nebula::BpeTokenizer &tokenizer() { return m_tokenizer; }
    nebula::MediaStore &store() { return m_store; }
    QImage thumbnailForMediaId(int64_t mediaId) const;
    QImage thumbnailForSectionId(int64_t sectionId) const;

    bool modelReady() const { return m_modelReady; }
    bool modelLoading() const { return m_modelLoading; }
    QString gpuName() const { return m_gpuName; }
    bool fp8Supported() const { return m_fp8Supported; }
    bool fp8Enabled() const { return m_fp8Enabled; }
    QString modelStatus() const { return m_modelStatus; }

    QString rootDir() const { return m_rootDir; }
    QVariantList libraries() const;
    bool autoWatchEnabled() const { return m_autoWatchEnabled; }
    int itemCount() const { return static_cast<int>(m_items.size()); }
    int matchingCount() const { return m_matchingCount; }
    QString searchQuery() const { return m_searchQuery; }
    QString similarSourceLabel() const { return m_similarSourceLabel; }
    QVariantList searchMatches() const;
    double searchThreshold() const { return m_searchThreshold; }
    double lastQueryMs() const { return m_lastQueryMs; }

    QString embeddingMode() const { return m_embeddingMode; }
    QString projectionMode() const { return m_projectionMode; }
    QString axisXExpr() const { return m_axisXExpr; }
    QString axisYExpr() const { return m_axisYExpr; }
    QString axisZExpr() const { return m_axisZExpr; }
    QString guidedTopic() const { return m_guidedTopic; }
    QVariantMap axisMeta() const { return m_axisMeta; }
    bool transcribeSpeech() const { return m_transcribeSpeech; }
    bool whisperAvailable() const { return !nebula::MediaIndexer::findWhisperExecutable().isEmpty(); }

    bool indexing() const { return m_indexing; }
    int indexCurrent() const { return m_indexCurrent; }
    int indexTotal() const { return m_indexTotal; }
    QString indexStage() const { return m_indexStage; }
    QString indexFile() const { return m_indexFile; }

    QVariantMap hoveredInfo() const { return m_hoveredInfo; }

    int inspectedIndex() const { return m_inspectedIndex; }
    QVariantMap inspectedVideoInfo() const;
    QVariantList inspectedSections() const;

    QVariantList gmmClusters() const;
    double gmmAicScore() const;
    int activeClusterId() const { return m_activeClusterId; }
    QVariantMap activeClusterInfo() const;
    QVariantList activeClusterMembers() const;

    int selectedCount() const { return m_selectedIds.size(); }
    QVariantList plannedMoves() const;
    QString planSummary() const;
    QVariantList duplicatePairs() const;
    bool canUndo() const { return m_store.undoableBatchCount() > 0; }
    bool canRedo() const { return m_store.redoableBatchCount() > 0; }

    QString statusBanner() const { return m_statusBanner; }
    bool statusIsError() const { return m_statusIsError; }

    bool llmEnabled() const { return m_llmConfig.enabled; }
    QString llmEndpoint() const { return m_llmConfig.endpoint; }
    QString llmModel() const { return m_llmConfig.model; }
    QString llmApiKey() const { return m_llmConfig.apiKey; }
    bool llmUseVision() const { return m_llmConfig.useVision; }
    QString llmStatus() const { return m_llmStatus; }
    bool llmConnected() const { return m_llmConnected; }
    QStringList llmAvailableModels() const { return m_llmAvailableModels; }
    bool relabeling() const { return m_relabeling; }

    // Setters & QML invokables
    void setFp8Enabled(bool enabled);
    void setLlmEnabled(bool enabled);
    void setLlmEndpoint(const QString &endpoint);
    void setLlmModel(const QString &model);
    void setLlmApiKey(const QString &apiKey);
    void setLlmUseVision(bool useVision);
    void setSearchQuery(const QString &query);
    void setSearchThreshold(double threshold);
    void setEmbeddingMode(const QString &mode);
    void setAutoWatchEnabled(bool enabled);
    void setTranscribeSpeech(bool enabled);
    void setHoveredIndex(int index);
    void setHoveredSectionIndex(int sectionIdx);
    void setSelectedIds(const QList<int64_t> &ids);

    Q_INVOKABLE void loadModelAsync();
    Q_INVOKABLE void pickAndIndexFolder();
    Q_INVOKABLE void openDirectory(const QString &dirPath, bool startIndexIfEmpty = true);
    Q_INVOKABLE void switchLibrary(const QString &rootDir);
    Q_INVOKABLE void removeLibrary(const QString &rootDir);
    Q_INVOKABLE void clearCurrentLibrary();
    Q_INVOKABLE void startIndexing(bool forceReindex = false);
    Q_INVOKABLE void cancelIndexing();
    Q_INVOKABLE void recomputeLayoutNow();
    Q_INVOKABLE void applyCustomAxes(const QString &xExpr, const QString &yExpr, const QString &zExpr);
    Q_INVOKABLE void applyGuidedUmap(const QString &topicExpr);
    Q_INVOKABLE void useUmapProjection();
    Q_INVOKABLE void clearCache();
    Q_INVOKABLE void testLlmConnection();
    Q_INVOKABLE void relabelClustersAsync(bool useLlm = true);
    Q_INVOKABLE void relabelInspectedSnakeWithLlm();
    Q_INVOKABLE void cancelRelabeling();
    Q_INVOKABLE void findSimilarToMedia(int index);
    Q_INVOKABLE void findSimilarToSection(int mediaIndex, int sectionIndex);
    Q_INVOKABLE void clearSearch();
    Q_INVOKABLE void openMedia(int index, double startSecOverride = -1.0);
    Q_INVOKABLE void openMediaById(qint64 mediaId, double startSecOverride = -1.0);

    // 4D Snake blow-up actions
    Q_INVOKABLE void inspectVideoSnake(int index);
    Q_INVOKABLE void inspectVideoSnakeById(qint64 mediaId);
    Q_INVOKABLE void closeSnakeInspection();
    Q_INVOKABLE void openSnakeSection(int sectionIdx);

    // GMM + AIC cluster folder UI actions
    Q_INVOKABLE void openClusterFolder(int clusterId);
    Q_INVOKABLE void closeClusterFolder();
    Q_INVOKABLE void previewMoveClusterToDisk(int clusterId);
    Q_INVOKABLE void renameCluster(int clusterId, const QString &newLabel);
    Q_INVOKABLE void mergeClusters(int srcClusterId, int dstClusterId);
    Q_INVOKABLE void exportClusterPlaylist(int clusterId, bool launchPlayer = false);
    Q_INVOKABLE void exportSearchPlaylist(bool launchPlayer = false);
    Q_INVOKABLE void exportClusterSymlinks(int clusterId);
    Q_INVOKABLE void exportSelectionSymlinks(const QString &folderName);

    // Near-duplicate scanner
    Q_INVOKABLE void scanDuplicates(double minSimilarity = 0.94);
    Q_INVOKABLE void clearDuplicates();

    Q_INVOKABLE void toggleSelection(int index);
    Q_INVOKABLE void clearSelection();
    Q_INVOKABLE void selectMatching();

    // Organizer mode actions
    Q_INVOKABLE void previewAutoClusters(int k = 0);
    Q_INVOKABLE void previewPromptBuckets(const QString &commaOrLineSeparatedPrompts, double minScore = 0.28);
    Q_INVOKABLE void previewMoveSelection(const QString &folderName);
    Q_INVOKABLE void clearPlan();
    Q_INVOKABLE void applyPlan();
    Q_INVOKABLE void undoMove();
    Q_INVOKABLE void redoMove();
    Q_INVOKABLE void dismissBanner();

    static QString defaultModelDir();
    static QString defaultDbPath();
    static QString formatDuration(double seconds);

signals:
    void engineChanged();
    void libraryChanged();
    void librariesChanged();
    void autoWatchChanged();
    void searchResultsChanged();
    void embeddingModeChanged();
    void layoutModeChanged();
    void transcribeSpeechChanged();
    void indexingChanged();
    void hoveredChanged();
    void snakeChanged();
    void clustersChanged();
    void activeClusterChanged();
    void selectionChanged();
    void planChanged();
    void duplicatesChanged();
    void historyChanged();
    void statusBannerChanged();
    void llmConfigChanged();
    void relabelingChanged();

private:
    void reloadLibraryFromStore(bool allowAutoLayout = true);
    bool needsAutoLayout() const;
    bool hasGenericClusterLabels() const;
    void upgradeClusterLabelsIfReady();
    void rebuildClustersFallback();
    void recomputeSearchScores();
    void refreshHoveredInfo();
    void syncDirectoryWatcher();
    void recomputeClusterBoundsFromItems();
    void setBanner(const QString &text, bool isError = false);

    QString m_dbPath;
    QString m_modelDir;
    FilePicker *m_picker = nullptr;
    bool m_ownsPicker = false;

    nebula::ClipstralEngine m_engine;
    nebula::BpeTokenizer m_tokenizer;
    nebula::MediaStore m_store;

    bool m_modelReady = false;
    bool m_modelLoading = false;
    QString m_gpuName;
    bool m_fp8Supported = false;
    bool m_fp8Enabled = true;
    QString m_modelStatus;

    QString m_rootDir;
    std::vector<nebula::MediaItem> m_items;
    std::vector<nebula::ClusterInfo> m_clusters;
    std::vector<float> m_matchScores;
    std::vector<bool> m_matchFlags;
    std::vector<QString> m_matchSnippets;
    std::vector<double> m_matchTimestamps;
    int m_matchingCount = 0;

    QString m_searchQuery;
    QString m_similarSourceLabel;
    int64_t m_similarSourceId = -1;
    std::vector<float> m_lastQueryEmbed;
    std::vector<float> m_negativeQueryEmbed;
    QStringList m_positiveTerms;
    QStringList m_negativeTerms;
    double m_searchThreshold = 0.28;
    double m_lastQueryMs = 0.0;

    QString m_embeddingMode = "combined";
    QString m_projectionMode = "umap"; // "umap", "axes", or "guided"
    QString m_axisXExpr = "Length";
    QString m_axisYExpr = "comedic";
    QString m_axisZExpr = "calm";
    QString m_guidedTopic;
    QVariantMap m_axisMeta;
    bool m_transcribeSpeech = true; // Whisper on by default
    bool m_autoWatchEnabled = true;
    QFileSystemWatcher m_fsWatcher;
    QTimer m_watchDebounce;

    bool m_indexing = false;
    int m_indexCurrent = 0;
    int m_indexTotal = 0;
    QString m_indexStage;
    QString m_indexFile;
    std::atomic<bool> m_cancelIndex{false};
    std::atomic<bool> m_cancelLabel{false};
    std::thread m_workerThread;
    std::thread m_loaderThread;
    std::thread m_labelThread;

    nebula::LlmConfig m_llmConfig;
    QString m_llmStatus;
    bool m_llmConnected = false;
    QStringList m_llmAvailableModels;
    bool m_relabeling = false;

    int m_hoveredIndex = -1;
    int m_hoveredSectionIndex = -1;
    QVariantMap m_hoveredInfo;

    int m_inspectedIndex = -1;
    int m_activeClusterId = -1;

    QSet<int64_t> m_selectedIds;
    nebula::MovePlan m_plan;
    std::vector<nebula::DuplicatePair> m_duplicates;

    QString m_statusBanner;
    bool m_statusIsError = false;
    bool m_inAutoLayout = false;
};
