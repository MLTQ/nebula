#include "backend.h"
#include "portalfilepicker.h"

#include <QDesktopServices>
#include <QDir>
#include <QFileInfo>
#include <QMetaObject>
#include <QProcess>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QUrl>

#include <algorithm>
#include <chrono>
#include <cmath>

namespace {

float dotProduct(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty())
        return 0.0f;
    float s = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        s += a[i] * b[i];
    return s;
}

QString clusterHexColor(int clusterId) {
    static const char *palette[] = {
        "#38bdf8", "#f472b6", "#34d399", "#fbbf24", "#a78bfa",
        "#fb7185", "#2dd4bf", "#fb923c", "#818cf8", "#a3e635",
    };
    if (clusterId < 0)
        return "#64748b";
    return QString::fromLatin1(palette[clusterId % 10]);
}

QString longestCommonDirectory(const std::vector<nebula::MediaItem> &items) {
    if (items.empty())
        return {};
    QStringList common = QDir::cleanPath(items.front().folder).split('/', Qt::SkipEmptyParts);
    for (size_t i = 1; i < items.size() && !common.isEmpty(); ++i) {
        QStringList parts = QDir::cleanPath(items[i].folder).split('/', Qt::SkipEmptyParts);
        int keep = 0;
        const int lim = std::min(common.size(), parts.size());
        while (keep < lim && common[keep] == parts[keep])
            ++keep;
        common = common.mid(0, keep);
    }
    if (common.isEmpty())
        return {};
    return QStringLiteral("/") + common.join('/');
}

} // namespace

Backend::Backend(const QString &dbPath, const QString &modelDir, FilePicker *picker, QObject *parent)
    : QObject(parent),
      m_dbPath(dbPath.isEmpty() ? defaultDbPath() : dbPath),
      m_modelDir(modelDir.isEmpty() ? defaultModelDir() : modelDir),
      m_picker(picker),
      m_transcribeSpeech(!nebula::MediaIndexer::findWhisperExecutable().isEmpty()) {
    if (!m_picker) {
        m_picker = new PortalFilePicker(this);
        m_ownsPicker = true;
    }

    auto gpu = nebula::ClipstralEngine::detectBestGpu();
    if (gpu.deviceIndex >= 0) {
        m_gpuName = QString::fromStdString(gpu.name);
        m_fp8Supported = gpu.supportsFp8;
        m_fp8Enabled = gpu.supportsFp8;
    } else {
        m_gpuName = tr("No CUDA GPU detected");
        m_fp8Supported = false;
        m_fp8Enabled = false;
    }

    QString dbErr;
    if (!m_store.open(m_dbPath, dbErr)) {
        setBanner(tr("Failed to open library database: %1").arg(dbErr), true);
    } else {
        // Restore persisted LLM labeling configuration (with NEBULA_LLM_URL env fallback)
        const QString envUrl = qEnvironmentVariable("NEBULA_LLM_URL");
        m_llmConfig.enabled = (m_store.getSetting("llm_enabled", envUrl.isEmpty() ? "0" : "1") == "1");
        m_llmConfig.endpoint = m_store.getSetting("llm_endpoint", envUrl.isEmpty() ? "http://127.0.0.1:8080/v1" : envUrl);
        m_llmConfig.model = m_store.getSetting("llm_model", qEnvironmentVariable("NEBULA_LLM_MODEL"));
        m_llmConfig.apiKey = m_store.getSetting("llm_api_key", qEnvironmentVariable("NEBULA_LLM_API_KEY"));
        m_llmConfig.useVision = (m_store.getSetting("llm_use_vision", "1") != "0");

        const QString savedRoot = m_store.getSetting("last_root_dir");
        if (!savedRoot.isEmpty() && QFileInfo::exists(savedRoot) && QFileInfo(savedRoot).isDir())
            m_rootDir = QDir::cleanPath(savedRoot);
        reloadLibraryFromStore();
    }
}

Backend::~Backend() {
    m_cancelIndex.store(true);
    m_cancelLabel.store(true);
    if (m_workerThread.joinable())
        m_workerThread.join();
    if (m_labelThread.joinable())
        m_labelThread.join();
    if (m_loaderThread.joinable())
        m_loaderThread.join();
}

QImage Backend::thumbnailForMediaId(int64_t mediaId) const {
    for (const auto &it : m_items) {
        if (it.id == mediaId && !it.thumbnailJpg.isEmpty()) {
            QImage img;
            img.loadFromData(it.thumbnailJpg);
            return img;
        }
    }
    return {};
}

QImage Backend::thumbnailForSectionId(int64_t sectionId) const {
    for (const auto &it : m_items) {
        for (const auto &sec : it.sections) {
            if (sec.id == sectionId && !sec.thumbnailJpg.isEmpty()) {
                QImage img;
                img.loadFromData(sec.thumbnailJpg);
                return img;
            }
        }
    }
    return {};
}

QString Backend::defaultModelDir() {
    const QString env = qEnvironmentVariable("NEBULA_MODEL_DIR");
    if (!env.isEmpty())
        return env;
    return QDir::homePath() + "/.cache/nebula/models/Mistral-Multimodal-Embed-1B";
}

QString Backend::defaultDbPath() {
    const QString base = QStandardPaths::writableLocation(QStandardPaths::AppDataLocation);
    return (base.isEmpty() ? (QDir::homePath() + "/.local/share/nebula") : base) + "/library.db";
}

QString Backend::formatDuration(double seconds) {
    if (seconds < 0.0)
        return {};
    int total = static_cast<int>(std::llround(seconds));
    int h = total / 3600;
    int m = (total % 3600) / 60;
    int s = total % 60;
    if (h > 0)
        return QString("%1:%2:%3").arg(h).arg(m, 2, 10, QChar('0')).arg(s, 2, 10, QChar('0'));
    return QString("%1:%2").arg(m).arg(s, 2, 10, QChar('0'));
}

void Backend::loadModelAsync() {
    if (m_modelReady || m_modelLoading)
        return;

    m_modelLoading = true;
    m_modelStatus = tr("Loading Clipstral 1.24B onto %1...").arg(m_gpuName);
    emit engineChanged();

    if (m_loaderThread.joinable())
        m_loaderThread.join();

    const QString dir = m_modelDir;
    const auto prec = m_fp8Enabled ? nebula::Precision::FP8 : nebula::Precision::BF16;

    m_loaderThread = std::thread([this, dir, prec]() {
        QString tokErr;
        bool tokOk = m_tokenizer.load(dir + "/tokenizer.json", tokErr);
        std::string engErr;
        bool engOk = tokOk && m_engine.load(dir.toStdString(), prec, engErr);

        QMetaObject::invokeMethod(this, [this, tokOk, engOk, tokErr, engErr]() {
            m_modelLoading = false;
            m_modelReady = tokOk && engOk;
            if (m_modelReady) {
                auto g = m_engine.gpuInfo();
                m_gpuName = QString::fromStdString(g.name);
                m_fp8Supported = g.supportsFp8;
                m_fp8Enabled = (m_engine.precision() == nebula::Precision::FP8);
                m_modelStatus = tr("Clipstral ready (%1 · %2)")
                    .arg(m_gpuName, m_fp8Enabled ? "FP8" : "BF16");
                upgradeClusterLabelsIfReady();
                if (!m_searchQuery.trimmed().isEmpty())
                    setSearchQuery(m_searchQuery);
            } else {
                const QString err = !tokOk ? tokErr : QString::fromStdString(engErr);
                m_modelStatus = tr("Model unavailable: %1").arg(err);
                setBanner(m_modelStatus, true);
            }
            emit engineChanged();
        }, Qt::QueuedConnection);
    });
}

void Backend::setFp8Enabled(bool enabled) {
    if (!m_fp8Supported)
        enabled = false;
    if (m_fp8Enabled == enabled)
        return;
    m_fp8Enabled = enabled;
    if (m_modelReady) {
        m_engine.setPrecision(enabled ? nebula::Precision::FP8 : nebula::Precision::BF16);
        m_modelStatus = tr("Clipstral ready (%1 · %2)")
            .arg(m_gpuName, m_fp8Enabled ? "FP8" : "BF16");
    }
    emit engineChanged();
}

void Backend::pickAndIndexFolder() {
    if (!m_picker)
        return;
    QString start = m_rootDir.isEmpty() ? QDir::homePath() : m_rootDir;
    m_picker->pickDirectory(tr("Choose media folder"), start, [this](const QString &picked) {
        if (!picked.isEmpty())
            openDirectory(picked, true);
    });
}

void Backend::openDirectory(const QString &dirPath, bool startIndexIfEmpty) {
    QFileInfo fi(dirPath);
    if (!fi.exists() || !fi.isDir()) {
        setBanner(tr("Folder not found: %1").arg(dirPath), true);
        return;
    }
    m_rootDir = QDir::cleanPath(fi.absoluteFilePath());
    m_store.setSetting("last_root_dir", m_rootDir);
    m_selectedIds.clear();
    m_inspectedIndex = -1;
    m_activeClusterId = -1;
    m_plan = {};
    emit selectionChanged();
    emit snakeChanged();
    emit activeClusterChanged();
    emit planChanged();
    reloadLibraryFromStore();
    if (startIndexIfEmpty && m_items.empty())
        startIndexing(false);
}

void Backend::startIndexing(bool forceReindex) {
    if (m_indexing)
        return;
    if (m_rootDir.isEmpty()) {
        pickAndIndexFolder();
        return;
    }
    if (!m_modelReady) {
        setBanner(tr("Clipstral model is still loading—try again in a moment."), false);
        loadModelAsync();
        return;
    }

    if (m_workerThread.joinable())
        m_workerThread.join();

    m_cancelIndex.store(false);
    m_indexing = true;
    m_indexCurrent = 0;
    m_indexTotal = 0;
    m_indexStage = tr("Scanning...");
    m_indexFile.clear();
    emit indexingChanged();

    nebula::IndexOptions opts;
    opts.transcribeSpeech = m_transcribeSpeech;
    opts.forceReindex = forceReindex;
    const QString dir = m_rootDir;

    m_workerThread = std::thread([this, dir, opts]() {
        nebula::MediaIndexer indexer(m_engine, m_tokenizer, m_store);
        QString err;
        nebula::IndexProgress finalProg;
        bool ok = indexer.indexDirectory(
            dir, opts, m_cancelIndex,
            [this, &finalProg](const nebula::IndexProgress &p) {
                finalProg = p;
                QMetaObject::invokeMethod(this, [this, p]() {
                    m_indexCurrent = p.current;
                    m_indexTotal = p.total;
                    m_indexStage = p.stage;
                    m_indexFile = p.currentFile;
                    emit indexingChanged();
                    if (p.layoutUpdated)
                        reloadLibraryFromStore(false);
                }, Qt::QueuedConnection);
            },
            err);

        QMetaObject::invokeMethod(this, [this, ok, err, finalProg]() {
            m_indexing = false;
            emit indexingChanged();
            reloadLibraryFromStore();
            if (ok) {
                setBanner(tr("Indexed %1 new, %2 cached (%3 total · %4 GMM clusters)")
                              .arg(finalProg.indexed)
                              .arg(finalProg.skipped)
                              .arg(m_items.size())
                              .arg(m_clusters.size()),
                          false);
                if (m_llmConfig.enabled && !m_clusters.empty())
                    relabelClustersAsync(true);
            } else if (err != "Cancelled") {
                setBanner(tr("Indexing failed: %1").arg(err), true);
            } else {
                setBanner(tr("Indexing cancelled."), false);
            }
        }, Qt::QueuedConnection);
    });
}

void Backend::cancelIndexing() {
    m_cancelIndex.store(true);
}

void Backend::recomputeLayoutNow() {
    if (m_indexing || m_items.empty())
        return;
    nebula::MediaIndexer indexer(m_engine, m_tokenizer, m_store);
    QString err;
    if (indexer.recomputeLayout(m_rootDir, m_embeddingMode, err)) {
        reloadLibraryFromStore(false);
        setBanner(tr("Recomputed 3D UMAP & %1 GMM-AIC clusters for %2 items.")
                      .arg(m_clusters.size())
                      .arg(m_items.size()),
                  false);
    } else if (!err.isEmpty()) {
        setBanner(tr("Layout failed: %1").arg(err), true);
    }
}

void Backend::clearCache() {
    if (m_indexing) {
        setBanner(tr("Cancel indexing before clearing the cache."), false);
        return;
    }
    if (!m_store.clearAll()) {
        setBanner(tr("Failed to clear library cache."), true);
        return;
    }

    m_rootDir.clear();
    m_items.clear();
    m_clusters.clear();
    m_selectedIds.clear();
    m_inspectedIndex = -1;
    m_activeClusterId = -1;
    m_hoveredIndex = -1;
    m_hoveredSectionIndex = -1;
    m_plan = {};
    m_searchQuery.clear();
    m_lastQueryEmbed.clear();
    m_lastQueryMs = 0.0;
    m_matchScores.clear();
    m_matchFlags.clear();
    m_matchSnippets.clear();
    m_matchTimestamps.clear();
    m_matchingCount = 0;

    emit libraryChanged();
    emit clustersChanged();
    emit snakeChanged();
    emit activeClusterChanged();
    emit selectionChanged();
    emit planChanged();
    emit historyChanged();
    emit searchResultsChanged();
    refreshHoveredInfo();
    setBanner(tr("Library cache cleared. Pick a media folder to index."), false);
}

void Backend::setLlmEnabled(bool enabled) {
    if (m_llmConfig.enabled == enabled)
        return;
    m_llmConfig.enabled = enabled;
    m_store.setSetting("llm_enabled", enabled ? "1" : "0");
    emit llmConfigChanged();
}

void Backend::setLlmEndpoint(const QString &endpoint) {
    const QString trimmed = endpoint.trimmed();
    if (m_llmConfig.endpoint == trimmed)
        return;
    m_llmConfig.endpoint = trimmed;
    m_llmConnected = false;
    m_store.setSetting("llm_endpoint", trimmed);
    emit llmConfigChanged();
}

void Backend::setLlmModel(const QString &model) {
    const QString trimmed = model.trimmed();
    if (m_llmConfig.model == trimmed)
        return;
    m_llmConfig.model = trimmed;
    m_store.setSetting("llm_model", trimmed);
    emit llmConfigChanged();
}

void Backend::setLlmApiKey(const QString &apiKey) {
    if (m_llmConfig.apiKey == apiKey)
        return;
    m_llmConfig.apiKey = apiKey;
    m_store.setSetting("llm_api_key", apiKey);
    emit llmConfigChanged();
}

void Backend::setLlmUseVision(bool useVision) {
    if (m_llmConfig.useVision == useVision)
        return;
    m_llmConfig.useVision = useVision;
    m_store.setSetting("llm_use_vision", useVision ? "1" : "0");
    emit llmConfigChanged();
}

void Backend::testLlmConnection() {
    if (m_relabeling)
        return;
    if (m_labelThread.joinable())
        m_labelThread.join();

    m_llmStatus = tr("Testing connection...");
    emit llmConfigChanged();

    const nebula::LlmConfig cfg = m_llmConfig;
    m_labelThread = std::thread([this, cfg]() {
        auto res = nebula::SemanticLabeler::testLlmConnection(cfg);
        QMetaObject::invokeMethod(this, [this, res]() {
            m_llmConnected = res.ok;
            m_llmAvailableModels = res.availableModels;
            if (res.ok) {
                if (m_llmConfig.model.trimmed().isEmpty() && !res.detectedModel.isEmpty() && res.detectedModel != "default") {
                    m_llmConfig.model = res.detectedModel;
                    m_store.setSetting("llm_model", m_llmConfig.model);
                }
                m_llmStatus = tr("Connected · %1 (%2 ms)")
                                  .arg(res.detectedModel)
                                  .arg(int(std::llround(res.latencyMs)));
            } else {
                m_llmStatus = tr("Connection failed: %1").arg(res.error);
            }
            emit llmConfigChanged();
        }, Qt::QueuedConnection);
    });
}

void Backend::relabelClustersAsync(bool useLlm) {
    if (m_indexing || m_relabeling) {
        setBanner(tr("Finish indexing or relabeling first."), false);
        return;
    }
    if (m_items.empty() || m_clusters.empty()) {
        setBanner(tr("No clusters to label yet."), false);
        return;
    }
    if (m_labelThread.joinable())
        m_labelThread.join();

    m_cancelLabel.store(false);
    m_relabeling = true;
    emit relabelingChanged();

    const QString rootDir = m_rootDir;
    const QString embMode = m_embeddingMode;
    nebula::LlmConfig cfg = m_llmConfig;
    cfg.enabled = useLlm && m_llmConfig.enabled;

    setBanner(cfg.enabled ? tr("Labeling clusters with local LLM...") : tr("Computing fine-grained TF-IDF & visual labels..."), false);

    m_labelThread = std::thread([this, rootDir, embMode, cfg]() {
        nebula::MediaIndexer indexer(m_engine, m_tokenizer, m_store);
        QString err;
        int labeledCount = 0;
        bool ok = indexer.relabelClustersFromEmbeddings(
            rootDir, embMode, err, cfg.enabled ? &cfg : nullptr, &m_cancelLabel,
            [this, &labeledCount](int done, int total, const QString &latestLabel) {
                labeledCount = done;
                QMetaObject::invokeMethod(this, [this, done, total, latestLabel]() {
                    reloadLibraryFromStore(false);
                    setBanner(tr("AI labeling cluster %1/%2: %3").arg(done).arg(total).arg(latestLabel), false);
                }, Qt::QueuedConnection);
            });

        QMetaObject::invokeMethod(this, [this, ok, err, cfg, labeledCount]() {
            m_relabeling = false;
            emit relabelingChanged();
            reloadLibraryFromStore(false);
            if (m_cancelLabel.load()) {
                setBanner(tr("Relabeling cancelled."), false);
            } else if (ok) {
                if (cfg.enabled && labeledCount > 0) {
                    m_llmConnected = true;
                    m_llmStatus = tr("Labeled %1 clusters via LLM").arg(labeledCount);
                    emit llmConfigChanged();
                    setBanner(tr("Upgraded %1 clusters with fine-grained AI labels.").arg(m_clusters.size()), false);
                } else {
                    setBanner(tr("Upgraded %1 clusters & 4D snakes with c-TF-IDF + fine-grained taxonomy.").arg(m_clusters.size()), false);
                }
            } else {
                setBanner(tr("Relabeling failed: %1").arg(err), true);
            }
        }, Qt::QueuedConnection);
    });
}

void Backend::relabelInspectedSnakeWithLlm() {
    if (m_relabeling || m_indexing)
        return;
    if (m_inspectedIndex < 0 || m_inspectedIndex >= static_cast<int>(m_items.size()))
        return;
    if (!m_llmConfig.enabled) {
        setBanner(tr("Enable a local LLM endpoint in AI Labels first."), false);
        return;
    }
    if (m_labelThread.joinable())
        m_labelThread.join();

    const nebula::MediaItem itemCopy = m_items[m_inspectedIndex];
    const nebula::LlmConfig cfg = m_llmConfig;
    m_cancelLabel.store(false);
    m_relabeling = true;
    emit relabelingChanged();
    setBanner(tr("AI labeling %1 sections for %2...").arg(itemCopy.sections.size()).arg(itemCopy.filename), false);

    m_labelThread = std::thread([this, itemCopy, cfg]() {
        nebula::SemanticLabeler labeler(&m_engine, &m_tokenizer, &m_store);
        std::vector<QString> newLabels;
        QString err;
        bool ok = labeler.labelVideoSectionsWithLlm(itemCopy, cfg, newLabels, err, m_cancelLabel);
        if (ok && newLabels.size() == itemCopy.sections.size()) {
            std::vector<int64_t> secIds;
            secIds.reserve(itemCopy.sections.size());
            for (const auto &s : itemCopy.sections)
                secIds.push_back(s.id);
            m_store.updateSectionLabels(secIds, newLabels);
        }

        QMetaObject::invokeMethod(this, [this, ok, err, fname = itemCopy.filename]() {
            m_relabeling = false;
            emit relabelingChanged();
            if (ok) {
                reloadLibraryFromStore(false);
                setBanner(tr("Updated 4D snake chapter labels for %1.").arg(fname), false);
            } else if (!m_cancelLabel.load()) {
                setBanner(tr("AI section labeling failed: %1").arg(err), true);
            }
        }, Qt::QueuedConnection);
    });
}

void Backend::cancelRelabeling() {
    m_cancelLabel.store(true);
}

void Backend::setSearchQuery(const QString &query) {
    m_searchQuery = query;
    const QString trimmed = query.trimmed();
    if (trimmed.isEmpty()) {
        m_lastQueryEmbed.clear();
        m_lastQueryMs = 0.0;
        recomputeSearchScores();
        return;
    }

    if (m_modelReady) {
        auto t0 = std::chrono::steady_clock::now();
        m_lastQueryEmbed = m_engine.encodeText(m_tokenizer.encode(trimmed));
        auto t1 = std::chrono::steady_clock::now();
        m_lastQueryMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
        m_lastQueryEmbed.clear();
        m_lastQueryMs = 0.0;
    }
    recomputeSearchScores();
}

void Backend::clearSearch() {
    setSearchQuery({});
}

void Backend::setSearchThreshold(double threshold) {
    threshold = std::clamp(threshold, 0.05, 0.85);
    if (std::fabs(m_searchThreshold - threshold) < 1e-4)
        return;
    m_searchThreshold = threshold;
    recomputeSearchScores();
}

void Backend::setEmbeddingMode(const QString &mode) {
    if (mode != "combined" && mode != "visual" && mode != "transcript")
        return;
    if (m_embeddingMode == mode)
        return;
    m_embeddingMode = mode;
    emit embeddingModeChanged();

    if (!m_items.empty()) {
        nebula::MediaIndexer indexer(m_engine, m_tokenizer, m_store);
        QString err;
        if (indexer.recomputeLayout(m_rootDir, m_embeddingMode, err)) {
            reloadLibraryFromStore();
        }
    }
}

void Backend::setTranscribeSpeech(bool enabled) {
    if (m_transcribeSpeech != enabled) {
        m_transcribeSpeech = enabled;
        emit transcribeSpeechChanged();
    }
}

void Backend::recomputeSearchScores() {
    const size_t n = m_items.size();
    m_matchScores.assign(n, 0.0f);
    m_matchFlags.assign(n, false);
    m_matchSnippets.assign(n, {});
    m_matchTimestamps.assign(n, -1.0);
    m_matchingCount = 0;

    const QString qTrim = m_searchQuery.trimmed();
    if (qTrim.isEmpty()) {
        emit searchResultsChanged();
        refreshHoveredInfo();
        return;
    }

    const QString qLower = qTrim.toLower();
    const bool hasEmbed = (m_lastQueryEmbed.size() == nebula::ClipstralEngine::kEmbedDim);

    for (size_t i = 0; i < n; ++i) {
        const auto &it = m_items[i];
        float bestScore = -1.0f;
        QString bestSnippet;
        double bestTs = -1.0;

        if (hasEmbed) {
            auto calText = [](float raw) { return std::max(0.0f, (raw - 0.18f) / 0.82f); };

            if (!it.visualEmbed.empty())
                bestScore = std::max(bestScore, dotProduct(m_lastQueryEmbed, it.visualEmbed));
            if (!it.textEmbed.empty())
                bestScore = std::max(bestScore, calText(dotProduct(m_lastQueryEmbed, it.textEmbed)));
            if (!it.combinedEmbed.empty())
                bestScore = std::max(bestScore, dotProduct(m_lastQueryEmbed, it.combinedEmbed) - 0.06f);

            float bestChunkScore = -1.0f;
            for (const auto &ch : it.chunks) {
                float cs = calText(dotProduct(m_lastQueryEmbed, ch.embed));
                if (ch.text.toLower().contains(qLower))
                    cs = std::max(cs + 0.16f, 0.48f);
                if (cs > bestChunkScore) {
                    bestChunkScore = cs;
                    bestSnippet = ch.text;
                    bestTs = ch.startSec;
                }
            }
            if (bestChunkScore > bestScore)
                bestScore = bestChunkScore;

            // Also score per-section 4D snake embeddings so a brief scene inside a long video matches!
            for (const auto &sec : it.sections) {
                float ss = std::max(
                    dotProduct(m_lastQueryEmbed, sec.visualEmbed),
                    dotProduct(m_lastQueryEmbed, sec.combinedEmbed) - 0.06f);
                if (ss > bestScore) {
                    bestScore = ss;
                    if (bestTs < 0.0) {
                        bestTs = sec.startSec;
                        bestSnippet = !sec.snippet.isEmpty() ? sec.snippet : sec.semanticLabel;
                    }
                }
            }
        } else {
            if (it.filename.toLower().contains(qLower))
                bestScore = 0.55f;
            for (const auto &ch : it.chunks) {
                if (ch.text.toLower().contains(qLower)) {
                    bestScore = 0.65f;
                    bestSnippet = ch.text;
                    bestTs = ch.startSec;
                    break;
                }
            }
        }

        if (it.filename.toLower().contains(qLower))
            bestScore = std::max(bestScore, float(m_searchThreshold) + 0.12f);

        m_matchScores[i] = std::max(0.0f, bestScore);
        bool match = (m_matchScores[i] >= float(m_searchThreshold));
        m_matchFlags[i] = match;
        m_matchSnippets[i] = bestSnippet;
        m_matchTimestamps[i] = bestTs;
        if (match)
            ++m_matchingCount;
    }

    emit searchResultsChanged();
    refreshHoveredInfo();
}

void Backend::setHoveredIndex(int index) {
    if (m_hoveredIndex == index && m_hoveredSectionIndex < 0)
        return;
    m_hoveredIndex = index;
    if (index >= 0)
        m_hoveredSectionIndex = -1;
    refreshHoveredInfo();
}

void Backend::setHoveredSectionIndex(int sectionIdx) {
    if (m_hoveredSectionIndex == sectionIdx)
        return;
    m_hoveredSectionIndex = sectionIdx;
    if (sectionIdx >= 0)
        m_hoveredIndex = -1;
    refreshHoveredInfo();
}

void Backend::refreshHoveredInfo() {
    QVariantMap info;

    // Hovering a 4D Snake frame section takes priority while blown up!
    if (m_inspectedIndex >= 0 && m_inspectedIndex < static_cast<int>(m_items.size()) &&
        m_hoveredSectionIndex >= 0) {
        const auto &it = m_items[m_inspectedIndex];
        if (m_hoveredSectionIndex < static_cast<int>(it.sections.size())) {
            const auto &sec = it.sections[m_hoveredSectionIndex];
            info["valid"] = true;
            info["isSection"] = true;
            info["sectionIndex"] = sec.sectionIndex;
            info["filename"] = tr("Section %1 of %2 · %3")
                .arg(sec.sectionIndex + 1)
                .arg(it.sections.size())
                .arg(it.filename);
            info["folder"] = sec.semanticLabel;
            info["duration"] = QString("%1 – %2")
                .arg(formatDuration(sec.startSec), formatDuration(sec.endSec));
            info["resolution"] = tr("Embedded as: %1").arg(sec.semanticLabel);
            info["hasScore"] = true;
            info["score"] = double(sec.labelScore);
            info["isMatch"] = true;
            info["selected"] = false;
            info["snippet"] = sec.snippet;
            info["timestamp"] = formatDuration(sec.startSec);
            m_hoveredInfo = info;
            emit hoveredChanged();
            return;
        }
    }

    if (m_hoveredIndex >= 0 && m_hoveredIndex < static_cast<int>(m_items.size())) {
        const auto &it = m_items[m_hoveredIndex];
        info["valid"] = true;
        info["isSection"] = false;
        info["index"] = m_hoveredIndex;
        info["filename"] = it.filename;
        info["path"] = it.path;
        info["folder"] = !it.clusterLabel.isEmpty() ? it.clusterLabel : QFileInfo(it.folder).fileName();
        info["duration"] = formatDuration(it.durationSec);
        info["resolution"] = (it.width > 0 && it.height > 0)
            ? QString("%1×%2").arg(it.width).arg(it.height)
            : QString();
        info["mediaType"] = it.mediaType;
        info["sectionCount"] = static_cast<int>(it.sections.size());
        info["clusterId"] = it.clusterId;
        info["clusterProb"] = double(it.clusterProb);
        info["selected"] = m_selectedIds.contains(it.id);

        const bool hasQuery = !m_searchQuery.trimmed().isEmpty();
        info["hasScore"] = hasQuery;
        info["score"] = hasQuery && m_hoveredIndex < static_cast<int>(m_matchScores.size())
            ? double(m_matchScores[m_hoveredIndex])
            : 0.0;
        info["isMatch"] = hasQuery && m_hoveredIndex < static_cast<int>(m_matchFlags.size())
            ? m_matchFlags[m_hoveredIndex]
            : false;

        QString snippet = (m_hoveredIndex < static_cast<int>(m_matchSnippets.size()))
            ? m_matchSnippets[m_hoveredIndex]
            : QString();
        double ts = (m_hoveredIndex < static_cast<int>(m_matchTimestamps.size()))
            ? m_matchTimestamps[m_hoveredIndex]
            : -1.0;
        if (snippet.isEmpty())
            snippet = it.transcriptPreview;
        info["snippet"] = snippet.left(180);
        info["timestamp"] = ts >= 0.0 ? formatDuration(ts) : QString();
    } else {
        info["valid"] = false;
    }
    m_hoveredInfo = info;
    emit hoveredChanged();
}

void Backend::openMedia(int index, double startSecOverride) {
    if (index < 0 || index >= static_cast<int>(m_items.size()))
        return;
    const auto &it = m_items[index];
    if (!QFileInfo::exists(it.path)) {
        setBanner(tr("File no longer exists: %1").arg(it.filename), true);
        return;
    }

    double ts = startSecOverride >= 0.0
        ? startSecOverride
        : ((index < static_cast<int>(m_matchTimestamps.size())) ? m_matchTimestamps[index] : -1.0);

    if (ts > 0.5 && it.mediaType == "video") {
        if (!QStandardPaths::findExecutable("mpv").isEmpty()) {
            QProcess::startDetached("mpv", {QString("--start=%1").arg(ts, 0, 'f', 1), it.path});
            return;
        }
        if (!QStandardPaths::findExecutable("vlc").isEmpty()) {
            QProcess::startDetached("vlc", {QString("--start-time=%1").arg(int(ts)), it.path});
            return;
        }
    }

    if (!QDesktopServices::openUrl(QUrl::fromLocalFile(it.path))) {
        QProcess::startDetached("xdg-open", {it.path});
    }
}

void Backend::openMediaById(qint64 mediaId, double startSecOverride) {
    for (int i = 0; i < static_cast<int>(m_items.size()); ++i) {
        if (m_items[i].id == mediaId) {
            openMedia(i, startSecOverride);
            return;
        }
    }
}

void Backend::inspectVideoSnake(int index) {
    if (index < 0 || index >= static_cast<int>(m_items.size())) {
        closeSnakeInspection();
        return;
    }
    if (m_items[index].sections.empty()) {
        // Fallback: if this is an image or an old DB item without sections, just open it
        openMedia(index);
        return;
    }
    m_activeClusterId = -1;
    m_inspectedIndex = index;
    m_hoveredIndex = -1;
    m_hoveredSectionIndex = -1;
    emit activeClusterChanged();
    emit snakeChanged();
    refreshHoveredInfo();
}

void Backend::inspectVideoSnakeById(qint64 mediaId) {
    for (int i = 0; i < static_cast<int>(m_items.size()); ++i) {
        if (m_items[i].id == mediaId) {
            inspectVideoSnake(i);
            return;
        }
    }
}

void Backend::closeSnakeInspection() {
    if (m_inspectedIndex < 0)
        return;
    m_inspectedIndex = -1;
    m_hoveredSectionIndex = -1;
    emit snakeChanged();
    refreshHoveredInfo();
}

void Backend::openSnakeSection(int sectionIdx) {
    if (m_inspectedIndex < 0 || m_inspectedIndex >= static_cast<int>(m_items.size()))
        return;
    const auto &secs = m_items[m_inspectedIndex].sections;
    if (sectionIdx < 0 || sectionIdx >= static_cast<int>(secs.size()))
        return;
    openMedia(m_inspectedIndex, secs[sectionIdx].startSec);
}

QVariantMap Backend::inspectedVideoInfo() const {
    QVariantMap m;
    if (m_inspectedIndex < 0 || m_inspectedIndex >= static_cast<int>(m_items.size())) {
        m["valid"] = false;
        return m;
    }
    const auto &it = m_items[m_inspectedIndex];
    m["valid"] = true;
    m["index"] = m_inspectedIndex;
    m["mediaId"] = static_cast<qint64>(it.id);
    m["filename"] = it.filename;
    m["duration"] = formatDuration(it.durationSec);
    m["clusterLabel"] = it.clusterLabel;
    m["sectionCount"] = static_cast<int>(it.sections.size());
    return m;
}

QVariantList Backend::inspectedSections() const {
    QVariantList list;
    if (m_inspectedIndex < 0 || m_inspectedIndex >= static_cast<int>(m_items.size()))
        return list;
    const auto &secs = m_items[m_inspectedIndex].sections;
    list.reserve(static_cast<int>(secs.size()));
    for (const auto &s : secs) {
        QVariantMap row;
        row["sectionId"] = static_cast<qint64>(s.id);
        row["sectionIndex"] = s.sectionIndex;
        row["startSec"] = s.startSec;
        row["endSec"] = s.endSec;
        row["timeRange"] = QString("%1–%2").arg(formatDuration(s.startSec), formatDuration(s.endSec));
        row["label"] = s.semanticLabel;
        row["score"] = double(s.labelScore);
        row["snippet"] = s.snippet;
        list.append(row);
    }
    return list;
}

QVariantList Backend::gmmClusters() const {
    QVariantList list;
    list.reserve(static_cast<int>(m_clusters.size()));
    for (const auto &c : m_clusters) {
        QVariantMap row;
        row["clusterId"] = c.clusterId;
        row["label"] = c.label;
        row["memberCount"] = c.memberCount;
        row["color"] = clusterHexColor(c.clusterId);
        row["aicScore"] = c.aicScore;
        list.append(row);
    }
    return list;
}

double Backend::gmmAicScore() const {
    return m_clusters.empty() ? 0.0 : m_clusters.front().aicScore;
}

void Backend::openClusterFolder(int clusterId) {
    if (clusterId < 0) {
        closeClusterFolder();
        return;
    }
    m_inspectedIndex = -1;
    m_activeClusterId = clusterId;
    emit snakeChanged();
    emit activeClusterChanged();
}

void Backend::closeClusterFolder() {
    if (m_activeClusterId < 0)
        return;
    m_activeClusterId = -1;
    emit activeClusterChanged();
}

QVariantMap Backend::activeClusterInfo() const {
    QVariantMap m;
    if (m_activeClusterId < 0) {
        m["valid"] = false;
        return m;
    }
    for (const auto &c : m_clusters) {
        if (c.clusterId == m_activeClusterId) {
            m["valid"] = true;
            m["clusterId"] = c.clusterId;
            m["label"] = c.label;
            m["memberCount"] = c.memberCount;
            m["color"] = clusterHexColor(c.clusterId);
            m["aicScore"] = c.aicScore;
            m["totalClusters"] = static_cast<int>(m_clusters.size());
            return m;
        }
    }
    m["valid"] = false;
    return m;
}

QVariantList Backend::activeClusterMembers() const {
    QVariantList list;
    if (m_activeClusterId < 0)
        return list;
    for (int i = 0; i < static_cast<int>(m_items.size()); ++i) {
        const auto &it = m_items[i];
        if (it.clusterId != m_activeClusterId)
            continue;
        QVariantMap row;
        row["index"] = i;
        row["mediaId"] = static_cast<qint64>(it.id);
        row["filename"] = it.filename;
        row["path"] = it.path;
        row["folder"] = QFileInfo(it.folder).fileName();
        row["duration"] = formatDuration(it.durationSec);
        row["resolution"] = (it.width > 0 && it.height > 0)
            ? QString("%1×%2").arg(it.width).arg(it.height) : QString();
        row["clusterProb"] = double(it.clusterProb);
        row["sectionCount"] = static_cast<int>(it.sections.size());
        row["snippet"] = it.transcriptPreview.left(140);
        // Collect top unique section labels for quick scanning in folder view
        QStringList tags;
        for (const auto &sec : it.sections) {
            if (!sec.semanticLabel.isEmpty() && !tags.contains(sec.semanticLabel))
                tags.append(sec.semanticLabel);
            if (tags.size() >= 3) break;
        }
        row["sectionTags"] = tags.join(" · ");
        list.append(row);
    }
    return list;
}

void Backend::previewMoveClusterToDisk(int clusterId) {
    QString folderName;
    for (const auto &c : m_clusters) {
        if (c.clusterId == clusterId) {
            folderName = c.label;
            break;
        }
    }
    if (folderName.isEmpty())
        folderName = QString("Cluster %1").arg(clusterId + 1);

    std::vector<int64_t> memberIds;
    for (const auto &it : m_items) {
        if (it.clusterId == clusterId)
            memberIds.push_back(it.id);
    }
    if (memberIds.empty())
        return;

    QString targetRoot = m_rootDir.isEmpty() ? QFileInfo(m_items.front().path).absolutePath() : m_rootDir;
    nebula::Organizer org(m_store);
    m_plan = org.planManualSelection(m_items, memberIds, targetRoot, folderName);
    emit planChanged();
    if (m_plan.moves.empty())
        setBanner(tr("All videos in \"%1\" are already in that folder.").arg(folderName), false);
}

void Backend::toggleSelection(int index) {
    if (index < 0 || index >= static_cast<int>(m_items.size()))
        return;
    int64_t id = m_items[index].id;
    if (m_selectedIds.contains(id))
        m_selectedIds.remove(id);
    else
        m_selectedIds.insert(id);
    emit selectionChanged();
    refreshHoveredInfo();
}

void Backend::setSelectedIds(const QList<int64_t> &ids) {
    m_selectedIds.clear();
    for (int64_t id : ids)
        m_selectedIds.insert(id);
    emit selectionChanged();
    refreshHoveredInfo();
}

void Backend::clearSelection() {
    if (m_selectedIds.isEmpty())
        return;
    m_selectedIds.clear();
    emit selectionChanged();
    refreshHoveredInfo();
}

void Backend::selectMatching() {
    m_selectedIds.clear();
    for (size_t i = 0; i < m_items.size(); ++i) {
        if (i < m_matchFlags.size() && m_matchFlags[i])
            m_selectedIds.insert(m_items[i].id);
    }
    emit selectionChanged();
    refreshHoveredInfo();
}

QVariantList Backend::plannedMoves() const {
    QVariantList list;
    list.reserve(static_cast<int>(m_plan.moves.size()));
    for (const auto &m : m_plan.moves) {
        QVariantMap row;
        row["filename"] = m.filename;
        row["bucket"] = m.bucketName;
        row["srcPath"] = m.srcPath;
        row["dstPath"] = m.dstPath;
        row["score"] = double(m.score);
        row["collisionRenamed"] = m.collisionRenamed;
        list.append(row);
    }
    return list;
}

QString Backend::planSummary() const {
    if (m_plan.moves.empty())
        return {};
    return tr("%1 — %n files to move", "", static_cast<int>(m_plan.moves.size())).arg(m_plan.description);
}

void Backend::previewAutoClusters(int k) {
    if (m_items.empty()) {
        setBanner(tr("Index a media folder first before organizing."), false);
        return;
    }
    QString targetRoot = m_rootDir.isEmpty() ? QFileInfo(m_items.front().path).absolutePath() : m_rootDir;
    nebula::Organizer org(m_store, m_modelReady ? &m_engine : nullptr, m_modelReady ? &m_tokenizer : nullptr);
    m_plan = org.planAutoClusters(m_items, targetRoot, m_embeddingMode, k);
    emit planChanged();
    if (m_plan.moves.empty())
        setBanner(tr("All files are already in their suggested cluster folders."), false);
}

void Backend::previewPromptBuckets(const QString &commaOrLineSeparatedPrompts, double minScore) {
    if (m_items.empty()) {
        setBanner(tr("Index a media folder first before organizing."), false);
        return;
    }
    if (!m_modelReady) {
        setBanner(tr("Clipstral model must be loaded to score prompt buckets."), true);
        return;
    }
    static const QRegularExpression sep(R"([,\n;]+)");
    QStringList prompts = commaOrLineSeparatedPrompts.split(sep, Qt::SkipEmptyParts);
    for (QString &p : prompts)
        p = p.trimmed();
    prompts.removeAll(QString());

    if (prompts.isEmpty()) {
        setBanner(tr("Enter one or more folder prompts (e.g. Bigfoot Podcasts, Nature, Coding)."), false);
        return;
    }

    QString targetRoot = m_rootDir.isEmpty() ? QFileInfo(m_items.front().path).absolutePath() : m_rootDir;
    nebula::Organizer org(m_store, &m_engine, &m_tokenizer);
    m_plan = org.planPromptBuckets(m_items, targetRoot, prompts, static_cast<float>(minScore));
    emit planChanged();
    if (m_plan.moves.empty())
        setBanner(tr("No files matched those prompts above the threshold."), false);
}

void Backend::previewMoveSelection(const QString &folderName) {
    if (m_selectedIds.isEmpty()) {
        setBanner(tr("Select thumbnails in the 3D space first (click or Shift+drag)."), false);
        return;
    }
    if (folderName.trimmed().isEmpty()) {
        setBanner(tr("Enter a target folder name for the selected items."), false);
        return;
    }
    QString targetRoot = m_rootDir.isEmpty() ? QFileInfo(m_items.front().path).absolutePath() : m_rootDir;
    std::vector<int64_t> ids(m_selectedIds.begin(), m_selectedIds.end());
    nebula::Organizer org(m_store);
    m_plan = org.planManualSelection(m_items, ids, targetRoot, folderName);
    emit planChanged();
}

void Backend::clearPlan() {
    m_plan = {};
    emit planChanged();
}

void Backend::applyPlan() {
    if (m_plan.moves.empty())
        return;
    nebula::Organizer org(m_store);
    int moved = 0;
    QString err;
    if (org.applyPlan(m_plan, moved, err)) {
        m_plan = {};
        m_selectedIds.clear();
        reloadLibraryFromStore();
        emit planChanged();
        emit selectionChanged();
        emit historyChanged();
        setBanner(tr("Moved %n files on disk. Press Ctrl+Z to undo.", "", moved), false);
    } else {
        setBanner(tr("Move failed (rolled back): %1").arg(err), true);
    }
}

void Backend::undoMove() {
    nebula::Organizer org(m_store);
    int restored = 0;
    QString desc, err;
    if (org.undoLatest(restored, desc, err)) {
        reloadLibraryFromStore();
        emit historyChanged();
        setBanner(tr("Undid \"%1\" (%n files restored).", "", restored).arg(desc), false);
    } else {
        setBanner(err, false);
    }
}

void Backend::redoMove() {
    nebula::Organizer org(m_store);
    int moved = 0;
    QString desc, err;
    if (org.redoLatest(moved, desc, err)) {
        reloadLibraryFromStore();
        emit historyChanged();
        setBanner(tr("Redid \"%1\" (%n files moved).", "", moved).arg(desc), false);
    } else {
        setBanner(err, false);
    }
}

void Backend::dismissBanner() {
    if (!m_statusBanner.isEmpty()) {
        m_statusBanner.clear();
        m_statusIsError = false;
        emit statusBannerChanged();
    }
}

void Backend::rebuildClustersFallback() {
    QHash<int, nebula::ClusterInfo> map;
    for (const auto &it : m_items) {
        if (it.clusterId < 0) continue;
        auto &ci = map[it.clusterId];
        ci.clusterId = it.clusterId;
        if (ci.label.isEmpty())
            ci.label = !it.clusterLabel.isEmpty() ? it.clusterLabel : QString("Cluster %1").arg(it.clusterId + 1);
        ci.memberCount++;
        ci.centerX += it.posX;
        ci.centerY += it.posY;
        ci.centerZ += it.posZ;
    }
    m_clusters.clear();
    for (auto it = map.begin(); it != map.end(); ++it) {
        auto c = it.value();
        if (c.memberCount > 0) {
            c.centerX /= float(c.memberCount);
            c.centerY /= float(c.memberCount);
            c.centerZ /= float(c.memberCount);
        }
        for (const auto &item : m_items) {
            if (item.clusterId == c.clusterId) {
                float dx = item.posX - c.centerX, dy = item.posY - c.centerY, dz = item.posZ - c.centerZ;
                c.radius = std::max(c.radius, std::sqrt(dx * dx + dy * dy + dz * dz) + 0.14f);
            }
        }
        m_clusters.push_back(std::move(c));
    }
    std::sort(m_clusters.begin(), m_clusters.end(),
              [](const auto &a, const auto &b) { return a.clusterId < b.clusterId; });
}

bool Backend::needsAutoLayout() const {
    if (m_items.empty())
        return false;

    int withEmbed = 0;
    int atOrigin = 0;
    bool anyZeroSnake = false;
    for (const auto &it : m_items) {
        const bool hasEmb = (it.combinedEmbed.size() == nebula::ClipstralEngine::kEmbedDim ||
                             it.visualEmbed.size() == nebula::ClipstralEngine::kEmbedDim);
        if (hasEmb)
            ++withEmbed;
        if (std::fabs(it.posX) < 1e-6f && std::fabs(it.posY) < 1e-6f && std::fabs(it.posZ) < 1e-6f)
            ++atOrigin;

        if (it.sections.size() >= 2) {
            bool allSecZero = true;
            for (const auto &s : it.sections) {
                if (std::fabs(s.posX) > 1e-6f || std::fabs(s.posY) > 1e-6f || std::fabs(s.posZ) > 1e-6f) {
                    allSecZero = false;
                    break;
                }
            }
            if (allSecZero)
                anyZeroSnake = true;
        }
    }

    if (withEmbed == 0)
        return false;
    if (m_items.size() == 1)
        return m_clusters.empty() || anyZeroSnake;

    // If half or more items are stacked at (0,0,0) (e.g. closed mid-indexing), or no clusters exist yet,
    // or 4D snake sections haven't been projected yet, recompute layout automatically.
    return (atOrigin * 2 >= static_cast<int>(m_items.size())) || m_clusters.empty() || anyZeroSnake;
}

bool Backend::hasGenericClusterLabels() const {
    static const QRegularExpression genericRx(QStringLiteral(R"(^Cluster \d+$)"));
    for (const auto &c : m_clusters) {
        if (genericRx.match(c.label).hasMatch())
            return true;
    }
    return false;
}

void Backend::upgradeClusterLabelsIfReady() {
    if (!m_modelReady || m_indexing || m_relabeling || m_clusters.empty())
        return;
    if (hasGenericClusterLabels()) {
        relabelClustersAsync(m_llmConfig.enabled);
    }
}

void Backend::reloadLibraryFromStore(bool allowAutoLayout) {
    m_items = m_store.loadAll(m_rootDir);
    if (m_rootDir.isEmpty() && !m_items.empty()) {
        m_rootDir = longestCommonDirectory(m_items);
        if (!m_rootDir.isEmpty())
            m_store.setSetting("last_root_dir", m_rootDir);
    }
    m_clusters = m_store.loadClusterSummary(m_rootDir);
    if (m_clusters.empty() && !m_items.empty()) {
        rebuildClustersFallback();
    }

    if (allowAutoLayout && !m_inAutoLayout && !m_indexing && needsAutoLayout()) {
        m_inAutoLayout = true;
        nebula::MediaIndexer indexer(m_engine, m_tokenizer, m_store);
        QString err;
        if (indexer.recomputeLayout(m_rootDir, m_embeddingMode, err)) {
            m_items = m_store.loadAll(m_rootDir);
            m_clusters = m_store.loadClusterSummary(m_rootDir);
            if (m_clusters.empty() && !m_items.empty())
                rebuildClustersFallback();
        }
        m_inAutoLayout = false;
    }

    if (m_inspectedIndex >= static_cast<int>(m_items.size()))
        m_inspectedIndex = -1;

    emit libraryChanged();
    emit clustersChanged();
    emit snakeChanged();
    emit activeClusterChanged();
    emit historyChanged();
    recomputeSearchScores();
}

void Backend::setBanner(const QString &text, bool isError) {
    m_statusBanner = text;
    m_statusIsError = isError;
    emit statusBannerChanged();
}
