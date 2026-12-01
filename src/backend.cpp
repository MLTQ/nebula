#include "backend.h"
#include "portalfilepicker.h"
#include "umap_cuda.h"

#include <QDateTime>
#include <QDesktopServices>
#include <QDir>
#include <QDirIterator>
#include <QFileInfo>
#include <QMetaObject>
#include <QProcess>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QUrl>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <numeric>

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

        m_axisXExpr = m_store.getSetting("axis_x_expr", "Length");
        m_axisYExpr = m_store.getSetting("axis_y_expr", "comedic");
        m_axisZExpr = m_store.getSetting("axis_z_expr", "calm");
        m_autoWatchEnabled = (m_store.getSetting("auto_watch_enabled", "1") != "0");

        const QString savedRoot = m_store.getSetting("last_root_dir");
        if (!savedRoot.isEmpty() && QFileInfo::exists(savedRoot) && QFileInfo(savedRoot).isDir()) {
            m_rootDir = QDir::cleanPath(savedRoot);
        } else {
            const auto existingLibs = m_store.listLibraries();
            for (const auto &li : existingLibs) {
                if (QFileInfo::exists(li.rootDir) && QFileInfo(li.rootDir).isDir()) {
                    m_rootDir = QDir::cleanPath(li.rootDir);
                    break;
                }
            }
        }
        reloadLibraryFromStore();
    }

    m_watchDebounce.setSingleShot(true);
    m_watchDebounce.setInterval(2500);
    connect(&m_fsWatcher, &QFileSystemWatcher::directoryChanged, this, [this](const QString &) {
        if (m_autoWatchEnabled && !m_indexing && !m_rootDir.isEmpty())
            m_watchDebounce.start();
    });
    connect(&m_watchDebounce, &QTimer::timeout, this, [this]() {
        if (!m_autoWatchEnabled || m_indexing || m_rootDir.isEmpty())
            return;
        if (m_modelReady) {
            setBanner(tr("Folder changed — syncing new/removed media..."), false);
            startIndexing(false);
        }
    });
    syncDirectoryWatcher();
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
    m_store.registerLibrary(m_rootDir);
    m_projectionMode = QStringLiteral("umap");
    m_axisMeta.clear();
    m_guidedTopic.clear();
    m_duplicates.clear();
    m_selectedIds.clear();
    m_inspectedIndex = -1;
    m_activeClusterId = -1;
    m_plan = {};
    emit selectionChanged();
    emit snakeChanged();
    emit activeClusterChanged();
    emit planChanged();
    emit duplicatesChanged();
    emit librariesChanged();
    emit layoutModeChanged();
    reloadLibraryFromStore();
    syncDirectoryWatcher();
    if (startIndexIfEmpty && m_items.empty())
        startIndexing(false);
}

QVariantList Backend::libraries() const {
    QVariantList list;
    const auto libs = m_store.listLibraries();
    list.reserve(static_cast<int>(libs.size()));
    for (const auto &li : libs) {
        QVariantMap row;
        row["rootDir"] = li.rootDir;
        row["name"] = li.name;
        row["itemCount"] = li.itemCount;
        row["lastOpened"] = li.lastOpened;
        row["active"] = (QDir::cleanPath(li.rootDir) == QDir::cleanPath(m_rootDir));
        list.append(row);
    }
    return list;
}

void Backend::switchLibrary(const QString &rootDir) {
    if (m_indexing) {
        setBanner(tr("Cancel indexing before switching libraries."), false);
        return;
    }
    if (QDir::cleanPath(rootDir) == QDir::cleanPath(m_rootDir))
        return;
    openDirectory(rootDir, false);
}

void Backend::removeLibrary(const QString &rootDir) {
    if (m_indexing) {
        setBanner(tr("Cancel indexing before removing a library."), false);
        return;
    }
    const QString clean = QDir::cleanPath(rootDir);
    if (!m_store.removeLibrary(clean))
        return;

    if (clean == QDir::cleanPath(m_rootDir)) {
        auto remaining = m_store.listLibraries();
        if (!remaining.empty() && QFileInfo::exists(remaining.front().rootDir)) {
            openDirectory(remaining.front().rootDir, false);
        } else {
            m_rootDir.clear();
            m_store.setSetting("last_root_dir", {});
            m_items.clear();
            m_clusters.clear();
            m_duplicates.clear();
            m_projectionMode = QStringLiteral("umap");
            m_axisMeta.clear();
            m_selectedIds.clear();
            m_inspectedIndex = -1;
            m_activeClusterId = -1;
            m_plan = {};
            syncDirectoryWatcher();
            emit libraryChanged();
            emit clustersChanged();
            emit layoutModeChanged();
            emit snakeChanged();
            emit activeClusterChanged();
            emit selectionChanged();
            emit duplicatesChanged();
            recomputeSearchScores();
        }
    }
    emit librariesChanged();
    setBanner(tr("Removed library cache for %1.").arg(QFileInfo(clean).fileName()), false);
}

void Backend::clearCurrentLibrary() {
    if (m_rootDir.isEmpty()) {
        clearCache();
        return;
    }
    removeLibrary(m_rootDir);
}

void Backend::setAutoWatchEnabled(bool enabled) {
    if (m_autoWatchEnabled == enabled)
        return;
    m_autoWatchEnabled = enabled;
    m_store.setSetting("auto_watch_enabled", enabled ? "1" : "0");
    syncDirectoryWatcher();
    emit autoWatchChanged();
}

void Backend::syncDirectoryWatcher() {
    const QStringList existing = m_fsWatcher.directories();
    if (!existing.isEmpty())
        m_fsWatcher.removePaths(existing);
    if (!m_autoWatchEnabled || m_rootDir.isEmpty() || !QFileInfo::exists(m_rootDir))
        return;

    QStringList dirs = {m_rootDir};
    QDirIterator it(m_rootDir, QDir::Dirs | QDir::NoDotAndDotDot, QDirIterator::Subdirectories);
    while (it.hasNext() && dirs.size() < 64) {
        dirs.append(it.next());
    }
    m_fsWatcher.addPaths(dirs);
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
    m_projectionMode = QStringLiteral("umap");
    m_axisMeta.clear();
    nebula::MediaIndexer indexer(m_engine, m_tokenizer, m_store);
    QString err;
    if (indexer.recomputeLayout(m_rootDir, m_embeddingMode, err)) {
        reloadLibraryFromStore(false);
        emit layoutModeChanged();
        setBanner(tr("Recomputed 3D UMAP & %1 GMM-AIC clusters for %2 items.")
                      .arg(m_clusters.size())
                      .arg(m_items.size()),
                  false);
    } else if (!err.isEmpty()) {
        setBanner(tr("Layout failed: %1").arg(err), true);
    }
}

void Backend::useUmapProjection() {
    if (m_projectionMode == "umap")
        return;
    m_projectionMode = QStringLiteral("umap");
    m_axisMeta.clear();
    reloadLibraryFromStore(false);
    emit layoutModeChanged();
}

void Backend::applyCustomAxes(const QString &xExpr, const QString &yExpr, const QString &zExpr) {
    if (m_items.empty()) {
        setBanner(tr("Index a media folder first before setting custom 3D axes."), false);
        return;
    }

    const QString ex = xExpr.trimmed().isEmpty() ? QStringLiteral("Length") : xExpr.trimmed();
    const QString ey = yExpr.trimmed().isEmpty() ? QStringLiteral("comedic") : yExpr.trimmed();
    const QString ez = zExpr.trimmed().isEmpty() ? QStringLiteral("calm") : zExpr.trimmed();

    m_axisXExpr = ex;
    m_axisYExpr = ey;
    m_axisZExpr = ez;
    m_store.setSetting("axis_x_expr", ex);
    m_store.setSetting("axis_y_expr", ey);
    m_store.setSetting("axis_z_expr", ez);

    const size_t n = m_items.size();
    auto calText = [](float raw) { return std::max(0.0f, (raw - 0.18f) / 0.82f); };

    auto scoreItemForEmbed = [&](const nebula::MediaItem &it, const std::vector<float> &qEmb) -> float {
        float best = 0.0f;
        int parts = 0;
        float sum = 0.0f;
        if (!it.visualEmbed.empty()) {
            float v = dotProduct(qEmb, it.visualEmbed);
            sum += v; ++parts;
            best = std::max(best, v);
        }
        if (!it.textEmbed.empty()) {
            float t = calText(dotProduct(qEmb, it.textEmbed));
            sum += t; ++parts;
            best = std::max(best, t);
        }
        if (!it.combinedEmbed.empty()) {
            float c = std::max(0.0f, dotProduct(qEmb, it.combinedEmbed) - 0.04f);
            sum += c; ++parts;
            best = std::max(best, c);
        }
        float bestChunk = 0.0f;
        for (const auto &ch : it.chunks)
            bestChunk = std::max(bestChunk, calText(dotProduct(qEmb, ch.embed)));
        best = std::max(best, bestChunk);
        float avg = (parts > 0) ? (sum / float(parts)) : 0.0f;
        // Blend mean affinity with peak scene/chunk affinity for smooth separation
        return 0.55f * best + 0.45f * avg;
    };

    auto scoreSectionForEmbed = [&](const nebula::VideoSection &sec, const std::vector<float> &qEmb) -> float {
        float best = 0.0f;
        if (!sec.visualEmbed.empty())
            best = std::max(best, dotProduct(qEmb, sec.visualEmbed));
        if (!sec.textEmbed.empty())
            best = std::max(best, calText(dotProduct(qEmb, sec.textEmbed)));
        if (!sec.combinedEmbed.empty())
            best = std::max(best, std::max(0.0f, dotProduct(qEmb, sec.combinedEmbed) - 0.04f));
        return best;
    };

    auto formatFileSize = [](int64_t bytes) -> QString {
        if (bytes >= (int64_t(1) << 30))
            return QString("%1 GB").arg(double(bytes) / double(int64_t(1) << 30), 0, 'f', 1);
        if (bytes >= (int64_t(1) << 20))
            return QString("%1 MB").arg(double(bytes) / double(int64_t(1) << 20), 0, 'f', 0);
        return QString("%1 KB").arg(std::max<int64_t>(1, bytes / 1024));
    };

    auto niceCap = [](QString s) -> QString {
        s = s.trimmed();
        if (!s.isEmpty())
            s[0] = s[0].toUpper();
        return s;
    };

    struct AxisResult {
        std::vector<float> coords;
        std::vector<std::vector<float>> secCoords;
        QString title;
        QString negLabel;
        QString posLabel;
        bool ok = true;
        QString error;
    };

    auto evaluateAxis = [&](const QString &expr) -> AxisResult {
        AxisResult res;
        res.coords.assign(n, 0.0f);
        res.secCoords.resize(n);
        for (size_t i = 0; i < n; ++i)
            res.secCoords[i].assign(m_items[i].sections.size(), 0.0f);

        const QString low = expr.trimmed().toLower();
        std::vector<double> raw(n, 0.0);
        std::vector<std::vector<double>> secRaw(n);
        for (size_t i = 0; i < n; ++i)
            secRaw[i].resize(m_items[i].sections.size(), 0.0);

        bool isMeta = false;
        if (low == "length" || low == "duration" || low == "runtime" || low == "video length") {
            isMeta = true;
            res.title = tr("Length");
            double minD = 1e18, maxD = 0.0;
            for (size_t i = 0; i < n; ++i) {
                double d = std::max(0.0, m_items[i].durationSec);
                raw[i] = std::log1p(d);
                minD = std::min(minD, d);
                maxD = std::max(maxD, d);
                for (size_t s = 0; s < m_items[i].sections.size(); ++s)
                    secRaw[i][s] = std::log1p(std::max(0.0, m_items[i].sections[s].endSec));
            }
            res.negLabel = formatDuration(minD > 1e17 ? 0.0 : minD);
            res.posLabel = formatDuration(maxD);
        } else if (low == "size" || low == "file size" || low == "filesize") {
            isMeta = true;
            res.title = tr("File Size");
            int64_t minB = std::numeric_limits<int64_t>::max(), maxB = 0;
            for (size_t i = 0; i < n; ++i) {
                int64_t b = std::max<int64_t>(0, m_items[i].sizeBytes);
                raw[i] = std::log1p(double(b));
                minB = std::min(minB, b);
                maxB = std::max(maxB, b);
                for (size_t s = 0; s < m_items[i].sections.size(); ++s)
                    secRaw[i][s] = raw[i];
            }
            res.negLabel = formatFileSize(minB == std::numeric_limits<int64_t>::max() ? 0 : minB);
            res.posLabel = formatFileSize(maxB);
        } else if (low == "resolution" || low == "quality" || low == "pixels") {
            isMeta = true;
            res.title = tr("Resolution");
            int minH = 99999, maxH = 0;
            for (size_t i = 0; i < n; ++i) {
                double px = std::max(1.0, double(m_items[i].width) * double(m_items[i].height));
                raw[i] = std::log1p(px);
                if (m_items[i].height > 0) {
                    minH = std::min(minH, m_items[i].height);
                    maxH = std::max(maxH, m_items[i].height);
                }
                for (size_t s = 0; s < m_items[i].sections.size(); ++s)
                    secRaw[i][s] = raw[i];
            }
            res.negLabel = (minH < 99999) ? QString("%1p").arg(minH) : tr("Low");
            res.posLabel = (maxH > 0) ? QString("%1p").arg(maxH) : tr("High");
        } else if (low == "date" || low == "newest" || low == "recent" || low == "modified" || low == "age" || low == "oldest") {
            isMeta = true;
            const bool invert = (low == "age" || low == "oldest");
            res.title = invert ? tr("Age") : tr("Date");
            int64_t minT = std::numeric_limits<int64_t>::max(), maxT = 0;
            for (size_t i = 0; i < n; ++i) {
                raw[i] = invert ? -double(m_items[i].mtime) : double(m_items[i].mtime);
                minT = std::min(minT, m_items[i].mtime);
                maxT = std::max(maxT, m_items[i].mtime);
                for (size_t s = 0; s < m_items[i].sections.size(); ++s)
                    secRaw[i][s] = raw[i];
            }
            QString oldStr = (minT < std::numeric_limits<int64_t>::max())
                ? QDateTime::fromSecsSinceEpoch(minT).toString("yyyy-MM") : tr("Older");
            QString newStr = (maxT > 0)
                ? QDateTime::fromSecsSinceEpoch(maxT).toString("yyyy-MM") : tr("Newer");
            res.negLabel = invert ? newStr : oldStr;
            res.posLabel = invert ? oldStr : newStr;
        } else if (low == "speech" || low == "talkiness" || low == "talking" || low == "transcript" || low == "spoken") {
            isMeta = true;
            res.title = tr("Talkiness");
            res.negLabel = tr("Silent / Visual");
            res.posLabel = tr("Heavy Speech");
            for (size_t i = 0; i < n; ++i) {
                double chars = 0.0;
                for (const auto &ch : m_items[i].chunks)
                    chars += double(ch.text.size());
                if (chars == 0.0)
                    chars = double(m_items[i].transcriptPreview.size());
                double dur = std::max(m_items[i].durationSec, 10.0);
                raw[i] = std::log1p(chars / dur * 60.0);
                for (size_t s = 0; s < m_items[i].sections.size(); ++s) {
                    const auto &sec = m_items[i].sections[s];
                    double sdur = std::max(sec.endSec - sec.startSec, 4.0);
                    secRaw[i][s] = std::log1p(double(sec.snippet.size()) / sdur * 60.0);
                }
            }
        }

        if (!isMeta) {
            if (!m_modelReady) {
                res.ok = false;
                res.error = tr("Clipstral model is still loading—semantic axis \"%1\" needs the GPU encoder.").arg(expr);
                return res;
            }

            // Detect bipolar contrast ("serious vs comedic", "calm / chaotic", "dark <-> bright")
            static const QRegularExpression bipolarRx(R"(\s+(?:vs\.?|versus|to|<->|↔)\s+|\s*/\s*)",
                                                      QRegularExpression::CaseInsensitiveOption);
            auto bm = bipolarRx.match(expr);
            if (bm.hasMatch()) {
                const QString negTerm = expr.left(bm.capturedStart()).trimmed();
                const QString posTerm = expr.mid(bm.capturedEnd()).trimmed();
                auto negEmb = m_engine.encodeText(m_tokenizer.encode(negTerm));
                auto posEmb = m_engine.encodeText(m_tokenizer.encode(posTerm));
                res.title = QString("%1 ↔ %2").arg(niceCap(negTerm), niceCap(posTerm));
                res.negLabel = niceCap(negTerm);
                res.posLabel = niceCap(posTerm);
                for (size_t i = 0; i < n; ++i) {
                    raw[i] = double(scoreItemForEmbed(m_items[i], posEmb) - scoreItemForEmbed(m_items[i], negEmb));
                    for (size_t s = 0; s < m_items[i].sections.size(); ++s)
                        secRaw[i][s] = double(scoreSectionForEmbed(m_items[i].sections[s], posEmb) -
                                              scoreSectionForEmbed(m_items[i].sections[s], negEmb));
                }
            } else {
                auto posEmb = m_engine.encodeText(m_tokenizer.encode(expr));
                res.title = niceCap(expr);
                res.negLabel = tr("Less %1").arg(expr.toLower());
                res.posLabel = niceCap(expr);
                for (size_t i = 0; i < n; ++i) {
                    raw[i] = double(scoreItemForEmbed(m_items[i], posEmb));
                    for (size_t s = 0; s < m_items[i].sections.size(); ++s)
                        secRaw[i][s] = double(scoreSectionForEmbed(m_items[i].sections[s], posEmb));
                }
            }
        }

        // Normalize into [-0.86, +0.86] using a 72% clipped z-score + 28% rank-percentile blend
        // so real cluster gaps stay visible while outliers never squash the rest of the library.
        double mean = 0.0;
        for (double v : raw)
            mean += v;
        mean /= double(std::max<size_t>(n, 1));
        double var = 0.0;
        for (double v : raw)
            var += (v - mean) * (v - mean);
        double sd = std::sqrt(var / double(std::max<size_t>(n, 1)));

        std::vector<size_t> rankIdx(n);
        std::iota(rankIdx.begin(), rankIdx.end(), 0);
        std::sort(rankIdx.begin(), rankIdx.end(), [&](size_t a, size_t b) { return raw[a] < raw[b]; });
        std::vector<double> rankNorm(n, 0.0);
        if (n > 1) {
            for (size_t r = 0; r < n; ++r)
                rankNorm[rankIdx[r]] = (2.0 * double(r) / double(n - 1)) - 1.0;
        }

        const bool constant = (sd < 1e-8);
        for (size_t i = 0; i < n; ++i) {
            if (constant) {
                res.coords[i] = 0.0f;
            } else {
                double z = std::clamp((raw[i] - mean) / (2.2 * sd), -1.0, 1.0);
                res.coords[i] = static_cast<float>((0.72 * z + 0.28 * rankNorm[i]) * 0.86);
            }
            for (size_t s = 0; s < secRaw[i].size(); ++s) {
                if (constant) {
                    res.secCoords[i][s] = 0.0f;
                } else {
                    double sz = std::clamp((secRaw[i][s] - mean) / (2.2 * sd), -1.0, 1.0);
                    res.secCoords[i][s] = static_cast<float>(sz * 0.90);
                }
            }
        }
        return res;
    };

    auto rx = evaluateAxis(ex);
    if (!rx.ok) { setBanner(rx.error, false); return; }
    auto ry = evaluateAxis(ey);
    if (!ry.ok) { setBanner(ry.error, false); return; }
    auto rz = evaluateAxis(ez);
    if (!rz.ok) { setBanner(rz.error, false); return; }

    for (size_t i = 0; i < n; ++i) {
        m_items[i].posX = rx.coords[i];
        m_items[i].posY = ry.coords[i];
        m_items[i].posZ = rz.coords[i];
        const size_t nSec = m_items[i].sections.size();
        for (size_t s = 0; s < nSec; ++s) {
            // Subtle deterministic spiral micro-offset prevents identical sections from overlapping
            float tNorm = (nSec > 1) ? (float(s) / float(nSec - 1) - 0.5f) : 0.0f;
            float ang = tNorm * 3.5f;
            m_items[i].sections[s].posX = std::clamp(rx.secCoords[i][s] + std::cos(ang) * 0.03f, -1.05f, 1.05f);
            m_items[i].sections[s].posY = std::clamp(ry.secCoords[i][s] + tNorm * 0.04f, -1.05f, 1.05f);
            m_items[i].sections[s].posZ = std::clamp(rz.secCoords[i][s] + std::sin(ang) * 0.03f, -1.05f, 1.05f);
        }
    }

    // Recompute each GMM cluster's 3D centroid & spread in the new custom axis space
    // so diffuse color blobs and folder pills move seamlessly with their videos!
    for (auto &ci : m_clusters) {
        ci.centerX = 0.0f;
        ci.centerY = 0.0f;
        ci.centerZ = 0.0f;
        ci.memberCount = 0;
        ci.radius = 0.16f;
    }
    for (const auto &it : m_items) {
        for (auto &ci : m_clusters) {
            if (ci.clusterId == it.clusterId) {
                ci.centerX += it.posX;
                ci.centerY += it.posY;
                ci.centerZ += it.posZ;
                ci.memberCount++;
                break;
            }
        }
    }
    for (auto &ci : m_clusters) {
        if (ci.memberCount > 0) {
            ci.centerX /= float(ci.memberCount);
            ci.centerY /= float(ci.memberCount);
            ci.centerZ /= float(ci.memberCount);
        }
    }
    for (const auto &it : m_items) {
        for (auto &ci : m_clusters) {
            if (ci.clusterId == it.clusterId) {
                float dx = it.posX - ci.centerX;
                float dy = it.posY - ci.centerY;
                float dz = it.posZ - ci.centerZ;
                ci.radius = std::max(ci.radius, std::sqrt(dx * dx + dy * dy + dz * dz) + 0.14f);
                break;
            }
        }
    }

    m_projectionMode = QStringLiteral("axes");
    m_axisMeta = QVariantMap{
        {"xTitle", rx.title}, {"xNeg", rx.negLabel}, {"xPos", rx.posLabel},
        {"yTitle", ry.title}, {"yNeg", ry.negLabel}, {"yPos", ry.posLabel},
        {"zTitle", rz.title}, {"zNeg", rz.negLabel}, {"zPos", rz.posLabel},
    };

    emit layoutModeChanged();
    emit libraryChanged();
    emit librariesChanged();
    emit clustersChanged();
    emit snakeChanged();
    setBanner(tr("3D Axes: X = %1 · Y = %2 · Z = %3").arg(rx.title, ry.title, rz.title), false);
}

void Backend::recomputeClusterBoundsFromItems() {
    for (auto &ci : m_clusters) {
        ci.centerX = ci.centerY = ci.centerZ = 0.0f;
        ci.memberCount = 0;
        ci.radius = 0.16f;
    }
    for (const auto &it : m_items) {
        for (auto &ci : m_clusters) {
            if (ci.clusterId == it.clusterId) {
                ci.centerX += it.posX;
                ci.centerY += it.posY;
                ci.centerZ += it.posZ;
                ci.memberCount++;
                break;
            }
        }
    }
    for (auto &ci : m_clusters) {
        if (ci.memberCount > 0) {
            ci.centerX /= float(ci.memberCount);
            ci.centerY /= float(ci.memberCount);
            ci.centerZ /= float(ci.memberCount);
        }
    }
    for (const auto &it : m_items) {
        for (auto &ci : m_clusters) {
            if (ci.clusterId == it.clusterId) {
                float dx = it.posX - ci.centerX;
                float dy = it.posY - ci.centerY;
                float dz = it.posZ - ci.centerZ;
                ci.radius = std::max(ci.radius, std::sqrt(dx * dx + dy * dy + dz * dz) + 0.14f);
                break;
            }
        }
    }
}

void Backend::applyGuidedUmap(const QString &topicExpr) {
    if (m_items.size() < 3) {
        setBanner(tr("Need at least 3 indexed items for Guided UMAP."), false);
        return;
    }
    const QString topic = topicExpr.trimmed();
    if (topic.isEmpty()) {
        useUmapProjection();
        return;
    }
    if (!m_modelReady) {
        setBanner(tr("Clipstral model is still loading—Guided UMAP needs the GPU encoder."), false);
        return;
    }

    constexpr int D = nebula::ClipstralEngine::kEmbedDim;
    const auto topicEmb = m_engine.encodeText(m_tokenizer.encode(topic));
    if (topicEmb.size() != D)
        return;

    const int n = static_cast<int>(m_items.size());
    std::vector<float> steered(static_cast<size_t>(n) * D, 0.0f);
    std::vector<float> origFlat(static_cast<size_t>(n) * D, 0.0f);

    // Steer each item's embedding toward the chosen topic lens while preserving local neighborhood structure:
    // v'_i = normalize(0.70 * v_i + 0.65 * (v_i · topic) * topic)
    for (int i = 0; i < n; ++i) {
        const auto &src = m_items[i].combinedEmbed.size() == D ? m_items[i].combinedEmbed : m_items[i].visualEmbed;
        if (src.size() != D)
            continue;
        std::copy(src.begin(), src.end(), &origFlat[static_cast<size_t>(i) * D]);
        float aff = dotProduct(src, topicEmb);
        double normSq = 0.0;
        float *dst = &steered[static_cast<size_t>(i) * D];
        for (int d = 0; d < D; ++d) {
            float val = 0.70f * src[d] + 0.95f * aff * topicEmb[d];
            dst[d] = val;
            normSq += double(val) * double(val);
        }
        float inv = 1.0f / float(std::sqrt(std::max(normSq, 1e-12)));
        for (int d = 0; d < D; ++d)
            dst[d] *= inv;
    }

    nebula::UmapParams up;
    up.nNeighbors = std::clamp(std::min(12, n - 1), 2, 15);
    up.epochs = (n < 200) ? 240 : 180;
    auto coords = nebula::computeUmap3D(steered, n, D, up);

    for (int i = 0; i < n; ++i) {
        m_items[i].posX = coords[i][0];
        m_items[i].posY = coords[i][1];
        m_items[i].posZ = coords[i][2];
        const int totalSec = static_cast<int>(m_items[i].sections.size());
        const auto &pEmb = m_items[i].combinedEmbed.size() == D ? m_items[i].combinedEmbed : m_items[i].visualEmbed;
        for (int s = 0; s < totalSec; ++s) {
            const auto &sec = m_items[i].sections[s];
            const auto &sEmb = sec.combinedEmbed.size() == D ? sec.combinedEmbed : sec.visualEmbed;
            auto p3 = nebula::projectIntoUmap3D(sEmb, pEmb, coords[i], origFlat, coords, n, D, s, totalSec);
            m_items[i].sections[s].posX = p3[0];
            m_items[i].sections[s].posY = p3[1];
            m_items[i].sections[s].posZ = p3[2];
        }
    }

    recomputeClusterBoundsFromItems();
    m_projectionMode = QStringLiteral("guided");
    m_guidedTopic = topic;
    m_axisMeta.clear();
    emit layoutModeChanged();
    emit libraryChanged();
    emit librariesChanged();
    emit clustersChanged();
    emit snakeChanged();
    setBanner(tr("Guided UMAP steered by lens: \"%1\"").arg(topic), false);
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
    m_projectionMode = QStringLiteral("umap");
    m_axisMeta.clear();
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
    emit librariesChanged();
    emit clustersChanged();
    emit layoutModeChanged();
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
    m_similarSourceLabel.clear();
    m_similarSourceId = -1;
    m_positiveTerms.clear();
    m_negativeTerms.clear();
    m_lastQueryEmbed.clear();
    m_negativeQueryEmbed.clear();

    const QString trimmed = query.trimmed();
    if (trimmed.isEmpty()) {
        m_lastQueryMs = 0.0;
        recomputeSearchScores();
        return;
    }

    // Parse boolean search syntax: supports `bigfoot -podcast`, `"pacific northwest" -studio`, `forest + thermal`
    static const QRegularExpression tokRx(R"rx(([+-]?)(?:"([^"]+)"|(\S+)))rx");
    auto it = tokRx.globalMatch(trimmed);
    QStringList posParts, negParts;
    while (it.hasNext()) {
        auto m = it.next();
        const QString sign = m.captured(1);
        const QString term = (m.captured(2).isEmpty() ? m.captured(3) : m.captured(2)).trimmed();
        if (term.isEmpty() || term == "+" || term == "-")
            continue;
        if (sign == "-") {
            negParts.append(term);
            m_negativeTerms.append(term.toLower());
        } else {
            posParts.append(term);
            m_positiveTerms.append(term.toLower());
        }
    }

    if (m_modelReady) {
        constexpr int D = nebula::ClipstralEngine::kEmbedDim;
        auto t0 = std::chrono::steady_clock::now();

        auto encodeAveraged = [&](const QStringList &parts) -> std::vector<float> {
            if (parts.isEmpty())
                return {};
            // If all tokens are bare positive terms (normal phrase like "bigfoot in forest"), encode as one phrase!
            if (parts.size() > 1 && !trimmed.contains('+') && negParts.isEmpty()) {
                return m_engine.encodeText(m_tokenizer.encode(parts.join(' ')));
            }
            std::vector<float> acc(D, 0.0f);
            int cnt = 0;
            for (const QString &p : parts) {
                auto e = m_engine.encodeText(m_tokenizer.encode(p));
                if (e.size() == D) {
                    for (int d = 0; d < D; ++d)
                        acc[d] += e[d];
                    ++cnt;
                }
            }
            if (cnt == 0)
                return {};
            double norm = 0.0;
            for (float v : acc)
                norm += double(v) * double(v);
            float inv = 1.0f / float(std::sqrt(std::max(norm, 1e-12)));
            for (float &v : acc)
                v *= inv;
            return acc;
        };

        auto posEmb = encodeAveraged(posParts);
        auto negEmb = encodeAveraged(negParts);
        m_negativeQueryEmbed = negEmb;

        if (!posEmb.empty() && !negEmb.empty()) {
            // Vector arithmetic: steer away from excluded concept!
            std::vector<float> steered(D, 0.0f);
            double norm = 0.0;
            for (int d = 0; d < D; ++d) {
                steered[d] = posEmb[d] - 0.58f * negEmb[d];
                norm += double(steered[d]) * double(steered[d]);
            }
            float inv = 1.0f / float(std::sqrt(std::max(norm, 1e-12)));
            for (float &v : steered)
                v *= inv;
            m_lastQueryEmbed = std::move(steered);
        } else {
            m_lastQueryEmbed = std::move(posEmb);
        }

        auto t1 = std::chrono::steady_clock::now();
        m_lastQueryMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    } else {
        m_lastQueryMs = 0.0;
    }
    recomputeSearchScores();
}

void Backend::findSimilarToMedia(int index) {
    if (index < 0 || index >= static_cast<int>(m_items.size()))
        return;
    const auto &it = m_items[index];
    const auto &emb = !it.combinedEmbed.empty() ? it.combinedEmbed : it.visualEmbed;
    if (emb.size() != nebula::ClipstralEngine::kEmbedDim) {
        setBanner(tr("Selected video has no embedding yet."), false);
        return;
    }
    m_searchQuery = tr("similar:%1").arg(it.filename);
    m_similarSourceLabel = tr("Similar to %1").arg(it.filename);
    m_similarSourceId = it.id;
    m_lastQueryEmbed = emb;
    m_negativeQueryEmbed.clear();
    m_positiveTerms.clear();
    m_negativeTerms.clear();
    m_lastQueryMs = 0.1;
    // Use a slightly higher cutoff for video-to-video similarity (same modality)
    if (m_searchThreshold < 0.45)
        m_searchThreshold = 0.58;
    recomputeSearchScores();
    setBanner(tr("Showing videos most similar to %1").arg(it.filename), false);
}

void Backend::findSimilarToSection(int mediaIndex, int sectionIndex) {
    if (mediaIndex < 0 || mediaIndex >= static_cast<int>(m_items.size()))
        return;
    const auto &it = m_items[mediaIndex];
    if (sectionIndex < 0 || sectionIndex >= static_cast<int>(it.sections.size()))
        return;
    const auto &sec = it.sections[sectionIndex];
    const auto &emb = !sec.combinedEmbed.empty() ? sec.combinedEmbed : sec.visualEmbed;
    if (emb.size() != nebula::ClipstralEngine::kEmbedDim)
        return;

    m_inspectedIndex = -1;
    emit snakeChanged();
    m_searchQuery = tr("similar:%1@%2").arg(it.filename, formatDuration(sec.startSec));
    m_similarSourceLabel = tr("Similar to %1 @ %2").arg(it.filename, formatDuration(sec.startSec));
    m_similarSourceId = it.id;
    m_lastQueryEmbed = emb;
    m_negativeQueryEmbed.clear();
    m_positiveTerms.clear();
    m_negativeTerms.clear();
    m_lastQueryMs = 0.1;
    if (m_searchThreshold < 0.45)
        m_searchThreshold = 0.55;
    recomputeSearchScores();
    setBanner(tr("Showing videos matching scene %1 of %2").arg(sectionIndex + 1).arg(it.filename), false);
}

void Backend::clearSearch() {
    m_similarSourceLabel.clear();
    m_similarSourceId = -1;
    m_negativeQueryEmbed.clear();
    m_positiveTerms.clear();
    m_negativeTerms.clear();
    if (m_searchThreshold > 0.45)
        m_searchThreshold = 0.28;
    setSearchQuery({});
}

QVariantList Backend::searchMatches() const {
    QVariantList list;
    if (m_searchQuery.trimmed().isEmpty() && m_similarSourceLabel.isEmpty())
        return list;

    std::vector<int> indices;
    indices.reserve(m_items.size());
    for (int i = 0; i < static_cast<int>(m_items.size()); ++i) {
        if (i < static_cast<int>(m_matchFlags.size()) && m_matchFlags[i])
            indices.push_back(i);
    }
    std::sort(indices.begin(), indices.end(), [&](int a, int b) {
        return m_matchScores[a] > m_matchScores[b];
    });

    const int limit = std::min<int>(static_cast<int>(indices.size()), 80);
    list.reserve(limit);
    for (int r = 0; r < limit; ++r) {
        int i = indices[r];
        const auto &it = m_items[i];
        QVariantMap row;
        row["index"] = i;
        row["mediaId"] = static_cast<qint64>(it.id);
        row["filename"] = it.filename;
        row["score"] = double(m_matchScores[i]);
        double ts = (i < static_cast<int>(m_matchTimestamps.size())) ? m_matchTimestamps[i] : -1.0;
        row["timestampSec"] = ts;
        row["timestamp"] = ts >= 0.0 ? formatDuration(ts) : QString();
        QString snip = (i < static_cast<int>(m_matchSnippets.size())) ? m_matchSnippets[i] : QString();
        if (snip.isEmpty())
            snip = it.transcriptPreview;
        row["snippet"] = snip.left(150);
        row["clusterLabel"] = it.clusterLabel;
        row["clusterColor"] = clusterHexColor(it.clusterId);
        row["isSource"] = (it.id == m_similarSourceId);
        list.append(row);
    }
    return list;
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
    const bool isSimilarMode = !m_similarSourceLabel.isEmpty();
    if (qTrim.isEmpty() && !isSimilarMode) {
        emit searchResultsChanged();
        refreshHoveredInfo();
        return;
    }

    const QString qLower = m_positiveTerms.isEmpty() ? qTrim.toLower() : m_positiveTerms.join(' ');
    const bool hasEmbed = (m_lastQueryEmbed.size() == nebula::ClipstralEngine::kEmbedDim);
    const bool hasNegEmbed = (m_negativeQueryEmbed.size() == nebula::ClipstralEngine::kEmbedDim);

    for (size_t i = 0; i < n; ++i) {
        const auto &it = m_items[i];
        float bestScore = -1.0f;
        QString bestSnippet;
        double bestTs = -1.0;

        if (hasEmbed) {
            auto calText = [isSimilarMode](float raw) {
                return isSimilarMode ? std::max(0.0f, raw) : std::max(0.0f, (raw - 0.18f) / 0.82f);
            };
            const float combBias = isSimilarMode ? 0.0f : 0.06f;

            if (!it.visualEmbed.empty())
                bestScore = std::max(bestScore, dotProduct(m_lastQueryEmbed, it.visualEmbed));
            if (!it.textEmbed.empty())
                bestScore = std::max(bestScore, calText(dotProduct(m_lastQueryEmbed, it.textEmbed)));
            if (!it.combinedEmbed.empty())
                bestScore = std::max(bestScore, dotProduct(m_lastQueryEmbed, it.combinedEmbed) - combBias);

            float bestChunkScore = -1.0f;
            for (const auto &ch : it.chunks) {
                float cs = calText(dotProduct(m_lastQueryEmbed, ch.embed));
                const QString chLow = ch.text.toLower();
                if (!isSimilarMode && !qLower.isEmpty() && chLow.contains(qLower))
                    cs = std::max(cs + 0.16f, 0.48f);
                for (const QString &nt : m_negativeTerms) {
                    if (chLow.contains(nt))
                        cs -= 0.25f;
                }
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
                    dotProduct(m_lastQueryEmbed, sec.combinedEmbed) - combBias);
                if (ss > bestScore) {
                    bestScore = ss;
                    if (bestTs < 0.0) {
                        bestTs = sec.startSec;
                        bestSnippet = !sec.snippet.isEmpty() ? sec.snippet : sec.semanticLabel;
                    }
                }
            }

            // Explicit semantic penalty for excluded concepts (`bigfoot -podcast`)
            if (hasNegEmbed) {
                float negSim = 0.0f;
                if (!it.visualEmbed.empty())
                    negSim = std::max(negSim, dotProduct(m_negativeQueryEmbed, it.visualEmbed));
                if (!it.textEmbed.empty())
                    negSim = std::max(negSim, calText(dotProduct(m_negativeQueryEmbed, it.textEmbed)));
                if (negSim > 0.20f)
                    bestScore -= (negSim - 0.16f) * 0.65f;
            }
        } else if (!isSimilarMode) {
            const QString fnLow = it.filename.toLower();
            bool posHit = m_positiveTerms.isEmpty() ? fnLow.contains(qLower) : false;
            for (const QString &pt : m_positiveTerms) {
                if (fnLow.contains(pt))
                    posHit = true;
            }
            if (posHit)
                bestScore = 0.55f;
            for (const auto &ch : it.chunks) {
                const QString chLow = ch.text.toLower();
                bool chunkPos = m_positiveTerms.isEmpty() ? chLow.contains(qLower) : false;
                for (const QString &pt : m_positiveTerms) {
                    if (chLow.contains(pt))
                        chunkPos = true;
                }
                if (chunkPos) {
                    bestScore = 0.65f;
                    bestSnippet = ch.text;
                    bestTs = ch.startSec;
                    break;
                }
            }
        }

        if (!isSimilarMode) {
            const QString fnLow = it.filename.toLower();
            if (!qLower.isEmpty() && fnLow.contains(qLower))
                bestScore = std::max(bestScore, float(m_searchThreshold) + 0.12f);
            for (const QString &nt : m_negativeTerms) {
                if (fnLow.contains(nt) || it.transcriptPreview.toLower().contains(nt))
                    bestScore -= 0.55f;
            }
        }

        if (isSimilarMode && it.id == m_similarSourceId)
            bestScore = 1.0f;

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
        row["locked"] = c.locked;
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
            m["locked"] = c.locked;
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

void Backend::renameCluster(int clusterId, const QString &newLabel) {
    const QString cleaned = newLabel.trimmed();
    if (cleaned.isEmpty())
        return;
    if (!m_store.renameCluster(m_rootDir, clusterId, cleaned, true))
        return;
    for (auto &c : m_clusters) {
        if (c.clusterId == clusterId) {
            c.label = cleaned;
            c.locked = true;
            break;
        }
    }
    for (auto &it : m_items) {
        if (it.clusterId == clusterId)
            it.clusterLabel = cleaned;
    }
    emit clustersChanged();
    emit activeClusterChanged();
    emit libraryChanged();
    setBanner(tr("Renamed & locked cluster to \"%1\".").arg(cleaned), false);
}

void Backend::mergeClusters(int srcClusterId, int dstClusterId) {
    if (srcClusterId == dstClusterId || srcClusterId < 0 || dstClusterId < 0)
        return;
    if (!m_store.mergeClusters(m_rootDir, srcClusterId, dstClusterId))
        return;
    if (m_activeClusterId == srcClusterId)
        m_activeClusterId = dstClusterId;
    reloadLibraryFromStore(false);
    setBanner(tr("Merged clusters cleanly."), false);
}

void Backend::exportClusterPlaylist(int clusterId, bool launchPlayer) {
    QString name = QString("Cluster_%1").arg(clusterId + 1);
    for (const auto &c : m_clusters) {
        if (c.clusterId == clusterId && !c.label.isEmpty()) {
            name = c.label;
            break;
        }
    }
    std::vector<nebula::MediaItem> subset;
    for (const auto &it : m_items) {
        if (it.clusterId == clusterId)
            subset.push_back(it);
    }
    if (subset.empty())
        return;
    QString baseDir = m_rootDir.isEmpty() ? QDir::homePath() : m_rootDir;
    QString path = baseDir + "/" + nebula::Organizer::sanitizeFolderName(name) + ".m3u";
    QString err;
    if (!nebula::Organizer::exportPlaylistM3u(subset, path, err)) {
        setBanner(err, true);
        return;
    }
    setBanner(tr("Exported %1 videos to %2").arg(subset.size()).arg(QFileInfo(path).fileName()), false);
    if (launchPlayer) {
        if (!QStandardPaths::findExecutable("mpv").isEmpty())
            QProcess::startDetached("mpv", {"--playlist=" + path});
        else
            QDesktopServices::openUrl(QUrl::fromLocalFile(path));
    }
}

void Backend::exportSearchPlaylist(bool launchPlayer) {
    std::vector<nebula::MediaItem> subset;
    for (size_t i = 0; i < m_items.size(); ++i) {
        if (i < m_matchFlags.size() && m_matchFlags[i])
            subset.push_back(m_items[i]);
    }
    if (subset.empty()) {
        setBanner(tr("No matching videos to export."), false);
        return;
    }
    QString baseDir = m_rootDir.isEmpty() ? QDir::homePath() : m_rootDir;
    QString slug = nebula::Organizer::sanitizeFolderName(m_searchQuery.isEmpty() ? QString("Search") : m_searchQuery);
    QString path = baseDir + "/nebula_" + slug + ".m3u";
    QString err;
    if (!nebula::Organizer::exportPlaylistM3u(subset, path, err)) {
        setBanner(err, true);
        return;
    }
    setBanner(tr("Exported %1 matches to %2").arg(subset.size()).arg(QFileInfo(path).fileName()), false);
    if (launchPlayer) {
        if (!QStandardPaths::findExecutable("mpv").isEmpty())
            QProcess::startDetached("mpv", {"--playlist=" + path});
        else
            QDesktopServices::openUrl(QUrl::fromLocalFile(path));
    }
}

void Backend::exportClusterSymlinks(int clusterId) {
    QString name = QString("Cluster %1").arg(clusterId + 1);
    for (const auto &c : m_clusters) {
        if (c.clusterId == clusterId && !c.label.isEmpty()) {
            name = c.label;
            break;
        }
    }
    std::vector<nebula::MediaItem> subset;
    for (const auto &it : m_items) {
        if (it.clusterId == clusterId)
            subset.push_back(it);
    }
    if (subset.empty())
        return;
    QString targetRoot = (m_rootDir.isEmpty() ? QFileInfo(subset.front().path).absolutePath() : m_rootDir) + "/_Playlists";
    int created = 0;
    QString err;
    if (nebula::Organizer::exportSymlinks(subset, targetRoot, name, created, err)) {
        setBanner(tr("Created %1 symlinks in _Playlists/%2").arg(created).arg(nebula::Organizer::sanitizeFolderName(name)), false);
    } else {
        setBanner(err, true);
    }
}

void Backend::exportSelectionSymlinks(const QString &folderName) {
    if (m_selectedIds.isEmpty()) {
        setBanner(tr("Select videos first (click or Shift+drag)."), false);
        return;
    }
    if (folderName.trimmed().isEmpty()) {
        setBanner(tr("Enter a virtual folder name for symlinks."), false);
        return;
    }
    std::vector<nebula::MediaItem> subset;
    for (const auto &it : m_items) {
        if (m_selectedIds.contains(it.id))
            subset.push_back(it);
    }
    QString targetRoot = (m_rootDir.isEmpty() ? QFileInfo(subset.front().path).absolutePath() : m_rootDir) + "/_Playlists";
    int created = 0;
    QString err;
    if (nebula::Organizer::exportSymlinks(subset, targetRoot, folderName, created, err)) {
        setBanner(tr("Created %1 symlinks in _Playlists/%2 (originals untouched).").arg(created).arg(nebula::Organizer::sanitizeFolderName(folderName)), false);
    } else {
        setBanner(err, true);
    }
}

QVariantList Backend::duplicatePairs() const {
    QVariantList list;
    list.reserve(static_cast<int>(m_duplicates.size()));
    for (const auto &dp : m_duplicates) {
        QVariantMap row;
        row["indexA"] = dp.indexA;
        row["indexB"] = dp.indexB;
        row["mediaIdA"] = static_cast<qint64>(dp.idA);
        row["mediaIdB"] = static_cast<qint64>(dp.idB);
        row["filenameA"] = dp.filenameA;
        row["filenameB"] = dp.filenameB;
        row["pathA"] = dp.pathA;
        row["pathB"] = dp.pathB;
        row["similarity"] = double(dp.similarity);
        row["durationA"] = formatDuration(dp.durationA);
        row["durationB"] = formatDuration(dp.durationB);
        row["sizeMbA"] = double(dp.sizeA) / (1024.0 * 1024.0);
        row["sizeMbB"] = double(dp.sizeB) / (1024.0 * 1024.0);
        list.append(row);
    }
    return list;
}

void Backend::scanDuplicates(double minSimilarity) {
    m_duplicates = nebula::Organizer::findNearDuplicates(m_items, float(std::clamp(minSimilarity, 0.80, 0.999)));
    emit duplicatesChanged();
    if (m_duplicates.empty())
        setBanner(tr("No near-duplicates found above %1% similarity.").arg(int(std::llround(minSimilarity * 100))), false);
    else
        setBanner(tr("Found %1 near-duplicate pair(s) above %2%.").arg(m_duplicates.size()).arg(int(std::llround(minSimilarity * 100))), false);
}

void Backend::clearDuplicates() {
    if (m_duplicates.empty())
        return;
    m_duplicates.clear();
    emit duplicatesChanged();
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
    if (!m_rootDir.isEmpty() && !m_items.empty())
        m_store.registerLibrary(m_rootDir);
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
    emit librariesChanged();
    emit clustersChanged();
    emit layoutModeChanged();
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
