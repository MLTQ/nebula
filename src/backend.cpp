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

} // namespace

Backend::Backend(const QString &dbPath, const QString &modelDir, FilePicker *picker, QObject *parent)
    : QObject(parent),
      m_dbPath(dbPath.isEmpty() ? defaultDbPath() : dbPath),
      m_modelDir(modelDir.isEmpty() ? defaultModelDir() : modelDir),
      m_picker(picker) {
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
        reloadLibraryFromStore();
    }
}

Backend::~Backend() {
    m_cancelIndex.store(true);
    if (m_workerThread.joinable())
        m_workerThread.join();
    if (m_loaderThread.joinable())
        m_loaderThread.join();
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
    if (seconds <= 0.0)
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
    m_selectedIds.clear();
    m_plan = {};
    emit selectionChanged();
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
                }, Qt::QueuedConnection);
            },
            err);

        QMetaObject::invokeMethod(this, [this, ok, err, finalProg]() {
            m_indexing = false;
            emit indexingChanged();
            reloadLibraryFromStore();
            if (ok) {
                setBanner(tr("Indexed %1 new, %2 cached (%3 total)")
                              .arg(finalProg.indexed)
                              .arg(finalProg.skipped)
                              .arg(m_items.size()),
                          false);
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
            // Calibrate same-modality text-to-text cosine onto the cross-modal text-to-visual scale
            // so a single intuitive cutoff works cleanly for both visual footage and spoken podcasts.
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
                // Precision boost when the exact search phrase appears verbatim in spoken transcript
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
        } else {
            // Offline fallback when model isn't loaded yet: substring matching on filename & transcript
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

        // Exact filename match bonus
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
    if (m_hoveredIndex == index)
        return;
    m_hoveredIndex = index;
    refreshHoveredInfo();
}

void Backend::refreshHoveredInfo() {
    QVariantMap info;
    if (m_hoveredIndex >= 0 && m_hoveredIndex < static_cast<int>(m_items.size())) {
        const auto &it = m_items[m_hoveredIndex];
        info["valid"] = true;
        info["index"] = m_hoveredIndex;
        info["filename"] = it.filename;
        info["path"] = it.path;
        info["folder"] = QFileInfo(it.folder).fileName();
        info["duration"] = formatDuration(it.durationSec);
        info["resolution"] = (it.width > 0 && it.height > 0)
            ? QString("%1×%2").arg(it.width).arg(it.height)
            : QString();
        info["mediaType"] = it.mediaType;
        info["clusterId"] = it.clusterId;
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

void Backend::openMedia(int index) {
    if (index < 0 || index >= static_cast<int>(m_items.size()))
        return;
    const auto &it = m_items[index];
    if (!QFileInfo::exists(it.path)) {
        setBanner(tr("File no longer exists: %1").arg(it.filename), true);
        return;
    }

    // If a transcript timestamp matched and mpv is installed as default/available,
    // allow jumping directly to the matching moment; otherwise launch system default player.
    double ts = (index < static_cast<int>(m_matchTimestamps.size())) ? m_matchTimestamps[index] : -1.0;
    if (ts > 3.0 && it.mediaType == "video") {
        QProcess mimeCheck;
        mimeCheck.start("xdg-mime", {"query", "default", "video/mp4"});
        if (mimeCheck.waitForFinished(1500)) {
            QString def = QString::fromUtf8(mimeCheck.readAllStandardOutput()).trimmed();
            if (def.contains("mpv", Qt::CaseInsensitive) && !QStandardPaths::findExecutable("mpv").isEmpty()) {
                QProcess::startDetached("mpv", {QString("--start=%1").arg(ts, 0, 'f', 1), it.path});
                return;
            }
        }
    }

    if (!QDesktopServices::openUrl(QUrl::fromLocalFile(it.path))) {
        QProcess::startDetached("xdg-open", {it.path});
    }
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

void Backend::reloadLibraryFromStore() {
    m_items = m_store.loadAll(m_rootDir);
    if (m_rootDir.isEmpty() && !m_items.empty()) {
        // Derive common root if loading previously cached items on startup
        m_rootDir = m_items.front().folder;
    }
    emit libraryChanged();
    emit historyChanged();
    recomputeSearchScores();
}

void Backend::setBanner(const QString &text, bool isError) {
    m_statusBanner = text;
    m_statusIsError = isError;
    emit statusBannerChanged();
}
