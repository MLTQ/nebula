#include "organizer.h"
#include "umap_cuda.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QSet>

#include <algorithm>
#include <cmath>

namespace nebula {

namespace {

float dotVec(const std::vector<float> &a, const std::vector<float> &b) {
    if (a.size() != b.size() || a.empty())
        return 0.0f;
    float s = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
        s += a[i] * b[i];
    return s;
}

const QStringList &defaultTopicBank() {
    static const QStringList topics = {
        "Podcasts & Interviews",
        "Nature & Wildlife",
        "Cryptids & Mysteries",
        "Cooking & Food",
        "Coding & Technology",
        "Gaming & Esports",
        "Music & Concerts",
        "Travel & Cities",
        "Sports & Fitness",
        "Cars & Vehicles",
        "Science & Space",
        "Movies & Animation",
        "News & Commentary",
        "Tutorials & Education",
        "Comedy & Sketches",
        "Vlogs & Lifestyle",
        "Art & Design",
        "History & Documentaries",
        "Pets & Animals",
        "Screen Recordings"
    };
    return topics;
}

void removeEmptyParentDirs(const QString &filePath, const QString &stopAtDir) {
    QDir dir = QFileInfo(filePath).dir();
    const QString stopClean = QDir::cleanPath(stopAtDir);
    while (dir.exists() && QDir::cleanPath(dir.absolutePath()) != stopClean && !dir.isRoot()) {
        if (!dir.entryList(QDir::NoDotAndDotDot | QDir::AllEntries).isEmpty())
            break;
        QString name = dir.dirName();
        if (!dir.cdUp())
            break;
        if (!dir.rmdir(name))
            break;
    }
}

} // namespace

Organizer::Organizer(MediaStore &store, ClipstralEngine *engine, BpeTokenizer *tokenizer)
    : m_store(store), m_engine(engine), m_tokenizer(tokenizer) {}

QString Organizer::sanitizeFolderName(const QString &name) {
    QString s = name.trimmed();
    static const QRegularExpression bad(R"([/\\:*?"<>|]+)");
    s.replace(bad, " ");
    static const QRegularExpression ws(R"(\s+)");
    s.replace(ws, " ");
    s = s.trimmed();
    if (s.isEmpty() || s == "." || s == "..")
        return "Unsorted";
    return s;
}

QString Organizer::resolveCollisionFreePath(const QString &desiredPath, std::vector<QString> &reservedPaths) {
    auto isTaken = [&](const QString &p) {
        if (QFileInfo::exists(p))
            return true;
        return std::find(reservedPaths.begin(), reservedPaths.end(), p) != reservedPaths.end();
    };
    if (!isTaken(desiredPath)) {
        reservedPaths.push_back(desiredPath);
        return desiredPath;
    }
    QFileInfo fi(desiredPath);
    const QString dir = fi.absolutePath();
    const QString base = fi.completeBaseName();
    const QString ext = fi.suffix();
    for (int n = 2; n < 10000; ++n) {
        QString cand = ext.isEmpty()
            ? QString("%1/%2_%3").arg(dir, base).arg(n)
            : QString("%1/%2_%3.%4").arg(dir, base).arg(n).arg(ext);
        if (!isTaken(cand)) {
            reservedPaths.push_back(cand);
            return cand;
        }
    }
    return desiredPath;
}

bool Organizer::moveFileAtomic(const QString &src, const QString &dst, QString &errorOut) {
    if (QDir::cleanPath(src) == QDir::cleanPath(dst))
        return true;
    QDir().mkpath(QFileInfo(dst).absolutePath());
    if (QFile::rename(src, dst))
        return true;

    // Cross-filesystem fallback: copy to sibling temp file, then rename atomically, then remove source.
    const QString tmpDst = dst + ".nebula_tmp";
    QFile::remove(tmpDst);
    if (!QFile::copy(src, tmpDst)) {
        errorOut = QString("Failed to copy %1 to %2").arg(src, dst);
        return false;
    }
    if (!QFile::rename(tmpDst, dst)) {
        QFile::remove(tmpDst);
        errorOut = QString("Failed to finalize move to %1").arg(dst);
        return false;
    }
    if (!QFile::remove(src)) {
        errorOut = QString("Copied to %1 but failed to remove original %2").arg(dst, src);
        return false;
    }
    return true;
}

float Organizer::scoreItemAgainstQuery(const MediaItem &item, const std::vector<float> &queryEmbed) {
    auto calText = [](float raw) { return std::max(0.0f, (raw - 0.18f) / 0.82f); };
    float best = -1.0f;
    if (!item.visualEmbed.empty())
        best = std::max(best, dotVec(queryEmbed, item.visualEmbed));
    if (!item.textEmbed.empty())
        best = std::max(best, calText(dotVec(queryEmbed, item.textEmbed)));
    if (!item.combinedEmbed.empty())
        best = std::max(best, dotVec(queryEmbed, item.combinedEmbed) - 0.06f);
    for (const auto &ch : item.chunks) {
        if (!ch.embed.empty())
            best = std::max(best, calText(dotVec(queryEmbed, ch.embed)));
    }
    return best;
}

MovePlan Organizer::planAutoClusters(const std::vector<MediaItem> &items,
                                     const QString &targetRootDir,
                                     const QString &embeddingMode,
                                     int requestedK) {
    MovePlan plan;
    plan.description = "Auto-cluster organize";
    if (items.empty())
        return plan;

    const int n = static_cast<int>(items.size());
    int dim = 0;
    for (const auto &it : items) {
        if (!it.combinedEmbed.empty()) { dim = static_cast<int>(it.combinedEmbed.size()); break; }
        if (!it.visualEmbed.empty()) { dim = static_cast<int>(it.visualEmbed.size()); break; }
    }
    if (dim <= 0)
        return plan;

    std::vector<float> flat(static_cast<size_t>(n) * dim, 0.0f);
    for (int i = 0; i < n; ++i) {
        const auto *src = &items[i].combinedEmbed;
        if (embeddingMode == "visual" && static_cast<int>(items[i].visualEmbed.size()) == dim)
            src = &items[i].visualEmbed;
        else if (embeddingMode == "transcript" && static_cast<int>(items[i].textEmbed.size()) == dim)
            src = &items[i].textEmbed;
        else if (static_cast<int>(src->size()) != dim && static_cast<int>(items[i].visualEmbed.size()) == dim)
            src = &items[i].visualEmbed;
        if (static_cast<int>(src->size()) == dim)
            std::copy(src->begin(), src->end(), &flat[static_cast<size_t>(i) * dim]);
    }

    auto cl = clusterEmbeddings(flat, n, dim, requestedK);
    if (cl.numClusters <= 0)
        return plan;

    // Label each cluster centroid via zero-shot Clipstral topic scoring when engine is loaded
    std::vector<QString> labels(cl.numClusters);
    if (m_engine && m_engine->isLoaded() && m_tokenizer && m_tokenizer->isLoaded() &&
        dim == ClipstralEngine::kEmbedDim) {
        const auto &topics = defaultTopicBank();
        std::vector<std::vector<float>> topicEmbeds;
        topicEmbeds.reserve(topics.size());
        for (const QString &t : topics)
            topicEmbeds.push_back(m_engine->encodeText(m_tokenizer->encode(t)));

        QSet<QString> used;
        for (int c = 0; c < cl.numClusters; ++c) {
            int bestIdx = -1;
            float bestSim = -2.0f;
            for (int t = 0; t < topics.size(); ++t) {
                float sim = dotVec(cl.centroids[c], topicEmbeds[t]);
                if (sim > bestSim && !used.contains(topics[t])) {
                    bestSim = sim;
                    bestIdx = t;
                }
            }
            if (bestIdx >= 0 && bestSim > 0.14f) {
                labels[c] = sanitizeFolderName(topics[bestIdx]);
                used.insert(topics[bestIdx]);
            } else {
                labels[c] = QString("Cluster %1").arg(c + 1);
            }
        }
    } else {
        for (int c = 0; c < cl.numClusters; ++c)
            labels[c] = QString("Cluster %1").arg(c + 1);
    }

    const QString root = QDir::cleanPath(targetRootDir);
    std::vector<QString> reserved;
    for (int i = 0; i < n; ++i) {
        int c = cl.assignments[i];
        const QString bucket = labels[c];
        const QString desired = root + "/" + bucket + "/" + items[i].filename;
        if (QDir::cleanPath(items[i].path) == QDir::cleanPath(desired))
            continue;
        QString resolved = resolveCollisionFreePath(desired, reserved);
        float score = dotVec(
            items[i].combinedEmbed.empty() ? items[i].visualEmbed : items[i].combinedEmbed,
            cl.centroids[c]);
        plan.moves.push_back({
            items[i].id,
            items[i].filename,
            items[i].path,
            resolved,
            bucket,
            score,
            resolved != desired
        });
    }
    return plan;
}

MovePlan Organizer::planPromptBuckets(const std::vector<MediaItem> &items,
                                      const QString &targetRootDir,
                                      const QStringList &bucketPrompts,
                                      float minScore) {
    MovePlan plan;
    plan.description = QString("Organize into %1 prompt buckets").arg(bucketPrompts.size());
    if (items.empty() || bucketPrompts.isEmpty() || !m_engine || !m_engine->isLoaded() ||
        !m_tokenizer || !m_tokenizer->isLoaded())
        return plan;

    std::vector<QString> folderNames;
    std::vector<std::vector<float>> promptEmbeds;
    for (const QString &raw : bucketPrompts) {
        QString trimmed = raw.trimmed();
        if (trimmed.isEmpty())
            continue;
        folderNames.push_back(sanitizeFolderName(trimmed));
        promptEmbeds.push_back(m_engine->encodeText(m_tokenizer->encode(trimmed)));
    }
    if (folderNames.empty())
        return plan;

    const QString root = QDir::cleanPath(targetRootDir);
    std::vector<QString> reserved;

    for (const auto &it : items) {
        int bestBucket = -1;
        float bestScore = -2.0f;
        for (size_t b = 0; b < promptEmbeds.size(); ++b) {
            float sc = scoreItemAgainstQuery(it, promptEmbeds[b]);
            if (sc > bestScore) {
                bestScore = sc;
                bestBucket = static_cast<int>(b);
            }
        }
        if (bestBucket < 0 || bestScore < minScore)
            continue;

        const QString &bucket = folderNames[bestBucket];
        const QString desired = root + "/" + bucket + "/" + it.filename;
        if (QDir::cleanPath(it.path) == QDir::cleanPath(desired))
            continue;
        QString resolved = resolveCollisionFreePath(desired, reserved);
        plan.moves.push_back({
            it.id,
            it.filename,
            it.path,
            resolved,
            bucket,
            bestScore,
            resolved != desired
        });
    }
    return plan;
}

MovePlan Organizer::planManualSelection(const std::vector<MediaItem> &items,
                                        const std::vector<int64_t> &selectedIds,
                                        const QString &targetRootDir,
                                        const QString &folderName) {
    MovePlan plan;
    const QString bucket = sanitizeFolderName(folderName);
    plan.description = QString("Move %1 items to %2").arg(selectedIds.size()).arg(bucket);

    QSet<int64_t> idSet;
    for (int64_t id : selectedIds)
        idSet.insert(id);

    const QString root = QDir::cleanPath(targetRootDir);
    std::vector<QString> reserved;
    for (const auto &it : items) {
        if (!idSet.contains(it.id))
            continue;
        const QString desired = root + "/" + bucket + "/" + it.filename;
        if (QDir::cleanPath(it.path) == QDir::cleanPath(desired))
            continue;
        QString resolved = resolveCollisionFreePath(desired, reserved);
        plan.moves.push_back({
            it.id,
            it.filename,
            it.path,
            resolved,
            bucket,
            1.0f,
            resolved != desired
        });
    }
    return plan;
}

bool Organizer::applyPlan(const MovePlan &plan, int &movedCountOut, QString &errorOut) {
    movedCountOut = 0;
    if (plan.moves.empty())
        return true;

    std::vector<MoveEntry> completed;
    completed.reserve(plan.moves.size());

    for (const auto &m : plan.moves) {
        if (!QFileInfo::exists(m.srcPath))
            continue;
        if (!moveFileAtomic(m.srcPath, m.dstPath, errorOut)) {
            // Roll back already-completed moves in this batch so disk stays consistent
            QString rollbackErr;
            for (auto it = completed.rbegin(); it != completed.rend(); ++it) {
                moveFileAtomic(it->dstPath, it->srcPath, rollbackErr);
                m_store.updateItemPath(it->mediaId, it->srcPath);
            }
            return false;
        }
        m_store.updateItemPath(m.mediaId, m.dstPath);
        completed.push_back({m.mediaId, m.srcPath, m.dstPath});
        ++movedCountOut;
    }

    if (!completed.empty())
        m_store.recordMoveBatch(plan.description, completed);
    return true;
}

bool Organizer::undoLatest(int &restoredCountOut, QString &descriptionOut, QString &errorOut) {
    restoredCountOut = 0;
    MoveBatch batch;
    if (!m_store.latestUndoableBatch(batch)) {
        errorOut = "Nothing to undo";
        return false;
    }
    descriptionOut = batch.description;

    for (auto it = batch.entries.rbegin(); it != batch.entries.rend(); ++it) {
        if (!QFileInfo::exists(it->dstPath))
            continue;
        if (!moveFileAtomic(it->dstPath, it->srcPath, errorOut))
            return false;
        m_store.updateItemPath(it->mediaId, it->srcPath);
        removeEmptyParentDirs(it->dstPath, QFileInfo(it->srcPath).absolutePath());
        ++restoredCountOut;
    }
    m_store.markBatchUndone(batch.batchId, true);
    return true;
}

bool Organizer::redoLatest(int &movedCountOut, QString &descriptionOut, QString &errorOut) {
    movedCountOut = 0;
    MoveBatch batch;
    if (!m_store.latestRedoableBatch(batch)) {
        errorOut = "Nothing to redo";
        return false;
    }
    descriptionOut = batch.description;

    for (const auto &e : batch.entries) {
        if (!QFileInfo::exists(e.srcPath))
            continue;
        if (!moveFileAtomic(e.srcPath, e.dstPath, errorOut))
            return false;
        m_store.updateItemPath(e.mediaId, e.dstPath);
        ++movedCountOut;
    }
    m_store.markBatchUndone(batch.batchId, false);
    return true;
}

} // namespace nebula
