#include "media_store.h"

#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <QHash>
#include <sqlite3.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace nebula {

namespace {

std::vector<float> blobToFloats(const void *blob, int bytes) {
    if (!blob || bytes <= 0 || (bytes % static_cast<int>(sizeof(float))) != 0)
        return {};
    std::vector<float> out(static_cast<size_t>(bytes) / sizeof(float));
    std::memcpy(out.data(), blob, static_cast<size_t>(bytes));
    return out;
}

} // namespace

MediaStore::MediaStore() = default;
MediaStore::~MediaStore() { close(); }

bool MediaStore::execSql(const char *sql, QString &errorOut) {
    char *err = nullptr;
    int rc = sqlite3_exec(m_db, sql, nullptr, nullptr, &err);
    if (rc != SQLITE_OK) {
        errorOut = err ? QString::fromUtf8(err) : QString("SQLite error %1").arg(rc);
        sqlite3_free(err);
        return false;
    }
    return true;
}

void MediaStore::ensureColumn(const char *table, const char *colName, const char *colDef) {
    QString sql = QString("ALTER TABLE %1 ADD COLUMN %2 %3;").arg(table, colName, colDef);
    sqlite3_exec(m_db, sql.toUtf8().constData(), nullptr, nullptr, nullptr);
}

bool MediaStore::open(const QString &dbPath, QString &errorOut) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    close();
    QDir().mkpath(QFileInfo(dbPath).absolutePath());
    int rc = sqlite3_open(dbPath.toUtf8().constData(), &m_db);
    if (rc != SQLITE_OK) {
        errorOut = m_db ? QString::fromUtf8(sqlite3_errmsg(m_db)) : QString("Failed to open SQLite DB");
        close();
        return false;
    }
    sqlite3_busy_timeout(m_db, 5000);

    const char *schema = R"SQL(
        PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;
        CREATE TABLE IF NOT EXISTS app_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS concept_cache (
            label TEXT PRIMARY KEY,
            embed BLOB NOT NULL
        );
        CREATE TABLE IF NOT EXISTS libraries (
            root_dir TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            last_opened TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS media_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            path TEXT UNIQUE NOT NULL,
            filename TEXT NOT NULL,
            folder TEXT NOT NULL,
            mtime INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL,
            duration_sec REAL NOT NULL DEFAULT 0,
            width INTEGER NOT NULL DEFAULT 0,
            height INTEGER NOT NULL DEFAULT 0,
            media_type TEXT NOT NULL DEFAULT 'video',
            thumbnail_jpg BLOB,
            visual_embed BLOB,
            text_embed BLOB,
            combined_embed BLOB,
            transcript_preview TEXT NOT NULL DEFAULT '',
            pos_x REAL NOT NULL DEFAULT 0,
            pos_y REAL NOT NULL DEFAULT 0,
            pos_z REAL NOT NULL DEFAULT 0,
            cluster_id INTEGER NOT NULL DEFAULT -1,
            cluster_prob REAL NOT NULL DEFAULT 1.0,
            cluster_label TEXT NOT NULL DEFAULT ''
        );
        CREATE TABLE IF NOT EXISTS transcript_chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            media_id INTEGER NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            text TEXT NOT NULL,
            embed BLOB
        );
        CREATE INDEX IF NOT EXISTS idx_chunks_media ON transcript_chunks(media_id);
        CREATE TABLE IF NOT EXISTS video_sections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            media_id INTEGER NOT NULL REFERENCES media_items(id) ON DELETE CASCADE,
            section_idx INTEGER NOT NULL,
            start_sec REAL NOT NULL,
            end_sec REAL NOT NULL,
            thumbnail_jpg BLOB,
            visual_embed BLOB,
            text_embed BLOB,
            combined_embed BLOB,
            semantic_label TEXT NOT NULL DEFAULT '',
            label_score REAL NOT NULL DEFAULT 0,
            snippet TEXT NOT NULL DEFAULT '',
            pos_x REAL NOT NULL DEFAULT 0,
            pos_y REAL NOT NULL DEFAULT 0,
            pos_z REAL NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS idx_sections_media ON video_sections(media_id);
        CREATE TABLE IF NOT EXISTS gmm_clusters (
            root_dir TEXT NOT NULL,
            cluster_id INTEGER NOT NULL,
            label TEXT NOT NULL,
            member_count INTEGER NOT NULL DEFAULT 0,
            center_x REAL NOT NULL DEFAULT 0,
            center_y REAL NOT NULL DEFAULT 0,
            center_z REAL NOT NULL DEFAULT 0,
            radius REAL NOT NULL DEFAULT 0.25,
            aic_score REAL NOT NULL DEFAULT 0,
            PRIMARY KEY (root_dir, cluster_id)
        );
        CREATE TABLE IF NOT EXISTS move_batches (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            description TEXT NOT NULL,
            undone INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE IF NOT EXISTS move_entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id INTEGER NOT NULL REFERENCES move_batches(id) ON DELETE CASCADE,
            media_id INTEGER NOT NULL,
            src_path TEXT NOT NULL,
            dst_path TEXT NOT NULL
        );
    )SQL";

    if (!execSql(schema, errorOut)) {
        close();
        return false;
    }

    // Forward-migrate existing databases created before GMM posterior/label/lock columns existed
    ensureColumn("media_items", "cluster_prob", "REAL NOT NULL DEFAULT 1.0");
    ensureColumn("media_items", "cluster_label", "TEXT NOT NULL DEFAULT ''");
    ensureColumn("gmm_clusters", "locked", "INTEGER NOT NULL DEFAULT 0");
    return true;
}

void MediaStore::close() {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (m_db) {
        sqlite3_close(m_db);
        m_db = nullptr;
    }
}

bool MediaStore::isUpToDate(const QString &path, int64_t mtime, int64_t sizeBytes, bool requireSections) const {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db)
        return false;
    const char *sql =
        "SELECT m.id, m.mtime, m.size_bytes, m.media_type, "
        "(SELECT COUNT(*) FROM video_sections s WHERE s.media_id = m.id) "
        "FROM media_items m WHERE m.path = ?;";
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return false;
    const QByteArray pathUtf8 = path.toUtf8();
    sqlite3_bind_text(stmt, 1, pathUtf8.constData(), pathUtf8.size(), SQLITE_TRANSIENT);
    bool match = false;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        int64_t dbMtime = sqlite3_column_int64(stmt, 1);
        int64_t dbSize = sqlite3_column_int64(stmt, 2);
        QString mediaType = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 3)));
        int secCount = sqlite3_column_int(stmt, 4);
        bool sectionsOk = (!requireSections || mediaType != "video" || secCount > 0);
        match = (dbMtime == mtime && dbSize == sizeBytes && sectionsOk);
    }
    sqlite3_finalize(stmt);
    return match;
}

int64_t MediaStore::upsertItem(const MediaItem &item) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db)
        return -1;

    QString err;
    execSql("BEGIN IMMEDIATE;", err);

    const char *sql = R"SQL(
        INSERT INTO media_items(
            path, filename, folder, mtime, size_bytes, duration_sec, width, height,
            media_type, thumbnail_jpg, visual_embed, text_embed, combined_embed,
            transcript_preview, pos_x, pos_y, pos_z, cluster_id, cluster_prob, cluster_label
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        ON CONFLICT(path) DO UPDATE SET
            filename=excluded.filename,
            folder=excluded.folder,
            mtime=excluded.mtime,
            size_bytes=excluded.size_bytes,
            duration_sec=excluded.duration_sec,
            width=excluded.width,
            height=excluded.height,
            media_type=excluded.media_type,
            thumbnail_jpg=excluded.thumbnail_jpg,
            visual_embed=excluded.visual_embed,
            text_embed=excluded.text_embed,
            combined_embed=excluded.combined_embed,
            transcript_preview=excluded.transcript_preview
        RETURNING id;
    )SQL";

    sqlite3_stmt *stmt = nullptr;
    int64_t id = -1;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) == SQLITE_OK) {
        const QByteArray p = item.path.toUtf8();
        const QByteArray fn = item.filename.toUtf8();
        const QByteArray fl = item.folder.toUtf8();
        const QByteArray mt = item.mediaType.toUtf8();
        const QByteArray tp = item.transcriptPreview.toUtf8();
        const QByteArray cl = item.clusterLabel.toUtf8();

        sqlite3_bind_text(stmt, 1, p.constData(), p.size(), SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 2, fn.constData(), fn.size(), SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 3, fl.constData(), fl.size(), SQLITE_TRANSIENT);
        sqlite3_bind_int64(stmt, 4, item.mtime);
        sqlite3_bind_int64(stmt, 5, item.sizeBytes);
        sqlite3_bind_double(stmt, 6, item.durationSec);
        sqlite3_bind_int(stmt, 7, item.width);
        sqlite3_bind_int(stmt, 8, item.height);
        sqlite3_bind_text(stmt, 9, mt.constData(), mt.size(), SQLITE_TRANSIENT);
        sqlite3_bind_blob(stmt, 10, item.thumbnailJpg.constData(), item.thumbnailJpg.size(), SQLITE_TRANSIENT);
        sqlite3_bind_blob(stmt, 11, item.visualEmbed.data(), static_cast<int>(item.visualEmbed.size() * sizeof(float)), SQLITE_TRANSIENT);
        sqlite3_bind_blob(stmt, 12, item.textEmbed.data(), static_cast<int>(item.textEmbed.size() * sizeof(float)), SQLITE_TRANSIENT);
        sqlite3_bind_blob(stmt, 13, item.combinedEmbed.data(), static_cast<int>(item.combinedEmbed.size() * sizeof(float)), SQLITE_TRANSIENT);
        sqlite3_bind_text(stmt, 14, tp.constData(), tp.size(), SQLITE_TRANSIENT);
        sqlite3_bind_double(stmt, 15, item.posX);
        sqlite3_bind_double(stmt, 16, item.posY);
        sqlite3_bind_double(stmt, 17, item.posZ);
        sqlite3_bind_int(stmt, 18, item.clusterId);
        sqlite3_bind_double(stmt, 19, item.clusterProb);
        sqlite3_bind_text(stmt, 20, cl.constData(), cl.size(), SQLITE_TRANSIENT);

        if (sqlite3_step(stmt) == SQLITE_ROW)
            id = sqlite3_column_int64(stmt, 0);
        sqlite3_finalize(stmt);
    }

    if (id > 0) {
        sqlite3_stmt *delStmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "DELETE FROM transcript_chunks WHERE media_id = ?;", -1, &delStmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_int64(delStmt, 1, id);
            sqlite3_step(delStmt);
            sqlite3_finalize(delStmt);
        }
        if (sqlite3_prepare_v2(m_db, "DELETE FROM video_sections WHERE media_id = ?;", -1, &delStmt, nullptr) == SQLITE_OK) {
            sqlite3_bind_int64(delStmt, 1, id);
            sqlite3_step(delStmt);
            sqlite3_finalize(delStmt);
        }

        if (!item.chunks.empty()) {
            const char *csql = "INSERT INTO transcript_chunks(media_id, start_sec, end_sec, text, embed) VALUES(?,?,?,?,?);";
            sqlite3_stmt *cstmt = nullptr;
            if (sqlite3_prepare_v2(m_db, csql, -1, &cstmt, nullptr) == SQLITE_OK) {
                for (const auto &ch : item.chunks) {
                    const QByteArray txt = ch.text.toUtf8();
                    sqlite3_reset(cstmt);
                    sqlite3_bind_int64(cstmt, 1, id);
                    sqlite3_bind_double(cstmt, 2, ch.startSec);
                    sqlite3_bind_double(cstmt, 3, ch.endSec);
                    sqlite3_bind_text(cstmt, 4, txt.constData(), txt.size(), SQLITE_TRANSIENT);
                    sqlite3_bind_blob(cstmt, 5, ch.embed.data(), static_cast<int>(ch.embed.size() * sizeof(float)), SQLITE_TRANSIENT);
                    sqlite3_step(cstmt);
                }
                sqlite3_finalize(cstmt);
            }
        }

        if (!item.sections.empty()) {
            const char *ssql = R"SQL(
                INSERT INTO video_sections(
                    media_id, section_idx, start_sec, end_sec, thumbnail_jpg,
                    visual_embed, text_embed, combined_embed, semantic_label,
                    label_score, snippet, pos_x, pos_y, pos_z
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?);
            )SQL";
            sqlite3_stmt *sstmt = nullptr;
            if (sqlite3_prepare_v2(m_db, ssql, -1, &sstmt, nullptr) == SQLITE_OK) {
                for (const auto &sec : item.sections) {
                    const QByteArray lbl = sec.semanticLabel.toUtf8();
                    const QByteArray snip = sec.snippet.toUtf8();
                    sqlite3_reset(sstmt);
                    sqlite3_bind_int64(sstmt, 1, id);
                    sqlite3_bind_int(sstmt, 2, sec.sectionIndex);
                    sqlite3_bind_double(sstmt, 3, sec.startSec);
                    sqlite3_bind_double(sstmt, 4, sec.endSec);
                    sqlite3_bind_blob(sstmt, 5, sec.thumbnailJpg.constData(), sec.thumbnailJpg.size(), SQLITE_TRANSIENT);
                    sqlite3_bind_blob(sstmt, 6, sec.visualEmbed.data(), static_cast<int>(sec.visualEmbed.size() * sizeof(float)), SQLITE_TRANSIENT);
                    sqlite3_bind_blob(sstmt, 7, sec.textEmbed.data(), static_cast<int>(sec.textEmbed.size() * sizeof(float)), SQLITE_TRANSIENT);
                    sqlite3_bind_blob(sstmt, 8, sec.combinedEmbed.data(), static_cast<int>(sec.combinedEmbed.size() * sizeof(float)), SQLITE_TRANSIENT);
                    sqlite3_bind_text(sstmt, 9, lbl.constData(), lbl.size(), SQLITE_TRANSIENT);
                    sqlite3_bind_double(sstmt, 10, sec.labelScore);
                    sqlite3_bind_text(sstmt, 11, snip.constData(), snip.size(), SQLITE_TRANSIENT);
                    sqlite3_bind_double(sstmt, 12, sec.posX);
                    sqlite3_bind_double(sstmt, 13, sec.posY);
                    sqlite3_bind_double(sstmt, 14, sec.posZ);
                    sqlite3_step(sstmt);
                }
                sqlite3_finalize(sstmt);
            }
        }
    }

    execSql("COMMIT;", err);
    return id;
}

std::vector<MediaItem> MediaStore::loadAll(const QString &rootDirPrefix) const {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    std::vector<MediaItem> out;
    if (!m_db)
        return out;

    QString sqlStr =
        "SELECT id, path, filename, folder, mtime, size_bytes, duration_sec, width, height, "
        "media_type, thumbnail_jpg, visual_embed, text_embed, combined_embed, "
        "transcript_preview, pos_x, pos_y, pos_z, cluster_id, cluster_prob, cluster_label FROM media_items ";
    const bool filter = !rootDirPrefix.isEmpty();
    if (filter)
        sqlStr += "WHERE path LIKE ? ";
    sqlStr += "ORDER BY id ASC;";

    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sqlStr.toUtf8().constData(), -1, &stmt, nullptr) != SQLITE_OK)
        return out;

    QByteArray likePattern;
    if (filter) {
        QString pref = QDir::cleanPath(rootDirPrefix);
        if (!pref.endsWith('/'))
            pref += '/';
        likePattern = (pref + "%").toUtf8();
        sqlite3_bind_text(stmt, 1, likePattern.constData(), likePattern.size(), SQLITE_TRANSIENT);
    }

    QHash<int64_t, size_t> idToIndex;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        MediaItem it;
        it.id = sqlite3_column_int64(stmt, 0);
        it.path = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 1)));
        it.filename = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 2)));
        it.folder = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 3)));
        it.mtime = sqlite3_column_int64(stmt, 4);
        it.sizeBytes = sqlite3_column_int64(stmt, 5);
        it.durationSec = sqlite3_column_double(stmt, 6);
        it.width = sqlite3_column_int(stmt, 7);
        it.height = sqlite3_column_int(stmt, 8);
        it.mediaType = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 9)));
        if (const void *tb = sqlite3_column_blob(stmt, 10))
            it.thumbnailJpg = QByteArray(static_cast<const char *>(tb), sqlite3_column_bytes(stmt, 10));
        it.visualEmbed = blobToFloats(sqlite3_column_blob(stmt, 11), sqlite3_column_bytes(stmt, 11));
        it.textEmbed = blobToFloats(sqlite3_column_blob(stmt, 12), sqlite3_column_bytes(stmt, 12));
        it.combinedEmbed = blobToFloats(sqlite3_column_blob(stmt, 13), sqlite3_column_bytes(stmt, 13));
        it.transcriptPreview = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 14)));
        it.posX = static_cast<float>(sqlite3_column_double(stmt, 15));
        it.posY = static_cast<float>(sqlite3_column_double(stmt, 16));
        it.posZ = static_cast<float>(sqlite3_column_double(stmt, 17));
        it.clusterId = sqlite3_column_int(stmt, 18);
        it.clusterProb = static_cast<float>(sqlite3_column_double(stmt, 19));
        if (const unsigned char *cl = sqlite3_column_text(stmt, 20))
            it.clusterLabel = QString::fromUtf8(reinterpret_cast<const char *>(cl));

        idToIndex.insert(it.id, out.size());
        out.push_back(std::move(it));
    }
    sqlite3_finalize(stmt);

    if (!out.empty()) {
        sqlite3_stmt *cstmt = nullptr;
        const char *csql = "SELECT id, media_id, start_sec, end_sec, text, embed FROM transcript_chunks ORDER BY media_id, start_sec;";
        if (sqlite3_prepare_v2(m_db, csql, -1, &cstmt, nullptr) == SQLITE_OK) {
            while (sqlite3_step(cstmt) == SQLITE_ROW) {
                int64_t mid = sqlite3_column_int64(cstmt, 1);
                auto idxIt = idToIndex.constFind(mid);
                if (idxIt == idToIndex.constEnd()) continue;
                TranscriptChunk ch;
                ch.id = sqlite3_column_int64(cstmt, 0);
                ch.mediaId = mid;
                ch.startSec = sqlite3_column_double(cstmt, 2);
                ch.endSec = sqlite3_column_double(cstmt, 3);
                ch.text = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(cstmt, 4)));
                ch.embed = blobToFloats(sqlite3_column_blob(cstmt, 5), sqlite3_column_bytes(cstmt, 5));
                out[idxIt.value()].chunks.push_back(std::move(ch));
            }
            sqlite3_finalize(cstmt);
        }

        sqlite3_stmt *sstmt = nullptr;
        const char *ssql =
            "SELECT id, media_id, section_idx, start_sec, end_sec, thumbnail_jpg, "
            "visual_embed, text_embed, combined_embed, semantic_label, label_score, snippet, "
            "pos_x, pos_y, pos_z FROM video_sections ORDER BY media_id, section_idx;";
        if (sqlite3_prepare_v2(m_db, ssql, -1, &sstmt, nullptr) == SQLITE_OK) {
            while (sqlite3_step(sstmt) == SQLITE_ROW) {
                int64_t mid = sqlite3_column_int64(sstmt, 1);
                auto idxIt = idToIndex.constFind(mid);
                if (idxIt == idToIndex.constEnd()) continue;
                VideoSection sec;
                sec.id = sqlite3_column_int64(sstmt, 0);
                sec.mediaId = mid;
                sec.sectionIndex = sqlite3_column_int(sstmt, 2);
                sec.startSec = sqlite3_column_double(sstmt, 3);
                sec.endSec = sqlite3_column_double(sstmt, 4);
                if (const void *tb = sqlite3_column_blob(sstmt, 5))
                    sec.thumbnailJpg = QByteArray(static_cast<const char *>(tb), sqlite3_column_bytes(sstmt, 5));
                sec.visualEmbed = blobToFloats(sqlite3_column_blob(sstmt, 6), sqlite3_column_bytes(sstmt, 6));
                sec.textEmbed = blobToFloats(sqlite3_column_blob(sstmt, 7), sqlite3_column_bytes(sstmt, 7));
                sec.combinedEmbed = blobToFloats(sqlite3_column_blob(sstmt, 8), sqlite3_column_bytes(sstmt, 8));
                if (const unsigned char *lbl = sqlite3_column_text(sstmt, 9))
                    sec.semanticLabel = QString::fromUtf8(reinterpret_cast<const char *>(lbl));
                sec.labelScore = static_cast<float>(sqlite3_column_double(sstmt, 10));
                if (const unsigned char *sn = sqlite3_column_text(sstmt, 11))
                    sec.snippet = QString::fromUtf8(reinterpret_cast<const char *>(sn));
                sec.posX = static_cast<float>(sqlite3_column_double(sstmt, 12));
                sec.posY = static_cast<float>(sqlite3_column_double(sstmt, 13));
                sec.posZ = static_cast<float>(sqlite3_column_double(sstmt, 14));
                out[idxIt.value()].sections.push_back(std::move(sec));
            }
            sqlite3_finalize(sstmt);
        }
    }
    return out;
}

bool MediaStore::updateLayoutAndClusters(const std::vector<int64_t> &ids,
                                         const std::vector<float> &posX,
                                         const std::vector<float> &posY,
                                         const std::vector<float> &posZ,
                                         const std::vector<int> &clusters,
                                         const std::vector<float> &clusterProbs,
                                         const std::vector<QString> &clusterLabels) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db || ids.empty())
        return true;
    QString err;
    execSql("BEGIN IMMEDIATE;", err);
    sqlite3_stmt *stmt = nullptr;
    const char *sql =
        "UPDATE media_items SET pos_x=?, pos_y=?, pos_z=?, cluster_id=?, cluster_prob=?, cluster_label=? WHERE id=?;";
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        execSql("ROLLBACK;", err);
        return false;
    }
    for (size_t i = 0; i < ids.size(); ++i) {
        sqlite3_reset(stmt);
        sqlite3_bind_double(stmt, 1, posX[i]);
        sqlite3_bind_double(stmt, 2, posY[i]);
        sqlite3_bind_double(stmt, 3, posZ[i]);
        sqlite3_bind_int(stmt, 4, i < clusters.size() ? clusters[i] : -1);
        sqlite3_bind_double(stmt, 5, i < clusterProbs.size() ? clusterProbs[i] : 1.0);
        const QByteArray lbl = (i < clusterLabels.size() ? clusterLabels[i] : QString()).toUtf8();
        sqlite3_bind_text(stmt, 6, lbl.constData(), lbl.size(), SQLITE_TRANSIENT);
        sqlite3_bind_int64(stmt, 7, ids[i]);
        sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    return execSql("COMMIT;", err);
}

bool MediaStore::updateSectionPositions(const std::vector<int64_t> &sectionIds,
                                        const std::vector<float> &posX,
                                        const std::vector<float> &posY,
                                        const std::vector<float> &posZ) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db || sectionIds.empty())
        return true;
    QString err;
    execSql("BEGIN IMMEDIATE;", err);
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "UPDATE video_sections SET pos_x=?, pos_y=?, pos_z=? WHERE id=?;", -1, &stmt, nullptr) != SQLITE_OK) {
        execSql("ROLLBACK;", err);
        return false;
    }
    for (size_t i = 0; i < sectionIds.size(); ++i) {
        sqlite3_reset(stmt);
        sqlite3_bind_double(stmt, 1, posX[i]);
        sqlite3_bind_double(stmt, 2, posY[i]);
        sqlite3_bind_double(stmt, 3, posZ[i]);
        sqlite3_bind_int64(stmt, 4, sectionIds[i]);
        sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    return execSql("COMMIT;", err);
}

bool MediaStore::updateSectionLabels(const std::vector<int64_t> &sectionIds,
                                     const std::vector<QString> &labels,
                                     const std::vector<float> &scores) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db || sectionIds.empty() || sectionIds.size() != labels.size())
        return true;
    QString err;
    execSql("BEGIN IMMEDIATE;", err);
    const bool hasScores = (scores.size() == sectionIds.size());
    const char *sql = hasScores
        ? "UPDATE video_sections SET semantic_label=?, label_score=? WHERE id=?;"
        : "UPDATE video_sections SET semantic_label=? WHERE id=?;";
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        execSql("ROLLBACK;", err);
        return false;
    }
    for (size_t i = 0; i < sectionIds.size(); ++i) {
        sqlite3_reset(stmt);
        const QByteArray lbl = labels[i].toUtf8();
        sqlite3_bind_text(stmt, 1, lbl.constData(), lbl.size(), SQLITE_TRANSIENT);
        if (hasScores) {
            sqlite3_bind_double(stmt, 2, scores[i]);
            sqlite3_bind_int64(stmt, 3, sectionIds[i]);
        } else {
            sqlite3_bind_int64(stmt, 2, sectionIds[i]);
        }
        sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    return execSql("COMMIT;", err);
}

QHash<QString, std::vector<float>> MediaStore::loadConceptEmbeddings() const {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    QHash<QString, std::vector<float>> out;
    if (!m_db)
        return out;
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "SELECT label, embed FROM concept_cache;", -1, &stmt, nullptr) != SQLITE_OK)
        return out;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        const unsigned char *lbl = sqlite3_column_text(stmt, 0);
        if (!lbl) continue;
        auto vec = blobToFloats(sqlite3_column_blob(stmt, 1), sqlite3_column_bytes(stmt, 1));
        if (!vec.empty())
            out.insert(QString::fromUtf8(reinterpret_cast<const char *>(lbl)), std::move(vec));
    }
    sqlite3_finalize(stmt);
    return out;
}

bool MediaStore::saveConceptEmbeddings(const std::vector<std::pair<QString, std::vector<float>>> &entries) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db || entries.empty())
        return true;
    QString err;
    execSql("BEGIN IMMEDIATE;", err);
    sqlite3_stmt *stmt = nullptr;
    const char *sql = "INSERT INTO concept_cache(label, embed) VALUES(?, ?) "
                      "ON CONFLICT(label) DO UPDATE SET embed=excluded.embed;";
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK) {
        execSql("ROLLBACK;", err);
        return false;
    }
    for (const auto &e : entries) {
        const QByteArray lbl = e.first.toUtf8();
        sqlite3_reset(stmt);
        sqlite3_bind_text(stmt, 1, lbl.constData(), lbl.size(), SQLITE_TRANSIENT);
        sqlite3_bind_blob(stmt, 2, e.second.data(), static_cast<int>(e.second.size() * sizeof(float)), SQLITE_TRANSIENT);
        sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    return execSql("COMMIT;", err);
}

bool MediaStore::saveClusterSummary(const QString &rootDir, double aicScore, const std::vector<ClusterInfo> &clusters) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db)
        return false;
    QString err;
    execSql("BEGIN IMMEDIATE;", err);
    const QByteArray rootUtf8 = QDir::cleanPath(rootDir).toUtf8();
    sqlite3_stmt *delStmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "DELETE FROM gmm_clusters WHERE root_dir = ?;", -1, &delStmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(delStmt, 1, rootUtf8.constData(), rootUtf8.size(), SQLITE_TRANSIENT);
        sqlite3_step(delStmt);
        sqlite3_finalize(delStmt);
    }
    sqlite3_stmt *insStmt = nullptr;
    const char *sql =
        "INSERT INTO gmm_clusters(root_dir, cluster_id, label, member_count, center_x, center_y, center_z, radius, aic_score, locked) "
        "VALUES(?,?,?,?,?,?,?,?,?,?);";
    if (sqlite3_prepare_v2(m_db, sql, -1, &insStmt, nullptr) == SQLITE_OK) {
        for (const auto &c : clusters) {
            const QByteArray lbl = c.label.toUtf8();
            sqlite3_reset(insStmt);
            sqlite3_bind_text(insStmt, 1, rootUtf8.constData(), rootUtf8.size(), SQLITE_TRANSIENT);
            sqlite3_bind_int(insStmt, 2, c.clusterId);
            sqlite3_bind_text(insStmt, 3, lbl.constData(), lbl.size(), SQLITE_TRANSIENT);
            sqlite3_bind_int(insStmt, 4, c.memberCount);
            sqlite3_bind_double(insStmt, 5, c.centerX);
            sqlite3_bind_double(insStmt, 6, c.centerY);
            sqlite3_bind_double(insStmt, 7, c.centerZ);
            sqlite3_bind_double(insStmt, 8, c.radius);
            sqlite3_bind_double(insStmt, 9, aicScore);
            sqlite3_bind_int(insStmt, 10, c.locked ? 1 : 0);
            sqlite3_step(insStmt);
        }
        sqlite3_finalize(insStmt);
    }
    return execSql("COMMIT;", err);
}

std::vector<ClusterInfo> MediaStore::loadClusterSummary(const QString &rootDir) const {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    std::vector<ClusterInfo> out;
    if (!m_db)
        return out;
    sqlite3_stmt *stmt = nullptr;
    const char *sql =
        "SELECT cluster_id, label, member_count, center_x, center_y, center_z, radius, aic_score, locked "
        "FROM gmm_clusters WHERE root_dir = ? ORDER BY cluster_id ASC;";
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return out;
    const QByteArray rootUtf8 = QDir::cleanPath(rootDir).toUtf8();
    sqlite3_bind_text(stmt, 1, rootUtf8.constData(), rootUtf8.size(), SQLITE_TRANSIENT);
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        ClusterInfo c;
        c.clusterId = sqlite3_column_int(stmt, 0);
        c.label = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 1)));
        c.memberCount = sqlite3_column_int(stmt, 2);
        c.centerX = static_cast<float>(sqlite3_column_double(stmt, 3));
        c.centerY = static_cast<float>(sqlite3_column_double(stmt, 4));
        c.centerZ = static_cast<float>(sqlite3_column_double(stmt, 5));
        c.radius = static_cast<float>(sqlite3_column_double(stmt, 6));
        c.aicScore = sqlite3_column_double(stmt, 7);
        c.locked = (sqlite3_column_int(stmt, 8) != 0);
        out.push_back(std::move(c));
    }
    sqlite3_finalize(stmt);
    return out;
}

bool MediaStore::renameCluster(const QString &rootDir, int clusterId, const QString &newLabel, bool lock) {
    std::lock_guard<std::recursive_mutex> guard(m_mu);
    if (!m_db || newLabel.trimmed().isEmpty())
        return false;
    const QString cleanRoot = QDir::cleanPath(rootDir);
    const QByteArray rootUtf8 = cleanRoot.toUtf8();
    const QByteArray lblUtf8 = newLabel.trimmed().toUtf8();

    QString err;
    execSql("BEGIN IMMEDIATE;", err);

    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "UPDATE gmm_clusters SET label=?, locked=? WHERE root_dir=? AND cluster_id=?;", -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, lblUtf8.constData(), lblUtf8.size(), SQLITE_TRANSIENT);
        sqlite3_bind_int(stmt, 2, lock ? 1 : 0);
        sqlite3_bind_text(stmt, 3, rootUtf8.constData(), rootUtf8.size(), SQLITE_TRANSIENT);
        sqlite3_bind_int(stmt, 4, clusterId);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }

    QString pref = cleanRoot;
    if (!pref.isEmpty() && !pref.endsWith('/'))
        pref += '/';
    const QByteArray likePat = (pref + "%").toUtf8();
    const char *msql = cleanRoot.isEmpty()
        ? "UPDATE media_items SET cluster_label=? WHERE cluster_id=?;"
        : "UPDATE media_items SET cluster_label=? WHERE cluster_id=? AND path LIKE ?;";
    if (sqlite3_prepare_v2(m_db, msql, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, lblUtf8.constData(), lblUtf8.size(), SQLITE_TRANSIENT);
        sqlite3_bind_int(stmt, 2, clusterId);
        if (!cleanRoot.isEmpty())
            sqlite3_bind_text(stmt, 3, likePat.constData(), likePat.size(), SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    return execSql("COMMIT;", err);
}

bool MediaStore::mergeClusters(const QString &rootDir, int srcClusterId, int dstClusterId) {
    std::lock_guard<std::recursive_mutex> guard(m_mu);
    if (!m_db || srcClusterId == dstClusterId || srcClusterId < 0 || dstClusterId < 0)
        return false;

    auto clusters = loadClusterSummary(rootDir);
    QString dstLabel = QString("Cluster %1").arg(dstClusterId + 1);
    for (const auto &c : clusters) {
        if (c.clusterId == dstClusterId && !c.label.isEmpty()) {
            dstLabel = c.label;
            break;
        }
    }

    const QString cleanRoot = QDir::cleanPath(rootDir);
    QString pref = cleanRoot;
    if (!pref.isEmpty() && !pref.endsWith('/'))
        pref += '/';
    const QByteArray likePat = (pref + "%").toUtf8();
    const QByteArray lblUtf8 = dstLabel.toUtf8();

    QString err;
    execSql("BEGIN IMMEDIATE;", err);
    sqlite3_stmt *stmt = nullptr;
    const char *msql = cleanRoot.isEmpty()
        ? "UPDATE media_items SET cluster_id=?, cluster_label=? WHERE cluster_id=?;"
        : "UPDATE media_items SET cluster_id=?, cluster_label=? WHERE cluster_id=? AND path LIKE ?;";
    if (sqlite3_prepare_v2(m_db, msql, -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_int(stmt, 1, dstClusterId);
        sqlite3_bind_text(stmt, 2, lblUtf8.constData(), lblUtf8.size(), SQLITE_TRANSIENT);
        sqlite3_bind_int(stmt, 3, srcClusterId);
        if (!cleanRoot.isEmpty())
            sqlite3_bind_text(stmt, 4, likePat.constData(), likePat.size(), SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    execSql("COMMIT;", err);

    // Recompute summary geometry cleanly for the remaining clusters
    auto items = loadAll(rootDir);
    std::vector<ClusterInfo> updated;
    double aic = clusters.empty() ? 0.0 : clusters.front().aicScore;
    for (auto c : clusters) {
        if (c.clusterId == srcClusterId)
            continue;
        c.memberCount = 0;
        c.centerX = c.centerY = c.centerZ = 0.0f;
        c.radius = 0.16f;
        for (const auto &it : items) {
            if (it.clusterId == c.clusterId) {
                c.memberCount++;
                c.centerX += it.posX;
                c.centerY += it.posY;
                c.centerZ += it.posZ;
            }
        }
        if (c.memberCount > 0) {
            c.centerX /= float(c.memberCount);
            c.centerY /= float(c.memberCount);
            c.centerZ /= float(c.memberCount);
            for (const auto &it : items) {
                if (it.clusterId == c.clusterId) {
                    float dx = it.posX - c.centerX, dy = it.posY - c.centerY, dz = it.posZ - c.centerZ;
                    c.radius = std::max(c.radius, std::sqrt(dx * dx + dy * dy + dz * dz) + 0.14f);
                }
            }
            updated.push_back(std::move(c));
        }
    }
    return saveClusterSummary(rootDir, aic, updated);
}

bool MediaStore::registerLibrary(const QString &rootDir, const QString &name) {
    std::lock_guard<std::recursive_mutex> guard(m_mu);
    if (!m_db || rootDir.trimmed().isEmpty())
        return false;
    const QString clean = QDir::cleanPath(rootDir);
    QString disp = name.trimmed();
    if (disp.isEmpty())
        disp = QFileInfo(clean).fileName();
    if (disp.isEmpty())
        disp = clean;
    const QByteArray r = clean.toUtf8();
    const QByteArray n = disp.toUtf8();
    const QByteArray ts = QDateTime::currentDateTimeUtc().toString(Qt::ISODate).toUtf8();
    sqlite3_stmt *stmt = nullptr;
    const char *sql =
        "INSERT INTO libraries(root_dir, name, last_opened) VALUES(?, ?, ?) "
        "ON CONFLICT(root_dir) DO UPDATE SET name=excluded.name, last_opened=excluded.last_opened;";
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return false;
    sqlite3_bind_text(stmt, 1, r.constData(), r.size(), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, n.constData(), n.size(), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, ts.constData(), ts.size(), SQLITE_TRANSIENT);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ok;
}

std::vector<LibraryInfo> MediaStore::listLibraries() const {
    std::lock_guard<std::recursive_mutex> guard(m_mu);
    std::vector<LibraryInfo> out;
    if (!m_db)
        return out;
    sqlite3_stmt *stmt = nullptr;
    const char *sql = "SELECT root_dir, name, last_opened FROM libraries ORDER BY last_opened DESC;";
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return out;
    while (sqlite3_step(stmt) == SQLITE_ROW) {
        LibraryInfo li;
        li.rootDir = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 0)));
        li.name = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 1)));
        li.lastOpened = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 2)));
        out.push_back(std::move(li));
    }
    sqlite3_finalize(stmt);

    // Count items inside each registered library
    sqlite3_stmt *cstmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "SELECT COUNT(*) FROM media_items WHERE path LIKE ?;", -1, &cstmt, nullptr) == SQLITE_OK) {
        for (auto &li : out) {
            QString pref = QDir::cleanPath(li.rootDir);
            if (!pref.endsWith('/'))
                pref += '/';
            const QByteArray pat = (pref + "%").toUtf8();
            sqlite3_reset(cstmt);
            sqlite3_bind_text(cstmt, 1, pat.constData(), pat.size(), SQLITE_TRANSIENT);
            if (sqlite3_step(cstmt) == SQLITE_ROW)
                li.itemCount = sqlite3_column_int(cstmt, 0);
        }
        sqlite3_finalize(cstmt);
    }
    return out;
}

bool MediaStore::removeLibrary(const QString &rootDir) {
    std::lock_guard<std::recursive_mutex> guard(m_mu);
    if (!m_db || rootDir.trimmed().isEmpty())
        return false;
    const QString clean = QDir::cleanPath(rootDir);
    QString pref = clean;
    if (!pref.endsWith('/'))
        pref += '/';
    const QByteArray rootUtf8 = clean.toUtf8();
    const QByteArray likePat = (pref + "%").toUtf8();

    QString err;
    execSql("BEGIN IMMEDIATE;", err);
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "DELETE FROM media_items WHERE path LIKE ?;", -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, likePat.constData(), likePat.size(), SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    if (sqlite3_prepare_v2(m_db, "DELETE FROM gmm_clusters WHERE root_dir = ?;", -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, rootUtf8.constData(), rootUtf8.size(), SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    if (sqlite3_prepare_v2(m_db, "DELETE FROM libraries WHERE root_dir = ?;", -1, &stmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_text(stmt, 1, rootUtf8.constData(), rootUtf8.size(), SQLITE_TRANSIENT);
        sqlite3_step(stmt);
        sqlite3_finalize(stmt);
    }
    return execSql("COMMIT;", err);
}

bool MediaStore::updateItemPath(int64_t mediaId, const QString &newPath) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db)
        return false;
    QFileInfo fi(newPath);
    const QByteArray p = fi.absoluteFilePath().toUtf8();
    const QByteArray fn = fi.fileName().toUtf8();
    const QByteArray fl = fi.absolutePath().toUtf8();
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "UPDATE media_items SET path=?, filename=?, folder=? WHERE id=?;", -1, &stmt, nullptr) != SQLITE_OK)
        return false;
    sqlite3_bind_text(stmt, 1, p.constData(), p.size(), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, fn.constData(), fn.size(), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 3, fl.constData(), fl.size(), SQLITE_TRANSIENT);
    sqlite3_bind_int64(stmt, 4, mediaId);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ok;
}

int64_t MediaStore::recordMoveBatch(const QString &description, const std::vector<MoveEntry> &entries) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db || entries.empty())
        return -1;
    QString err;
    execSql("BEGIN IMMEDIATE;", err);
    execSql("DELETE FROM move_batches WHERE undone = 1;", err);

    int64_t batchId = -1;
    sqlite3_stmt *bstmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "INSERT INTO move_batches(created_at, description, undone) VALUES(?,?,0) RETURNING id;", -1, &bstmt, nullptr) == SQLITE_OK) {
        const QByteArray ts = QDateTime::currentDateTimeUtc().toString(Qt::ISODate).toUtf8();
        const QByteArray desc = description.toUtf8();
        sqlite3_bind_text(bstmt, 1, ts.constData(), ts.size(), SQLITE_TRANSIENT);
        sqlite3_bind_text(bstmt, 2, desc.constData(), desc.size(), SQLITE_TRANSIENT);
        if (sqlite3_step(bstmt) == SQLITE_ROW)
            batchId = sqlite3_column_int64(bstmt, 0);
        sqlite3_finalize(bstmt);
    }

    if (batchId > 0) {
        sqlite3_stmt *estmt = nullptr;
        if (sqlite3_prepare_v2(m_db, "INSERT INTO move_entries(batch_id, media_id, src_path, dst_path) VALUES(?,?,?,?);", -1, &estmt, nullptr) == SQLITE_OK) {
            for (const auto &e : entries) {
                const QByteArray s = e.srcPath.toUtf8();
                const QByteArray d = e.dstPath.toUtf8();
                sqlite3_reset(estmt);
                sqlite3_bind_int64(estmt, 1, batchId);
                sqlite3_bind_int64(estmt, 2, e.mediaId);
                sqlite3_bind_text(estmt, 3, s.constData(), s.size(), SQLITE_TRANSIENT);
                sqlite3_bind_text(estmt, 4, d.constData(), d.size(), SQLITE_TRANSIENT);
                sqlite3_step(estmt);
            }
            sqlite3_finalize(estmt);
        }
    }
    execSql("COMMIT;", err);
    return batchId;
}

static bool loadBatchByQuery(sqlite3 *db, const char *sql, MoveBatch &out) {
    out = {};
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return false;
    bool found = false;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        out.batchId = sqlite3_column_int64(stmt, 0);
        out.createdAt = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 1)));
        out.description = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(stmt, 2)));
        out.undone = sqlite3_column_int(stmt, 3) != 0;
        found = true;
    }
    sqlite3_finalize(stmt);
    if (!found)
        return false;

    sqlite3_stmt *estmt = nullptr;
    if (sqlite3_prepare_v2(db, "SELECT media_id, src_path, dst_path FROM move_entries WHERE batch_id = ? ORDER BY id ASC;", -1, &estmt, nullptr) == SQLITE_OK) {
        sqlite3_bind_int64(estmt, 1, out.batchId);
        while (sqlite3_step(estmt) == SQLITE_ROW) {
            MoveEntry e;
            e.mediaId = sqlite3_column_int64(estmt, 0);
            e.srcPath = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(estmt, 1)));
            e.dstPath = QString::fromUtf8(reinterpret_cast<const char *>(sqlite3_column_text(estmt, 2)));
            out.entries.push_back(std::move(e));
        }
        sqlite3_finalize(estmt);
    }
    return true;
}

bool MediaStore::latestUndoableBatch(MoveBatch &out) const {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db) return false;
    return loadBatchByQuery(m_db, "SELECT id, created_at, description, undone FROM move_batches WHERE undone = 0 ORDER BY id DESC LIMIT 1;", out);
}

bool MediaStore::latestRedoableBatch(MoveBatch &out) const {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db) return false;
    return loadBatchByQuery(m_db, "SELECT id, created_at, description, undone FROM move_batches WHERE undone = 1 ORDER BY id ASC LIMIT 1;", out);
}

bool MediaStore::markBatchUndone(int64_t batchId, bool undone) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db) return false;
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, "UPDATE move_batches SET undone = ? WHERE id = ?;", -1, &stmt, nullptr) != SQLITE_OK)
        return false;
    sqlite3_bind_int(stmt, 1, undone ? 1 : 0);
    sqlite3_bind_int64(stmt, 2, batchId);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ok;
}

int MediaStore::undoableBatchCount() const {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db) return 0;
    sqlite3_stmt *stmt = nullptr;
    int cnt = 0;
    if (sqlite3_prepare_v2(m_db, "SELECT COUNT(*) FROM move_batches WHERE undone = 0;", -1, &stmt, nullptr) == SQLITE_OK) {
        if (sqlite3_step(stmt) == SQLITE_ROW)
            cnt = sqlite3_column_int(stmt, 0);
        sqlite3_finalize(stmt);
    }
    return cnt;
}

int MediaStore::redoableBatchCount() const {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db) return 0;
    sqlite3_stmt *stmt = nullptr;
    int cnt = 0;
    if (sqlite3_prepare_v2(m_db, "SELECT COUNT(*) FROM move_batches WHERE undone = 1;", -1, &stmt, nullptr) == SQLITE_OK) {
        if (sqlite3_step(stmt) == SQLITE_ROW)
            cnt = sqlite3_column_int(stmt, 0);
        sqlite3_finalize(stmt);
    }
    return cnt;
}

int MediaStore::pruneMissingFiles(const QString &rootDirPrefix) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    auto items = loadAll(rootDirPrefix);
    int removed = 0;
    for (const auto &it : items) {
        if (!QFileInfo::exists(it.path)) {
            sqlite3_stmt *stmt = nullptr;
            if (sqlite3_prepare_v2(m_db, "DELETE FROM media_items WHERE id = ?;", -1, &stmt, nullptr) == SQLITE_OK) {
                sqlite3_bind_int64(stmt, 1, it.id);
                if (sqlite3_step(stmt) == SQLITE_DONE)
                    ++removed;
                sqlite3_finalize(stmt);
            }
        }
    }
    return removed;
}

bool MediaStore::clearAll() {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db)
        return false;
    QString err;
    const char *sql = R"SQL(
        BEGIN IMMEDIATE;
        DELETE FROM transcript_chunks;
        DELETE FROM video_sections;
        DELETE FROM media_items;
        DELETE FROM gmm_clusters;
        DELETE FROM libraries;
        DELETE FROM move_entries;
        DELETE FROM move_batches;
        DELETE FROM app_settings WHERE key = 'last_root_dir';
        COMMIT;
    )SQL";
    if (!execSql(sql, err)) {
        execSql("ROLLBACK;", err);
        return false;
    }
    execSql("VACUUM;", err);
    return true;
}

QString MediaStore::getSetting(const QString &key, const QString &defaultValue) const {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db)
        return defaultValue;
    sqlite3_stmt *stmt = nullptr;
    QString val = defaultValue;
    if (sqlite3_prepare_v2(m_db, "SELECT value FROM app_settings WHERE key = ?;", -1, &stmt, nullptr) == SQLITE_OK) {
        const QByteArray k = key.toUtf8();
        sqlite3_bind_text(stmt, 1, k.constData(), k.size(), SQLITE_TRANSIENT);
        if (sqlite3_step(stmt) == SQLITE_ROW) {
            if (const unsigned char *txt = sqlite3_column_text(stmt, 0))
                val = QString::fromUtf8(reinterpret_cast<const char *>(txt));
        }
        sqlite3_finalize(stmt);
    }
    return val;
}

bool MediaStore::setSetting(const QString &key, const QString &value) {
    std::lock_guard<std::recursive_mutex> lock(m_mu);
    if (!m_db)
        return false;
    sqlite3_stmt *stmt = nullptr;
    const char *sql = "INSERT INTO app_settings(key, value) VALUES(?, ?) "
                      "ON CONFLICT(key) DO UPDATE SET value=excluded.value;";
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return false;
    const QByteArray k = key.toUtf8();
    const QByteArray v = value.toUtf8();
    sqlite3_bind_text(stmt, 1, k.constData(), k.size(), SQLITE_TRANSIENT);
    sqlite3_bind_text(stmt, 2, v.constData(), v.size(), SQLITE_TRANSIENT);
    bool ok = (sqlite3_step(stmt) == SQLITE_DONE);
    sqlite3_finalize(stmt);
    return ok;
}

} // namespace nebula
