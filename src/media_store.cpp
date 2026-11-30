#include "media_store.h"

#include <QDateTime>
#include <QDir>
#include <QFileInfo>
#include <sqlite3.h>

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

bool MediaStore::open(const QString &dbPath, QString &errorOut) {
    close();
    QDir().mkpath(QFileInfo(dbPath).absolutePath());
    int rc = sqlite3_open(dbPath.toUtf8().constData(), &m_db);
    if (rc != SQLITE_OK) {
        errorOut = m_db ? QString::fromUtf8(sqlite3_errmsg(m_db)) : QString("Failed to open SQLite DB");
        close();
        return false;
    }

    const char *schema = R"SQL(
        PRAGMA journal_mode=WAL;
        PRAGMA foreign_keys=ON;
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
            cluster_id INTEGER NOT NULL DEFAULT -1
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
    return true;
}

void MediaStore::close() {
    if (m_db) {
        sqlite3_close(m_db);
        m_db = nullptr;
    }
}

bool MediaStore::isUpToDate(const QString &path, int64_t mtime, int64_t sizeBytes, bool requireTranscript) const {
    if (!m_db)
        return false;
    const char *sql = "SELECT id, mtime, size_bytes, transcript_preview FROM media_items WHERE path = ?;";
    sqlite3_stmt *stmt = nullptr;
    if (sqlite3_prepare_v2(m_db, sql, -1, &stmt, nullptr) != SQLITE_OK)
        return false;
    const QByteArray pathUtf8 = path.toUtf8();
    sqlite3_bind_text(stmt, 1, pathUtf8.constData(), pathUtf8.size(), SQLITE_TRANSIENT);
    bool match = false;
    if (sqlite3_step(stmt) == SQLITE_ROW) {
        int64_t dbMtime = sqlite3_column_int64(stmt, 1);
        int64_t dbSize = sqlite3_column_int64(stmt, 2);
        const unsigned char *tp = sqlite3_column_text(stmt, 3);
        bool hasTrans = tp && tp[0] != '\0';
        match = (dbMtime == mtime && dbSize == sizeBytes) && (!requireTranscript || hasTrans);
    }
    sqlite3_finalize(stmt);
    return match;
}

int64_t MediaStore::upsertItem(const MediaItem &item) {
    if (!m_db)
        return -1;

    QString err;
    execSql("BEGIN IMMEDIATE;", err);

    const char *sql = R"SQL(
        INSERT INTO media_items(
            path, filename, folder, mtime, size_bytes, duration_sec, width, height,
            media_type, thumbnail_jpg, visual_embed, text_embed, combined_embed,
            transcript_preview, pos_x, pos_y, pos_z, cluster_id
        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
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
    }

    execSql("COMMIT;", err);
    return id;
}

std::vector<MediaItem> MediaStore::loadAll(const QString &rootDirPrefix) const {
    std::vector<MediaItem> out;
    if (!m_db)
        return out;

    QString sqlStr =
        "SELECT id, path, filename, folder, mtime, size_bytes, duration_sec, width, height, "
        "media_type, thumbnail_jpg, visual_embed, text_embed, combined_embed, "
        "transcript_preview, pos_x, pos_y, pos_z, cluster_id FROM media_items ";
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

        idToIndex.insert(it.id, out.size());
        out.push_back(std::move(it));
    }
    sqlite3_finalize(stmt);

    // Load transcript chunks for returned items
    if (!out.empty()) {
        sqlite3_stmt *cstmt = nullptr;
        const char *csql = "SELECT id, media_id, start_sec, end_sec, text, embed FROM transcript_chunks ORDER BY media_id, start_sec;";
        if (sqlite3_prepare_v2(m_db, csql, -1, &cstmt, nullptr) == SQLITE_OK) {
            while (sqlite3_step(cstmt) == SQLITE_ROW) {
                int64_t mid = sqlite3_column_int64(cstmt, 1);
                auto idxIt = idToIndex.constFind(mid);
                if (idxIt == idToIndex.constEnd())
                    continue;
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
    }
    return out;
}

bool MediaStore::updateLayoutAndClusters(const std::vector<int64_t> &ids,
                                         const std::vector<float> &posX,
                                         const std::vector<float> &posY,
                                         const std::vector<float> &posZ,
                                         const std::vector<int> &clusters) {
    if (!m_db || ids.empty())
        return true;
    QString err;
    execSql("BEGIN IMMEDIATE;", err);
    sqlite3_stmt *stmt = nullptr;
    const char *sql = "UPDATE media_items SET pos_x=?, pos_y=?, pos_z=?, cluster_id=? WHERE id=?;";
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
        sqlite3_bind_int64(stmt, 5, ids[i]);
        sqlite3_step(stmt);
    }
    sqlite3_finalize(stmt);
    return execSql("COMMIT;", err);
}

bool MediaStore::updateItemPath(int64_t mediaId, const QString &newPath) {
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
    if (!m_db || entries.empty())
        return -1;
    QString err;
    execSql("BEGIN IMMEDIATE;", err);

    // Clear redo branch on new action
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
    if (!m_db) return false;
    return loadBatchByQuery(m_db, "SELECT id, created_at, description, undone FROM move_batches WHERE undone = 0 ORDER BY id DESC LIMIT 1;", out);
}

bool MediaStore::latestRedoableBatch(MoveBatch &out) const {
    if (!m_db) return false;
    return loadBatchByQuery(m_db, "SELECT id, created_at, description, undone FROM move_batches WHERE undone = 1 ORDER BY id ASC LIMIT 1;", out);
}

bool MediaStore::markBatchUndone(int64_t batchId, bool undone) {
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

} // namespace nebula
