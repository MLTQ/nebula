#include "indexer.h"
#include "umap_cuda.h"

#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QRegularExpression>
#include <QStandardPaths>
#include <QTemporaryDir>

#include <algorithm>
#include <cmath>

namespace nebula {

namespace {

std::vector<float> normalizeVec(const std::vector<float> &v) {
    if (v.empty())
        return {};
    double normSq = 0.0;
    for (float x : v)
        normSq += double(x) * double(x);
    double inv = 1.0 / std::sqrt(std::max(normSq, 1e-12));
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        out[i] = static_cast<float>(v[i] * inv);
    return out;
}

std::vector<float> blendNormalized(const std::vector<float> &a, float wa,
                                   const std::vector<float> &b, float wb) {
    if (a.empty()) return normalizeVec(b);
    if (b.empty()) return normalizeVec(a);
    size_t n = std::min(a.size(), b.size());
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i)
        out[i] = a[i] * wa + b[i] * wb;
    return normalizeVec(out);
}

QString cleanTitleFromPath(const QString &path) {
    QFileInfo fi(path);
    QString base = fi.completeBaseName();
    base.replace('_', ' ');
    base.replace('-', ' ');
    base.replace('.', ' ');
    static const QRegularExpression multiSpace(R"(\s+)");
    base.replace(multiSpace, " ");
    return base.trimmed();
}

double parseTimestampSec(const QString &ts) {
    // Supports HH:MM:SS,mmm or HH:MM:SS.mmm or MM:SS.mmm
    QString s = ts.trimmed();
    s.replace(',', '.');
    const QStringList parts = s.split(':');
    if (parts.size() == 3)
        return parts[0].toDouble() * 3600.0 + parts[1].toDouble() * 60.0 + parts[2].toDouble();
    if (parts.size() == 2)
        return parts[0].toDouble() * 60.0 + parts[1].toDouble();
    return s.toDouble();
}

QString stripHtmlTags(QString s) {
    static const QRegularExpression tags(R"(<[^>]*>)");
    s.remove(tags);
    static const QRegularExpression ws(R"(\s+)");
    s.replace(ws, " ");
    return s.trimmed();
}

QString findTool(const QString &name) {
    QString p = QStandardPaths::findExecutable(name);
    if (!p.isEmpty())
        return p;
    const QString local = QDir::homePath() + "/.local/bin/" + name;
    if (QFileInfo::exists(local))
        return local;
    return {};
}

} // namespace

MediaIndexer::MediaIndexer(ClipstralEngine &engine, BpeTokenizer &tokenizer, MediaStore &store)
    : m_engine(engine), m_tokenizer(tokenizer), m_store(store) {}

bool MediaIndexer::isVideoFile(const QString &path) {
    static const QStringList exts = {"mp4", "mkv", "mov", "webm", "avi", "m4v", "ts", "flv", "wmv", "mpg", "mpeg"};
    return exts.contains(QFileInfo(path).suffix().toLower());
}

bool MediaIndexer::isImageFile(const QString &path) {
    static const QStringList exts = {"jpg", "jpeg", "png", "webp", "bmp"};
    return exts.contains(QFileInfo(path).suffix().toLower());
}

QString MediaIndexer::findWhisperExecutable() {
    for (const QString &cand : {QString("whisper-cli"), QString("whisper-cpp"), QString("whisper")}) {
        QString p = findTool(cand);
        if (!p.isEmpty())
            return p;
    }
    return {};
}

std::vector<ParsedCue> MediaIndexer::parseSubtitlesToChunks(const QString &rawText,
                                                            double targetChunkSec,
                                                            int maxChunkChars) {
    std::vector<ParsedCue> atomicCues;
    if (rawText.trimmed().isEmpty())
        return atomicCues;

    static const QRegularExpression timeLine(
        R"((\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3})\s*-->\s*(\d{1,2}:\d{2}(?::\d{2})?[.,]\d{1,3}))");

    const QStringList lines = rawText.split('\n');
    bool hasTimedCues = false;
    int i = 0;
    while (i < lines.size()) {
        const auto m = timeLine.match(lines[i]);
        if (m.hasMatch()) {
            hasTimedCues = true;
            double start = parseTimestampSec(m.captured(1));
            double end = parseTimestampSec(m.captured(2));
            QStringList textLines;
            ++i;
            while (i < lines.size() && !lines[i].trimmed().isEmpty()) {
                QString cleaned = stripHtmlTags(lines[i]);
                if (!cleaned.isEmpty())
                    textLines.append(cleaned);
                ++i;
            }
            QString cueText = textLines.join(' ').trimmed();
            if (!cueText.isEmpty()) {
                // Skip exact consecutive duplicates (common in rolling YouTube VTT captions)
                if (atomicCues.empty() || atomicCues.back().text != cueText)
                    atomicCues.push_back({start, end, cueText});
            }
        } else {
            ++i;
        }
    }

    // Plain-text fallback (.txt transcript without timestamps)
    if (!hasTimedCues) {
        QString cleaned = stripHtmlTags(rawText);
        if (cleaned.isEmpty())
            return {};
        int pos = 0;
        int chunkIdx = 0;
        while (pos < cleaned.size()) {
            int len = std::min(maxChunkChars, static_cast<int>(cleaned.size()) - pos);
            if (pos + len < cleaned.size()) {
                int sp = cleaned.lastIndexOf(' ', pos + len);
                if (sp > pos + maxChunkChars / 2)
                    len = sp - pos;
            }
            QString part = cleaned.mid(pos, len).trimmed();
            if (!part.isEmpty()) {
                atomicCues.push_back({chunkIdx * targetChunkSec, (chunkIdx + 1) * targetChunkSec, part});
                ++chunkIdx;
            }
            pos += std::max(len, 1);
        }
        return atomicCues;
    }

    // Merge short cues into semantic ~45s / ~480-char chunks
    std::vector<ParsedCue> merged;
    ParsedCue cur;
    bool active = false;
    for (const auto &c : atomicCues) {
        if (!active) {
            cur = c;
            active = true;
            continue;
        }
        bool overTime = (c.endSec - cur.startSec) > targetChunkSec;
        bool overChars = (cur.text.size() + 1 + c.text.size()) > maxChunkChars;
        if (overTime || overChars) {
            merged.push_back(cur);
            cur = c;
        } else {
            cur.endSec = std::max(cur.endSec, c.endSec);
            cur.text += ' ' + c.text;
        }
    }
    if (active)
        merged.push_back(cur);
    return merged;
}

bool MediaIndexer::probeMedia(const QString &path, double &durationSec, int &width, int &height, bool &hasSubtitles) {
    durationSec = 0.0;
    width = 0;
    height = 0;
    hasSubtitles = false;

    const QString ffprobe = findTool("ffprobe");
    if (ffprobe.isEmpty())
        return false;

    QProcess proc;
    proc.start(ffprobe, {
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        path
    });
    if (!proc.waitForFinished(15000) || proc.exitCode() != 0)
        return false;

    const QJsonObject root = QJsonDocument::fromJson(proc.readAllStandardOutput()).object();
    const QJsonObject fmt = root.value("format").toObject();
    durationSec = fmt.value("duration").toString().toDouble();

    const QJsonArray streams = root.value("streams").toArray();
    for (const auto &sv : streams) {
        const QJsonObject s = sv.toObject();
        const QString type = s.value("codec_type").toString();
        if (type == "video" && width == 0) {
            width = s.value("width").toInt();
            height = s.value("height").toInt();
            if (durationSec <= 0.0)
                durationSec = s.value("duration").toString().toDouble();
        } else if (type == "subtitle") {
            hasSubtitles = true;
        }
    }
    return width > 0 && height > 0;
}

QByteArray MediaIndexer::extractThumbnail(const QString &path, double seekSec, bool isImage) {
    const QString ffmpeg = findTool("ffmpeg");
    if (ffmpeg.isEmpty())
        return {};

    QStringList args = {"-v", "error", "-nostdin"};
    if (!isImage && seekSec > 0.5)
        args << "-ss" << QString::number(seekSec, 'f', 2);
    args << "-i" << path
         << "-frames:v" << "1"
         << "-vf" << "scale=360:-2:flags=area"
         << "-q:v" << "4"
         << "-f" << "image2pipe"
         << "-vcodec" << "mjpeg"
         << "pipe:1";

    QProcess proc;
    proc.start(ffmpeg, args);
    if (!proc.waitForFinished(15000)) {
        proc.kill();
        return {};
    }
    QByteArray out = proc.readAllStandardOutput();
    if (out.isEmpty() && !isImage && seekSec > 0.5) {
        // Fallback: seek to 0 for very short clips
        return extractThumbnail(path, 0.0, true);
    }
    return out;
}

bool MediaIndexer::extractImageRgb(const QString &path, int targetW, int targetH, std::vector<uint8_t> &outRgb) {
    const QString ffmpeg = findTool("ffmpeg");
    if (ffmpeg.isEmpty())
        return false;

    QProcess proc;
    proc.start(ffmpeg, {
        "-v", "error", "-nostdin",
        "-i", path,
        "-frames:v", "1",
        "-vf", QString("scale=%1:%2:flags=area").arg(targetW).arg(targetH),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"
    });
    if (!proc.waitForFinished(15000) || proc.exitCode() != 0)
        return false;

    QByteArray raw = proc.readAllStandardOutput();
    size_t expected = static_cast<size_t>(targetW) * targetH * 3;
    if (static_cast<size_t>(raw.size()) < expected)
        return false;
    outRgb.assign(reinterpret_cast<const uint8_t *>(raw.constData()),
                  reinterpret_cast<const uint8_t *>(raw.constData()) + expected);
    return true;
}

bool MediaIndexer::extractVideoFramesRgb(const QString &path, double durationSec, int numFrames,
                                         int targetW, int targetH, std::vector<uint8_t> &outRgb, int &actualFrames) {
    actualFrames = 0;
    const QString ffmpeg = findTool("ffmpeg");
    if (ffmpeg.isEmpty())
        return false;

    const size_t frameBytes = static_cast<size_t>(targetW) * targetH * 3;
    outRgb.clear();

    // Fast seek-based uniform sampling for long videos (> 45s) avoids decoding the entire file!
    if (durationSec > 45.0) {
        outRgb.reserve(frameBytes * static_cast<size_t>(numFrames));
        for (int i = 0; i < numFrames; ++i) {
            double t = durationSec * (double(i) + 0.5) / double(numFrames);
            QProcess proc;
            proc.start(ffmpeg, {
                "-v", "error", "-nostdin",
                "-ss", QString::number(t, 'f', 3),
                "-i", path,
                "-frames:v", "1",
                "-vf", QString("scale=%1:%2:flags=area").arg(targetW).arg(targetH),
                "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"
            });
            if (proc.waitForFinished(10000) && proc.exitCode() == 0) {
                QByteArray raw = proc.readAllStandardOutput();
                if (static_cast<size_t>(raw.size()) >= frameBytes) {
                    const uint8_t *p = reinterpret_cast<const uint8_t *>(raw.constData());
                    outRgb.insert(outRgb.end(), p, p + frameBytes);
                    ++actualFrames;
                }
            }
        }
        return actualFrames > 0;
    }

    // Single-pass fps filter for short/medium clips
    QString vf;
    if (durationSec > 0.25) {
        double fps = double(numFrames) / durationSec;
        vf = QString("fps=%1,scale=%2:%3:flags=area").arg(fps, 0, 'f', 4).arg(targetW).arg(targetH);
    } else {
        vf = QString("scale=%1:%2:flags=area").arg(targetW).arg(targetH);
    }

    QProcess proc;
    proc.start(ffmpeg, {
        "-v", "error", "-nostdin",
        "-i", path,
        "-vf", vf,
        "-frames:v", QString::number(numFrames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"
    });
    if (!proc.waitForFinished(30000) || proc.exitCode() != 0)
        return false;

    QByteArray raw = proc.readAllStandardOutput();
    actualFrames = static_cast<int>(static_cast<size_t>(raw.size()) / frameBytes);
    if (actualFrames <= 0)
        return false;
    actualFrames = std::min(actualFrames, numFrames);
    size_t copyBytes = static_cast<size_t>(actualFrames) * frameBytes;
    const uint8_t *p = reinterpret_cast<const uint8_t *>(raw.constData());
    outRgb.assign(p, p + copyBytes);
    return true;
}

QString MediaIndexer::extractSubtitlesOrTranscript(const QString &path, bool hasEmbeddedSubs,
                                                   const IndexOptions &options) {
    QFileInfo fi(path);
    const QString stem = fi.absolutePath() + "/" + fi.completeBaseName();

    // 1. Check sidecar subtitle / transcript files (instant, zero cost)
    const QStringList sidecars = {
        stem + ".srt", stem + ".en.srt", stem + ".vtt", stem + ".en.vtt", stem + ".txt"
    };
    for (const QString &sc : sidecars) {
        QFile f(sc);
        if (f.exists() && f.open(QIODevice::ReadOnly)) {
            QString text = QString::fromUtf8(f.readAll());
            if (!text.trimmed().isEmpty())
                return text;
        }
    }

    // 2. Check embedded subtitle stream in container (.mkv / .mp4)
    if (hasEmbeddedSubs) {
        const QString ffmpeg = findTool("ffmpeg");
        if (!ffmpeg.isEmpty()) {
            QProcess proc;
            proc.start(ffmpeg, {"-v", "error", "-nostdin", "-i", path, "-map", "0:s:0", "-f", "srt", "pipe:1"});
            if (proc.waitForFinished(15000) && proc.exitCode() == 0) {
                QString srt = QString::fromUtf8(proc.readAllStandardOutput());
                if (!srt.trimmed().isEmpty())
                    return srt;
            }
        }
    }

    // 3. Optional local CUDA speech transcription (whisper-cli / whisper)
    if (!options.transcribeSpeech)
        return {};

    const QString whisperExe = findWhisperExecutable();
    const QString ffmpeg = findTool("ffmpeg");
    if (whisperExe.isEmpty() || ffmpeg.isEmpty())
        return {};

    QTemporaryDir tmpDir;
    if (!tmpDir.isValid())
        return {};

    const QString wavPath = tmpDir.filePath("audio.wav");
    QProcess wavProc;
    wavProc.start(ffmpeg, {
        "-v", "error", "-nostdin",
        "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wavPath
    });
    if (!wavProc.waitForFinished(120000) || wavProc.exitCode() != 0 || !QFileInfo::exists(wavPath))
        return {};

    QProcess wProc;
    const QString exeName = QFileInfo(whisperExe).fileName();
    if (exeName.contains("whisper-cli") || exeName.contains("whisper-cpp")) {
        // whisper.cpp CLI
        const QString outPrefix = tmpDir.filePath("transcript");
        wProc.start(whisperExe, {"-f", wavPath, "-osrt", "-of", outPrefix});
        if (wProc.waitForFinished(600000) && wProc.exitCode() == 0) {
            QFile sf(outPrefix + ".srt");
            if (sf.open(QIODevice::ReadOnly))
                return QString::fromUtf8(sf.readAll());
        }
    } else {
        // OpenAI whisper CLI on CUDA
        wProc.start(whisperExe, {
            wavPath,
            "--model", options.whisperModel,
            "--device", "cuda",
            "--output_format", "srt",
            "--output_dir", tmpDir.path()
        });
        if (wProc.waitForFinished(600000) && wProc.exitCode() == 0) {
            QFile sf(tmpDir.filePath("audio.srt"));
            if (sf.open(QIODevice::ReadOnly))
                return QString::fromUtf8(sf.readAll());
        }
    }
    return {};
}

bool MediaIndexer::indexDirectory(const QString &rootDir,
                                  const IndexOptions &options,
                                  std::atomic<bool> &cancelFlag,
                                  const std::function<void(const IndexProgress &)> &onProgress,
                                  QString &errorOut) {
    if (!m_engine.isLoaded() || !m_tokenizer.isLoaded()) {
        errorOut = "Clipstral engine or tokenizer not loaded";
        return false;
    }
    if (!m_store.isOpen()) {
        errorOut = "MediaStore is not open";
        return false;
    }

    QDir root(rootDir);
    if (!root.exists()) {
        errorOut = QString("Directory does not exist: %1").arg(rootDir);
        return false;
    }

    QStringList files;
    QDirIterator it(root.absolutePath(), QDir::Files | QDir::NoDotAndDotDot, QDirIterator::Subdirectories);
    while (it.hasNext()) {
        QString p = it.next();
        if (isVideoFile(p) || (options.includeImages && isImageFile(p)))
            files.append(p);
    }
    files.sort();

    IndexProgress prog;
    prog.total = files.size();
    prog.stage = "Scanning";
    if (onProgress)
        onProgress(prog);

    for (int idx = 0; idx < files.size(); ++idx) {
        if (cancelFlag.load()) {
            errorOut = "Cancelled";
            return false;
        }
        const QString &path = files[idx];
        QFileInfo fi(path);
        prog.current = idx + 1;
        prog.currentFile = fi.fileName();

        const int64_t mtime = fi.lastModified().toSecsSinceEpoch();
        const int64_t sizeBytes = fi.size();
        const bool isImg = isImageFile(path);

        if (!options.forceReindex && m_store.isUpToDate(fi.absoluteFilePath(), mtime, sizeBytes, false)) {
            prog.skipped++;
            prog.stage = "Cached";
            if (onProgress)
                onProgress(prog);
            continue;
        }

        prog.stage = isImg ? "Embedding image" : "Extracting & embedding video";
        if (onProgress)
            onProgress(prog);

        double durationSec = 0.0;
        int srcW = 0, srcH = 0;
        bool hasSubs = false;
        if (!probeMedia(path, durationSec, srcW, srcH, hasSubs)) {
            prog.failed++;
            continue;
        }

        int targetH = 0, targetW = 0;
        ClipstralEngine::computeKeepRatioSize(srcH, srcW, options.maxImageSide, targetH, targetW);

        MediaItem item;
        item.path = fi.absoluteFilePath();
        item.filename = fi.fileName();
        item.folder = fi.absolutePath();
        item.mtime = mtime;
        item.sizeBytes = sizeBytes;
        item.durationSec = durationSec;
        item.width = srcW;
        item.height = srcH;
        item.mediaType = isImg ? "image" : "video";
        item.thumbnailJpg = extractThumbnail(path, durationSec * 0.25, isImg);

        std::vector<uint8_t> rgb;
        if (isImg) {
            if (!extractImageRgb(path, targetW, targetH, rgb)) {
                prog.failed++;
                continue;
            }
            item.visualEmbed = m_engine.encodeImageRgb(rgb.data(), targetH, targetW);
        } else {
            int actualFrames = 0;
            if (!extractVideoFramesRgb(path, durationSec, options.videoFrames, targetW, targetH, rgb, actualFrames)) {
                prog.failed++;
                continue;
            }
            if (actualFrames == 1)
                item.visualEmbed = m_engine.encodeImageRgb(rgb.data(), targetH, targetW);
            else
                item.visualEmbed = m_engine.encodeVideoRgb(rgb.data(), actualFrames, targetH, targetW);
        }

        if (item.visualEmbed.size() != ClipstralEngine::kEmbedDim) {
            prog.failed++;
            continue;
        }

        // Embed filename/title + subtitles/transcripts into the same 1024-dim Clipstral space
        const QString titleText = cleanTitleFromPath(path);
        std::vector<float> titleEmbed;
        if (!titleText.isEmpty())
            titleEmbed = m_engine.encodeText(m_tokenizer.encode(titleText));

        QString rawSubs;
        if (!isImg) {
            rawSubs = extractSubtitlesOrTranscript(path, hasSubs, options);
        }

        if (!rawSubs.isEmpty()) {
            prog.stage = "Embedding transcript";
            if (onProgress)
                onProgress(prog);

            auto cues = parseSubtitlesToChunks(rawSubs);
            std::vector<float> meanChunk(ClipstralEngine::kEmbedDim, 0.0f);
            int validChunks = 0;
            QStringList previewParts;

            for (const auto &cue : cues) {
                auto emb = m_engine.encodeText(m_tokenizer.encode(cue.text, 512));
                if (emb.size() == ClipstralEngine::kEmbedDim) {
                    for (int d = 0; d < ClipstralEngine::kEmbedDim; ++d)
                        meanChunk[d] += emb[d];
                    ++validChunks;

                    TranscriptChunk tc;
                    tc.startSec = cue.startSec;
                    tc.endSec = cue.endSec;
                    tc.text = cue.text;
                    tc.embed = std::move(emb);
                    item.chunks.push_back(std::move(tc));
                    if (previewParts.size() < 2)
                        previewParts.append(cue.text);
                }
            }
            item.transcriptPreview = previewParts.join(" ").left(240);
            if (validChunks > 0) {
                auto normMean = normalizeVec(meanChunk);
                item.textEmbed = titleEmbed.empty() ? normMean : blendNormalized(normMean, 0.85f, titleEmbed, 0.15f);
                item.combinedEmbed = blendNormalized(item.visualEmbed, 0.55f, item.textEmbed, 0.45f);
            }
        }

        if (item.textEmbed.empty())
            item.textEmbed = titleEmbed;
        if (item.combinedEmbed.empty()) {
            item.combinedEmbed = titleEmbed.empty()
                ? item.visualEmbed
                : blendNormalized(item.visualEmbed, 0.85f, titleEmbed, 0.15f);
        }

        m_store.upsertItem(item);
        prog.indexed++;
    }

    m_store.pruneMissingFiles(root.absolutePath());

    prog.stage = "Computing 3D UMAP layout";
    if (onProgress)
        onProgress(prog);

    return recomputeLayout(root.absolutePath(), "combined", errorOut);
}

bool MediaIndexer::recomputeLayout(const QString &rootDir, const QString &embeddingMode, QString &errorOut) {
    auto items = m_store.loadAll(rootDir);
    if (items.empty())
        return true;

    constexpr int D = ClipstralEngine::kEmbedDim;
    const int n = static_cast<int>(items.size());
    std::vector<float> flat(static_cast<size_t>(n) * D, 0.0f);
    std::vector<int64_t> ids(n);

    for (int i = 0; i < n; ++i) {
        ids[i] = items[i].id;
        const std::vector<float> *src = &items[i].combinedEmbed;
        if (embeddingMode == "visual" && items[i].visualEmbed.size() == D)
            src = &items[i].visualEmbed;
        else if (embeddingMode == "transcript" && items[i].textEmbed.size() == D)
            src = &items[i].textEmbed;
        else if (src->size() != D && items[i].visualEmbed.size() == D)
            src = &items[i].visualEmbed;

        if (src->size() == D) {
            std::copy(src->begin(), src->end(), &flat[static_cast<size_t>(i) * D]);
        }
    }

    UmapParams up;
    up.nNeighbors = std::clamp(std::min(12, n - 1), 2, 15);
    up.epochs = (n < 200) ? 260 : 200;
    auto coords = computeUmap3D(flat, n, D, up);
    auto clusters = clusterEmbeddings(flat, n, D, 0);

    std::vector<float> px(n), py(n), pz(n);
    for (int i = 0; i < n; ++i) {
        px[i] = coords[i][0];
        py[i] = coords[i][1];
        pz[i] = coords[i][2];
    }
    if (!m_store.updateLayoutAndClusters(ids, px, py, pz, clusters.assignments)) {
        errorOut = "Failed to save UMAP coordinates to SQLite";
        return false;
    }
    return true;
}

} // namespace nebula
