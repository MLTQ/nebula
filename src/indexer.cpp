#include "indexer.h"
#include "organizer.h"
#include "umap_cuda.h"

#include <QBuffer>
#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QFileInfo>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QProcess>
#include <QRegularExpression>
#include <QSet>
#include <QStandardPaths>
#include <QTemporaryDir>
#include <QThread>

#include <algorithm>
#include <cmath>
#include <future>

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
    : m_engine(engine), m_tokenizer(tokenizer), m_store(store), m_labeler(&engine, &tokenizer, &store) {}

bool MediaIndexer::isVideoFile(const QString &path) {
    static const QStringList exts = {"mp4", "mkv", "mov", "webm", "avi", "m4v", "ts", "flv", "wmv", "mpg", "mpeg"};
    return exts.contains(QFileInfo(path).suffix().toLower());
}

bool MediaIndexer::isImageFile(const QString &path) {
    static const QStringList exts = {"jpg", "jpeg", "png", "webp", "bmp"};
    return exts.contains(QFileInfo(path).suffix().toLower());
}

QString MediaIndexer::findWhisperExecutable() {
    // Always prefer native C++/CUDA whisper.cpp over Python whisper
    for (const QString &cand : {QString("whisper-cli"), QString("whisper-cpp"), QString("whisper")}) {
        QString p = findTool(cand);
        if (!p.isEmpty())
            return p;
    }
    return {};
}

QString MediaIndexer::findWhisperModelPath() {
    const QString env = qEnvironmentVariable("NEBULA_WHISPER_MODEL");
    if (!env.isEmpty() && QFileInfo::exists(env))
        return env;

    const QString home = QDir::homePath();
    const QStringList candidates = {
        home + "/.cache/nebula/models/whisper/ggml-base.bin",
        home + "/.cache/nebula/models/whisper/ggml-base.en.bin",
        home + "/.cache/nebula/models/whisper/ggml-small.bin",
        home + "/.cache/nebula/models/whisper/ggml-tiny.bin",
        home + "/.local/share/whisper/ggml-base.bin",
        "/usr/share/whisper.cpp/ggml-base.bin",
    };
    for (const QString &c : candidates) {
        if (QFileInfo::exists(c))
            return c;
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
                if (atomicCues.empty() || atomicCues.back().text != cueText)
                    atomicCues.push_back({start, end, cueText});
            }
        } else {
            ++i;
        }
    }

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

QByteArray MediaIndexer::encodeRgbFrameToJpeg(const uint8_t *rgb, int width, int height) {
    QImage img(rgb, width, height, width * 3, QImage::Format_RGB888);
    QImage scaled = (width > 320) ? img.scaledToWidth(320, Qt::SmoothTransformation) : img.copy();
    QByteArray jpg;
    QBuffer buf(&jpg);
    buf.open(QIODevice::WriteOnly);
    scaled.save(&buf, "JPEG", 82);
    return jpg;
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
    if (out.isEmpty() && !isImage && seekSec > 0.5)
        return extractThumbnail(path, 0.0, true);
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
                                                   const IndexOptions &options,
                                                   std::atomic<bool> &cancelFlag,
                                                   const std::function<void(const QString &)> &onStage) {
    QFileInfo fi(path);
    const QString stem = fi.absolutePath() + "/" + fi.completeBaseName();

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

    if (!options.transcribeSpeech || cancelFlag.load())
        return {};

    const QString whisperExe = findWhisperExecutable();
    const QString ffmpeg = findTool("ffmpeg");
    if (whisperExe.isEmpty() || ffmpeg.isEmpty())
        return {};

    QTemporaryDir tmpDir;
    if (!tmpDir.isValid())
        return {};

    if (onStage)
        onStage("Extracting audio for Whisper");

    const QString wavPath = tmpDir.filePath("audio.wav");
    QProcess wavProc;
    wavProc.start(ffmpeg, {
        "-v", "error", "-nostdin",
        "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wavPath
    });
    while (!wavProc.waitForFinished(250)) {
        if (cancelFlag.load()) {
            wavProc.kill();
            wavProc.waitForFinished(2000);
            return {};
        }
    }
    if (wavProc.exitCode() != 0 || !QFileInfo::exists(wavPath) || QFileInfo(wavPath).size() < 1024)
        return {};

    QProcess wProc;
    wProc.setProcessChannelMode(QProcess::MergedChannels);

    // Pin whisper to whichever CUDA GPU has >= 700 MB free (preferring higher SM like RTX 4090)
    int bestGpu = ClipstralEngine::bestCudaDeviceForMemory(size_t(700) * 1024 * 1024);
    if (bestGpu >= 0) {
        QProcessEnvironment env = QProcessEnvironment::systemEnvironment();
        env.insert("CUDA_VISIBLE_DEVICES", QString::number(bestGpu));
        wProc.setProcessEnvironment(env);
    }

    const QString exeName = QFileInfo(whisperExe).fileName();
    const QString ggmlModel = findWhisperModelPath();
    const bool isNativeCpp = (exeName.contains("whisper-cli") || exeName.contains("whisper-cpp")) && !ggmlModel.isEmpty();

    QString expectedSrtPath;
    if (isNativeCpp) {
        if (onStage)
            onStage("Transcribing speech (whisper.cpp CUDA)");
        const QString outPrefix = tmpDir.filePath("transcript");
        expectedSrtPath = outPrefix + ".srt";
        const int threads = std::clamp(QThread::idealThreadCount(), 2, 8);
        wProc.start(whisperExe, {
            "-m", ggmlModel,
            "-f", wavPath,
            "-l", "auto",
            "-t", QString::number(threads),
            "-fa",
            "-pp",
            "-osrt",
            "-of", outPrefix
        });
    } else {
        if (onStage)
            onStage("Transcribing speech (whisper)");
        expectedSrtPath = tmpDir.filePath("audio.srt");
        wProc.start(whisperExe, {
            wavPath,
            "--model", options.whisperModel,
            "--device", bestGpu >= 0 ? "cuda" : "cpu",
            "--output_format", "srt",
            "--output_dir", tmpDir.path()
        });
    }

    // Stream live progress percentage / timestamps while supporting instant Cancel
    static const QRegularExpression pctRx(R"(progress\s*=\s*(\d+)%)");
    static const QRegularExpression tsRx(R"(\[(\d{2}:\d{2}:\d{2}\.\d{3})\s*-->)");
    QString lineBuf;
    while (wProc.state() != QProcess::NotRunning) {
        if (cancelFlag.load()) {
            wProc.kill();
            wProc.waitForFinished(2000);
            return {};
        }
        if (wProc.waitForReadyRead(250)) {
            lineBuf += QString::fromUtf8(wProc.readAll());
            int nl = -1;
            while ((nl = lineBuf.indexOf('\n')) >= 0) {
                const QString line = lineBuf.left(nl);
                lineBuf.remove(0, nl + 1);
                auto pm = pctRx.match(line);
                if (pm.hasMatch() && onStage) {
                    onStage(QString("Transcribing speech (%1%)").arg(pm.captured(1)));
                } else {
                    auto tm = tsRx.match(line);
                    if (tm.hasMatch() && onStage)
                        onStage(QString("Transcribing @ %1").arg(tm.captured(1).left(8)));
                }
            }
        }
    }

    if (wProc.exitCode() == 0 && QFileInfo::exists(expectedSrtPath)) {
        QFile sf(expectedSrtPath);
        if (sf.open(QIODevice::ReadOnly))
            return QString::fromUtf8(sf.readAll());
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

    m_labeler.ensureTaxonomyLoaded();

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

    // Producer-consumer 1-item CPU lookahead: decode next file's ffprobe + thumbnail + RGB frames
    // on a background CPU thread while the GPU runs Clipstral + Whisper on the current video!
    struct PrefetchedMedia {
        int fileIdx = -1;
        bool ok = false;
        double durationSec = 0.0;
        int srcW = 0, srcH = 0;
        int targetW = 0, targetH = 0;
        bool hasSubs = false;
        QByteArray thumbnailJpg;
        std::vector<uint8_t> rgb;
        int actualFrames = 0;
    };

    auto decodeMediaCpu = [&](int targetIdx) -> PrefetchedMedia {
        PrefetchedMedia pm;
        pm.fileIdx = targetIdx;
        if (targetIdx < 0 || targetIdx >= files.size() || cancelFlag.load())
            return pm;
        const QString p = files[targetIdx];
        const bool isImg = isImageFile(p);
        if (!probeMedia(p, pm.durationSec, pm.srcW, pm.srcH, pm.hasSubs))
            return pm;
        ClipstralEngine::computeKeepRatioSize(pm.srcH, pm.srcW, options.maxImageSide, pm.targetH, pm.targetW);
        pm.thumbnailJpg = extractThumbnail(p, pm.durationSec * 0.25, isImg);
        if (isImg) {
            pm.ok = extractImageRgb(p, pm.targetW, pm.targetH, pm.rgb);
            pm.actualFrames = pm.ok ? 1 : 0;
        } else {
            pm.ok = extractVideoFramesRgb(p, pm.durationSec, options.videoFrames,
                                          pm.targetW, pm.targetH, pm.rgb, pm.actualFrames);
        }
        return pm;
    };

    auto findNextWorkIndex = [&](int afterIdx) -> int {
        for (int j = afterIdx + 1; j < files.size(); ++j) {
            QFileInfo nfi(files[j]);
            if (options.forceReindex ||
                !m_store.isUpToDate(nfi.absoluteFilePath(), nfi.lastModified().toSecsSinceEpoch(), nfi.size(), true)) {
                return j;
            }
        }
        return -1;
    };

    std::future<PrefetchedMedia> prefetchFut;
    int prefetchedIdx = -1;
    auto launchPrefetchAfter = [&](int currentIdx) {
        int nextIdx = findNextWorkIndex(currentIdx);
        if (nextIdx >= 0 && !cancelFlag.load()) {
            prefetchedIdx = nextIdx;
            prefetchFut = std::async(std::launch::async, decodeMediaCpu, nextIdx);
        } else {
            prefetchedIdx = -1;
        }
    };

    for (int idx = 0; idx < files.size(); ++idx) {
        if (cancelFlag.load()) {
            if (prefetchFut.valid())
                prefetchFut.wait();
            if (prog.indexed > 0)
                recomputeLayout(root.absolutePath(), "combined", errorOut);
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

        if (!options.forceReindex && m_store.isUpToDate(fi.absoluteFilePath(), mtime, sizeBytes, true)) {
            prog.skipped++;
            prog.stage = "Cached";
            if (onProgress)
                onProgress(prog);
            continue;
        }

        prog.stage = isImg ? "Embedding image" : "Extracting & embedding video";
        if (onProgress)
            onProgress(prog);

        PrefetchedMedia pm;
        if (prefetchFut.valid() && prefetchedIdx == idx) {
            pm = prefetchFut.get();
            prefetchedIdx = -1;
        } else {
            if (prefetchFut.valid()) {
                prefetchFut.wait();
                prefetchedIdx = -1;
            }
            pm = decodeMediaCpu(idx);
        }

        // Kick off CPU decode for video N+1 right before GPU work begins on video N!
        launchPrefetchAfter(idx);

        if (!pm.ok) {
            prog.failed++;
            continue;
        }

        const double durationSec = pm.durationSec;
        const int srcW = pm.srcW;
        const int srcH = pm.srcH;
        const bool hasSubs = pm.hasSubs;
        const int targetW = pm.targetW;
        const int targetH = pm.targetH;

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
        item.thumbnailJpg = std::move(pm.thumbnailJpg);

        std::vector<uint8_t> rgb = std::move(pm.rgb);
        int actualFrames = pm.actualFrames;
        if (isImg) {
            item.visualEmbed = m_engine.encodeImageRgb(rgb.data(), targetH, targetW);
        } else {
            if (actualFrames == 1)
                item.visualEmbed = m_engine.encodeImageRgb(rgb.data(), targetH, targetW);
            else
                item.visualEmbed = m_engine.encodeVideoRgb(rgb.data(), actualFrames, targetH, targetW);
        }

        if (item.visualEmbed.size() != ClipstralEngine::kEmbedDim) {
            prog.failed++;
            continue;
        }

        const QString titleText = cleanTitleFromPath(path);
        std::vector<float> titleEmbed;
        if (!titleText.isEmpty())
            titleEmbed = m_engine.encodeText(m_tokenizer.encode(titleText));

        QString rawSubs;
        if (!isImg) {
            rawSubs = extractSubtitlesOrTranscript(path, hasSubs, options, cancelFlag, [&](const QString &st) {
                prog.stage = st;
                if (onProgress)
                    onProgress(prog);
            });
            if (cancelFlag.load()) {
                if (prefetchFut.valid())
                    prefetchFut.wait();
                if (prog.indexed > 0)
                    recomputeLayout(root.absolutePath(), "combined", errorOut);
                errorOut = "Cancelled";
                return false;
            }
        }

        if (!rawSubs.isEmpty()) {
            prog.stage = "Embedding transcript";
            if (onProgress)
                onProgress(prog);

            double chunkTarget = std::clamp(durationSec / 6.0, 1.5, 45.0);
            auto cues = parseSubtitlesToChunks(rawSubs, chunkTarget);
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

        // Build per-section 4D snake embeddings, thumbnails, and zero-shot concept labels for videos
        if (!isImg && actualFrames > 0) {
            prog.stage = "Embedding 4D snake sections";
            if (onProgress)
                onProgress(prog);

            const int numSections = std::clamp(std::min(options.videoSections, actualFrames), 2, actualFrames);
            const size_t frameBytes = static_cast<size_t>(targetW) * targetH * 3;
            const double safeDur = std::max(durationSec, 0.1);

            for (int s = 0; s < numSections; ++s) {
                int fStart = (s * actualFrames) / numSections;
                int fEnd = std::max(fStart + 1, ((s + 1) * actualFrames) / numSections);
                int fMid = std::clamp((fStart + fEnd) / 2, 0, actualFrames - 1);

                VideoSection sec;
                sec.sectionIndex = s;
                sec.startSec = safeDur * double(s) / double(numSections);
                sec.endSec = safeDur * double(s + 1) / double(numSections);

                const uint8_t *framePtr = rgb.data() + static_cast<size_t>(fMid) * frameBytes;
                sec.thumbnailJpg = encodeRgbFrameToJpeg(framePtr, targetW, targetH);

                // Encode the section's representative frame via Clipstral's vision tower (~13 ms on RTX 4090)
                sec.visualEmbed = m_engine.encodeImageRgb(framePtr, targetH, targetW);

                // Gather overlapping transcript chunks for this time slice
                std::vector<float> secTextAcc(ClipstralEngine::kEmbedDim, 0.0f);
                int secChunks = 0;
                QStringList secSnips;
                for (const auto &ch : item.chunks) {
                    bool overlaps = (ch.endSec >= sec.startSec - 1.5 && ch.startSec <= sec.endSec + 1.5);
                    if (overlaps && ch.embed.size() == ClipstralEngine::kEmbedDim) {
                        for (int d = 0; d < ClipstralEngine::kEmbedDim; ++d)
                            secTextAcc[d] += ch.embed[d];
                        ++secChunks;
                        secSnips.append(ch.text);
                    }
                }
                if (secChunks > 0) {
                    sec.textEmbed = normalizeVec(secTextAcc);
                    sec.snippet = secSnips.join(" ").left(200);
                    sec.combinedEmbed = blendNormalized(sec.visualEmbed, 0.55f, sec.textEmbed, 0.45f);
                } else {
                    sec.textEmbed = item.textEmbed;
                    sec.combinedEmbed = sec.visualEmbed;
                }

                auto [lbl, sc] = m_labeler.labelSectionOffline(sec, sec.combinedEmbed);
                sec.semanticLabel = lbl;
                sec.labelScore = sc;
                item.sections.push_back(std::move(sec));
            }
        }

        m_store.upsertItem(item);
        prog.indexed++;

        // Periodically recompute 3D UMAP + GMM-AIC layout during long indexing runs so
        // videos populate 3D space live and an abrupt close never leaves items stuck at (0,0,0).
        if (prog.indexed == 3 || (prog.indexed > 3 && prog.indexed % 10 == 0)) {
            QString layoutErr;
            if (recomputeLayout(root.absolutePath(), "combined", layoutErr)) {
                prog.layoutUpdated = true;
                if (onProgress)
                    onProgress(prog);
                prog.layoutUpdated = false;
            }
        }
    }

    if (prefetchFut.valid())
        prefetchFut.wait();

    m_store.pruneMissingFiles(root.absolutePath());

    prog.stage = "Computing 3D UMAP & GMM-AIC clusters";
    if (onProgress)
        onProgress(prog);

    return recomputeLayout(root.absolutePath(), "combined", errorOut);
}

bool MediaIndexer::recomputeLayout(const QString &rootDir, const QString &embeddingMode, QString &errorOut) {
    auto items = m_store.loadAll(rootDir);
    if (items.empty())
        return true;

    m_labeler.ensureTaxonomyLoaded();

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

        if (src->size() == D)
            std::copy(src->begin(), src->end(), &flat[static_cast<size_t>(i) * D]);
    }

    UmapParams up;
    up.nNeighbors = std::clamp(std::min(12, n - 1), 2, 15);
    up.epochs = (n < 200) ? 260 : 200;
    auto coords = computeUmap3D(flat, n, D, up);

    // Gaussian Mixture Model with Akaike Information Criterion (AIC) automatic cluster selection!
    auto gmm = clusterEmbeddingsGmmAic(flat, n, D, 0);

    std::vector<ClusterInfo> summary(static_cast<size_t>(gmm.numClusters));
    for (int c = 0; c < gmm.numClusters; ++c) {
        summary[c].clusterId = c;
        summary[c].label = QString("Cluster %1").arg(c + 1);
        summary[c].aicScore = gmm.bestAic;
    }

    std::vector<float> px(n), py(n), pz(n);
    for (int i = 0; i < n; ++i) {
        px[i] = coords[i][0];
        py[i] = coords[i][1];
        pz[i] = coords[i][2];
        int c = gmm.assignments[i];
        items[i].clusterId = c;
        if (c >= 0 && c < gmm.numClusters) {
            summary[c].memberCount++;
            summary[c].centerX += px[i];
            summary[c].centerY += py[i];
            summary[c].centerZ += pz[i];
        }
    }

    // Tier 1 (c-TF-IDF + Clipstral reranking) + Tier 2 (~220 fine-grained taxonomy) cluster labels!
    auto offlineLabels = m_labeler.labelClustersOffline(items, summary, embeddingMode);
    std::vector<QString> clusterNames(static_cast<size_t>(std::max(gmm.numClusters, 1)));
    for (const auto &r : offlineLabels) {
        if (r.clusterId >= 0 && r.clusterId < static_cast<int>(summary.size())) {
            summary[r.clusterId].label = r.label;
            clusterNames[r.clusterId] = r.label;
        }
    }

    std::vector<QString> itemClusterLabels(n);
    for (int i = 0; i < n; ++i) {
        int c = gmm.assignments[i];
        itemClusterLabels[i] = (c >= 0 && c < gmm.numClusters) ? clusterNames[c] : QString("Unsorted");
    }

    for (auto &ci : summary) {
        if (ci.memberCount > 0) {
            ci.centerX /= float(ci.memberCount);
            ci.centerY /= float(ci.memberCount);
            ci.centerZ /= float(ci.memberCount);
        }
    }
    // Compute 3D bounding radius for each GMM cluster envelope
    for (int i = 0; i < n; ++i) {
        int c = gmm.assignments[i];
        if (c >= 0 && c < gmm.numClusters) {
            float dx = px[i] - summary[c].centerX;
            float dy = py[i] - summary[c].centerY;
            float dz = pz[i] - summary[c].centerZ;
            float dist = std::sqrt(dx * dx + dy * dy + dz * dz) + 0.14f;
            summary[c].radius = std::max(summary[c].radius, dist);
        }
    }

    if (!m_store.updateLayoutAndClusters(ids, px, py, pz, gmm.assignments, gmm.responsibilities, itemClusterLabels)) {
        errorOut = "Failed to save UMAP & GMM-AIC clusters to SQLite";
        return false;
    }
    m_store.saveClusterSummary(rootDir, gmm.bestAic, summary);

    // Project every video's 4D snake sections into the same 3D UMAP space!
    std::vector<int64_t> secIds;
    std::vector<float> sx, sy, sz;
    for (int i = 0; i < n; ++i) {
        const auto &it = items[i];
        const auto &parentEmb = (embeddingMode == "visual" && it.visualEmbed.size() == D) ? it.visualEmbed
                              : (embeddingMode == "transcript" && it.textEmbed.size() == D) ? it.textEmbed
                              : it.combinedEmbed;
        const int totalSec = static_cast<int>(it.sections.size());
        for (int s = 0; s < totalSec; ++s) {
            const auto &sec = it.sections[s];
            const auto &secEmb = (embeddingMode == "visual" && sec.visualEmbed.size() == D) ? sec.visualEmbed
                               : (embeddingMode == "transcript" && sec.textEmbed.size() == D) ? sec.textEmbed
                               : (sec.combinedEmbed.size() == D ? sec.combinedEmbed : sec.visualEmbed);
            auto p3 = projectIntoUmap3D(secEmb, parentEmb, coords[i], flat, coords, n, D, s, totalSec);
            secIds.push_back(sec.id);
            sx.push_back(p3[0]);
            sy.push_back(p3[1]);
            sz.push_back(p3[2]);
        }
    }
    m_store.updateSectionPositions(secIds, sx, sy, sz);
    return true;
}

bool MediaIndexer::relabelClustersFromEmbeddings(
    const QString &rootDir,
    const QString &embeddingMode,
    QString &errorOut,
    const LlmConfig *llmCfg,
    std::atomic<bool> *cancelFlag,
    const std::function<void(int done, int total, const QString &label)> &onStep) {

    auto items = m_store.loadAll(rootDir);
    auto clusters = m_store.loadClusterSummary(rootDir);
    if (items.empty() || clusters.empty())
        return false;

    m_labeler.ensureTaxonomyLoaded();

    std::atomic<bool> localCancel{false};
    std::atomic<bool> &cf = cancelFlag ? *cancelFlag : localCancel;

    auto persistClusterNames = [&](const std::vector<ClusterInfo> &cls) {
        QHash<int, QString> nameById;
        for (const auto &c : cls)
            nameById.insert(c.clusterId, c.label);

        const int n = static_cast<int>(items.size());
        std::vector<int64_t> ids(n);
        std::vector<float> px(n), py(n), pz(n), probs(n);
        std::vector<int> cids(n);
        std::vector<QString> clbls(n);
        for (int i = 0; i < n; ++i) {
            ids[i] = items[i].id;
            px[i] = items[i].posX;
            py[i] = items[i].posY;
            pz[i] = items[i].posZ;
            cids[i] = items[i].clusterId;
            probs[i] = items[i].clusterProb;
            clbls[i] = nameById.value(items[i].clusterId, items[i].clusterLabel);
        }
        m_store.updateLayoutAndClusters(ids, px, py, pz, cids, probs, clbls);
        double aic = cls.empty() ? 0.0 : cls.front().aicScore;
        m_store.saveClusterSummary(rootDir, aic, cls);
    };

    // Upgrade 4D-snake section labels using the ~220 fine-grained visual taxonomy + transcript keywords
    constexpr int D = ClipstralEngine::kEmbedDim;
    std::vector<int64_t> secIds;
    std::vector<QString> secLabels;
    std::vector<float> secScores;
    for (const auto &it : items) {
        for (const auto &sec : it.sections) {
            const auto &secEmb = (embeddingMode == "visual" && sec.visualEmbed.size() == D) ? sec.visualEmbed
                               : (embeddingMode == "transcript" && sec.textEmbed.size() == D) ? sec.textEmbed
                               : (sec.combinedEmbed.size() == D ? sec.combinedEmbed : sec.visualEmbed);
            if (secEmb.size() == D) {
                auto [lbl, sc] = m_labeler.labelSectionOffline(sec, secEmb);
                secIds.push_back(sec.id);
                secLabels.push_back(lbl);
                secScores.push_back(sc);
            }
        }
    }
    if (!secIds.empty())
        m_store.updateSectionLabels(secIds, secLabels, secScores);

    // Respect locked (manually renamed) clusters so relabeling never overwrites custom user names
    std::vector<ClusterInfo> unlockedClusters;
    for (const auto &c : clusters) {
        if (!c.locked)
            unlockedClusters.push_back(c);
    }

    std::vector<ClusterLabelResult> labeled;
    if (llmCfg && llmCfg->enabled) {
        labeled = m_labeler.labelClustersWithLlm(
            items, unlockedClusters, embeddingMode, *llmCfg, cf,
            [&](int done, int total, const ClusterLabelResult &latest) {
                for (auto &c : clusters) {
                    if (c.clusterId == latest.clusterId && !c.locked) {
                        c.label = latest.label;
                        break;
                    }
                }
                persistClusterNames(clusters);
                if (onStep)
                    onStep(done, total, latest.label);
            });
    } else {
        labeled = m_labeler.labelClustersOffline(items, unlockedClusters, embeddingMode);
    }

    for (const auto &r : labeled) {
        for (auto &c : clusters) {
            if (c.clusterId == r.clusterId && !c.locked) {
                c.label = r.label;
                break;
            }
        }
    }
    persistClusterNames(clusters);
    (void)errorOut;
    return true;
}

} // namespace nebula
