// nebula — Native CUDA 3D multimodal media explorer and organizer powered by Clipstral 1.24B.

#include <QCommandLineParser>
#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>
#include <QGuiApplication>
#include <QIcon>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QQmlApplicationEngine>
#include <QQmlContext>
#include <QQuickImageProvider>
#include <QQuickStyle>
#include <QQuickWindow>
#include <QSurfaceFormat>
#include <QUrl>

#include <atomic>
#include <cstdio>
#include <iostream>

#include "backend.h"
#include "bpe_tokenizer.h"
#include "clipstral_cuda.h"
#include "indexer.h"
#include "media_store.h"
#include "nebula_viewport.h"
#include "organizer.h"
#include "theme.h"
#include "translator.h"

namespace {

// Serves cached SQLite thumbnails for media items and 4D snake video sections directly to QML.
class NebulaImageProvider : public QQuickImageProvider {
public:
    explicit NebulaImageProvider(Backend *backend)
        : QQuickImageProvider(QQuickImageProvider::Image), m_backend(backend) {}

    QImage requestImage(const QString &id, QSize *size, const QSize &requestedSize) override {
        QImage img;
        if (m_backend) {
            if (id.startsWith("media/"))
                img = m_backend->thumbnailForMediaId(id.mid(6).toLongLong());
            else if (id.startsWith("section/"))
                img = m_backend->thumbnailForSectionId(id.mid(8).toLongLong());
        }
        if (img.isNull()) {
            img = QImage(256, 144, QImage::Format_RGB888);
            img.fill(QColor(26, 30, 40));
        }
        if (size)
            *size = img.size();
        if (requestedSize.width() > 0 && requestedSize.height() > 0)
            return img.scaled(requestedSize, Qt::KeepAspectRatioByExpanding, Qt::SmoothTransformation);
        return img;
    }

private:
    Backend *m_backend = nullptr;
};

int runCli(int argc, char *argv[]) {
    qputenv("QT_QPA_PLATFORM", "offscreen");
    QCoreApplication app(argc, argv);
    app.setApplicationName("nebula");
    app.setApplicationVersion("0.2.0");

    QStringList args = app.arguments();
    if (args.size() < 2)
        return 1;
    const QString cmd = args[1];
    const bool jsonOut = args.contains("--json");

    auto getFlag = [&](const QString &flag, const QString &fallback = {}) -> QString {
        int i = args.indexOf(flag);
        if (i >= 0 && i + 1 < args.size())
            return args[i + 1];
        return fallback;
    };

    const QString modelDir = getFlag("--model", Backend::defaultModelDir());
    const QString dbPath = getFlag("--db", Backend::defaultDbPath());
    const QString precStr = getFlag("--precision", "fp8").toLower();
    const auto prec = (precStr == "bf16") ? nebula::Precision::BF16 : nebula::Precision::FP8;

    auto emitError = [&](const QString &msg) -> int {
        if (jsonOut) {
            QJsonObject o{{"ok", false}, {"error", msg}};
            std::cerr << QJsonDocument(o).toJson(QJsonDocument::Compact).toStdString() << "\n";
        } else {
            std::cerr << "nebula: " << msg.toStdString() << "\n";
        }
        return 1;
    };

    if (cmd == "bench") {
        nebula::ClipstralEngine eng;
        std::string err;
        if (!eng.load(modelDir.toStdString(), prec, err))
            return emitError(QString::fromStdString(err));
        auto b = eng.benchmark();
        auto gpu = eng.gpuInfo();
        if (jsonOut) {
            QJsonObject o{
                {"ok", true},
                {"gpu", QString::fromStdString(gpu.name)},
                {"precision", eng.precision() == nebula::Precision::FP8 ? "fp8" : "bf16"},
                {"text_ms", b.textMs},
                {"image_ms", b.imageMs},
                {"video_16f_ms", b.video16fMs},
                {"bf16_fp8_text_cossim", b.bf16Fp8TextCosSim},
                {"bf16_fp8_video_cossim", b.bf16Fp8VideoCosSim},
            };
            std::cout << QJsonDocument(o).toJson(QJsonDocument::Compact).toStdString() << "\n";
        } else {
            std::printf("GPU: %s (%s)\nText: %.2f ms | Image (448px): %.2f ms | Video (16f 448px): %.2f ms\nBF16 vs FP8 cosSim: text=%.5f video=%.5f\n",
                        gpu.name.c_str(), eng.precision() == nebula::Precision::FP8 ? "FP8" : "BF16",
                        b.textMs, b.imageMs, b.video16fMs, b.bf16Fp8TextCosSim, b.bf16Fp8VideoCosSim);
        }
        return 0;
    }

    if (cmd == "index") {
        if (args.size() < 3 || args[2].startsWith('-'))
            return emitError("Usage: nebula index <directory> [--no-transcribe] [--force] [--precision bf16|fp8] [--json]");
        const QString dir = QFileInfo(args[2]).absoluteFilePath();

        nebula::ClipstralEngine eng;
        nebula::BpeTokenizer tok;
        nebula::MediaStore store;
        QString err;
        std::string engErr;
        if (!tok.load(modelDir + "/tokenizer.json", err))
            return emitError(err);
        if (!eng.load(modelDir.toStdString(), prec, engErr))
            return emitError(QString::fromStdString(engErr));
        if (!store.open(dbPath, err))
            return emitError(err);

        nebula::IndexOptions opts;
        // Whisper speech transcription is enabled by default; pass --no-transcribe to skip.
        opts.transcribeSpeech = !args.contains("--no-transcribe");
        opts.forceReindex = args.contains("--force");

        nebula::MediaIndexer indexer(eng, tok, store);
        std::atomic<bool> cancel{false};
        nebula::IndexProgress last;
        bool ok = indexer.indexDirectory(dir, opts, cancel, [&](const nebula::IndexProgress &p) {
            last = p;
            if (!jsonOut && p.total > 0)
                std::fprintf(stderr, "\r[%d/%d] %s: %s   ", p.current, p.total,
                             qPrintable(p.stage), qPrintable(p.currentFile));
        }, err);
        if (!jsonOut)
            std::fprintf(stderr, "\n");
        if (!ok)
            return emitError(err);

        auto items = store.loadAll(dir);
        auto clusters = store.loadClusterSummary(dir);
        if (jsonOut) {
            QJsonArray clArr;
            for (const auto &c : clusters) {
                clArr.append(QJsonObject{
                    {"cluster_id", c.clusterId},
                    {"label", c.label},
                    {"members", c.memberCount},
                    {"aic", c.aicScore},
                });
            }
            QJsonObject o{
                {"ok", true},
                {"directory", dir},
                {"indexed", last.indexed},
                {"skipped", last.skipped},
                {"failed", last.failed},
                {"total", static_cast<int>(items.size())},
                {"gmm_clusters", clArr},
            };
            std::cout << QJsonDocument(o).toJson(QJsonDocument::Compact).toStdString() << "\n";
        } else {
            std::printf("Indexed %d new, %d cached, %d failed (%zu total · %zu GMM+AIC clusters in %s)\n",
                        last.indexed, last.skipped, last.failed, items.size(), clusters.size(), qPrintable(dir));
        }
        return 0;
    }

    if (cmd == "search") {
        if (args.size() < 3 || args[2].startsWith('-'))
            return emitError("Usage: nebula search <query> [--dir <directory>] [--threshold 0.28] [--json]");
        const QString query = args[2];
        const QString dir = getFlag("--dir");
        const double threshold = getFlag("--threshold", "0.28").toDouble();

        nebula::ClipstralEngine eng;
        nebula::BpeTokenizer tok;
        nebula::MediaStore store;
        QString err;
        std::string engErr;
        if (!tok.load(modelDir + "/tokenizer.json", err))
            return emitError(err);
        if (!eng.load(modelDir.toStdString(), prec, engErr))
            return emitError(QString::fromStdString(engErr));
        if (!store.open(dbPath, err))
            return emitError(err);

        auto qEmb = eng.encodeText(tok.encode(query));
        auto items = store.loadAll(dir);
        struct Hit {
            QString path;
            QString filename;
            float score;
            double timestamp;
            QString snippet;
        };
        std::vector<Hit> hits;
        auto dot = [](const std::vector<float> &a, const std::vector<float> &b) {
            if (a.size() != b.size()) return 0.0f;
            float s = 0;
            for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
            return s;
        };
        for (const auto &it : items) {
            auto calText = [](float raw) { return std::max(0.0f, (raw - 0.18f) / 0.82f); };
            float best = std::max({
                dot(qEmb, it.visualEmbed),
                calText(dot(qEmb, it.textEmbed)),
                dot(qEmb, it.combinedEmbed) - 0.06f
            });
            double ts = -1.0;
            QString snip;
            float bestChunk = -1.0f;
            for (const auto &ch : it.chunks) {
                float cs = calText(dot(qEmb, ch.embed));
                if (ch.text.toLower().contains(query.toLower()))
                    cs = std::max(cs + 0.16f, 0.48f);
                if (cs > bestChunk) {
                    bestChunk = cs;
                    ts = ch.startSec;
                    snip = ch.text;
                }
            }
            if (bestChunk > best)
                best = bestChunk;
            if (best >= float(threshold))
                hits.push_back({it.path, it.filename, best, ts, snip});
        }
        std::sort(hits.begin(), hits.end(), [](const Hit &a, const Hit &b) { return a.score > b.score; });

        if (jsonOut) {
            QJsonArray arr;
            for (const auto &h : hits) {
                arr.append(QJsonObject{
                    {"path", h.path},
                    {"filename", h.filename},
                    {"score", h.score},
                    {"timestamp_sec", h.timestamp},
                    {"snippet", h.snippet},
                });
            }
            QJsonObject o{{"ok", true}, {"query", query}, {"matches", arr}};
            std::cout << QJsonDocument(o).toJson(QJsonDocument::Compact).toStdString() << "\n";
        } else {
            for (const auto &h : hits) {
                std::printf("%.3f  %s", h.score, qPrintable(h.path));
                if (h.timestamp >= 0.0)
                    std::printf("  [%s] %s", qPrintable(Backend::formatDuration(h.timestamp)), qPrintable(h.snippet.left(80)));
                std::printf("\n");
            }
        }
        return 0;
    }

    if (cmd == "cluster") {
        const QString dir = getFlag("--dir");
        const int k = getFlag("--k", "0").toInt();
        const bool apply = args.contains("--apply");

        nebula::MediaStore store;
        QString err;
        if (!store.open(dbPath, err))
            return emitError(err);
        auto items = store.loadAll(dir);
        if (items.empty())
            return emitError("No indexed media items found");

        nebula::ClipstralEngine eng;
        nebula::BpeTokenizer tok;
        std::string engErr;
        bool hasModel = tok.load(modelDir + "/tokenizer.json", err) &&
                        eng.load(modelDir.toStdString(), prec, engErr);

        QString root = dir.isEmpty() ? QFileInfo(items.front().path).absolutePath() : QFileInfo(dir).absoluteFilePath();
        nebula::Organizer org(store, hasModel ? &eng : nullptr, hasModel ? &tok : nullptr);
        auto plan = org.planAutoClusters(items, root, "combined", k);

        int moved = 0;
        if (apply && !plan.moves.empty()) {
            if (!org.applyPlan(plan, moved, err))
                return emitError(err);
        }

        if (jsonOut) {
            QJsonArray arr;
            for (const auto &m : plan.moves) {
                arr.append(QJsonObject{
                    {"src", m.srcPath}, {"dst", m.dstPath}, {"bucket", m.bucketName}, {"score", m.score}
                });
            }
            QJsonObject o{{"ok", true}, {"applied", apply}, {"moved", moved}, {"plan", arr}};
            std::cout << QJsonDocument(o).toJson(QJsonDocument::Compact).toStdString() << "\n";
        } else {
            for (const auto &m : plan.moves)
                std::printf("[%s] %s -> %s\n", qPrintable(m.bucketName), qPrintable(m.srcPath), qPrintable(m.dstPath));
            if (apply)
                std::printf("Applied %d moves.\n", moved);
        }
        return 0;
    }

    return emitError(QString("Unknown command: %1").arg(cmd));
}

} // namespace

int main(int argc, char *argv[]) {
    if (argc >= 2) {
        const QString cmd = QString::fromLocal8Bit(argv[1]);
        if (cmd == "index" || cmd == "search" || cmd == "cluster" || cmd == "bench") {
            return runCli(argc, argv);
        }
    }

    QSurfaceFormat glFmt;
    glFmt.setRenderableType(QSurfaceFormat::OpenGL);
    glFmt.setVersion(3, 3);
    glFmt.setProfile(QSurfaceFormat::CoreProfile);
    glFmt.setDepthBufferSize(24);
    glFmt.setSamples(4);
    QSurfaceFormat::setDefaultFormat(glFmt);
    QQuickWindow::setGraphicsApi(QSGRendererInterface::OpenGL);

    QGuiApplication app(argc, argv);
    app.setApplicationName("nebula");
    app.setApplicationVersion("0.2.0");
    app.setDesktopFileName("nebula");
    app.setWindowIcon(QIcon::fromTheme("nebula"));

    QQuickStyle::setStyle("Material");
    qmlRegisterType<NebulaViewport>("Nebula", 1, 0, "NebulaViewport");

    Translator translator;
    app.installTranslator(&translator);

    Theme theme;
    Backend backend;

    QString initialDir;
    const QStringList args = app.arguments();
    if (args.size() >= 3 && args[1] == "open") {
        initialDir = args[2];
    } else if (args.size() >= 2 && !args[1].startsWith('-') && args[1] != "open") {
        initialDir = args[1];
    }
    if (!initialDir.isEmpty())
        backend.openDirectory(initialDir, false);

    backend.loadModelAsync();

    QQmlApplicationEngine engine;
    engine.addImageProvider("nebula", new NebulaImageProvider(&backend));
    QObject::connect(&translator, &Translator::changed, &engine, &QQmlEngine::retranslate);
    engine.rootContext()->setContextProperty("translator", &translator);
    engine.rootContext()->setContextProperty("theme", &theme);
    engine.rootContext()->setContextProperty("backend", &backend);
    engine.load(QUrl("qrc:/Main.qml"));
    if (engine.rootObjects().isEmpty())
        return 1;

    return app.exec();
}
