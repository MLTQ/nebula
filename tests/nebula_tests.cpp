#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTcpServer>
#include <QTcpSocket>
#include <QTemporaryDir>
#include <QtTest>

#include <atomic>
#include <cmath>
#include <random>
#include <thread>

#include "backend.h"
#include "bpe_tokenizer.h"
#include "clipstral_cuda.h"
#include "indexer.h"
#include "labeler.h"
#include "media_store.h"
#include "organizer.h"
#include "theme.h"
#include "translator.h"
#include "umap_cuda.h"

class FakeFilePicker : public FilePicker {
public:
    QString pickedPath;
    void pickDirectory(const QString &, const QString &, std::function<void(const QString &)> onPicked) override {
        if (onPicked)
            onPicked(pickedPath);
    }
};

class NebulaTests : public QObject {
    Q_OBJECT

private slots:
    void keepRatioRoundsUpToGridUnit() {
        int h = 0, w = 0;
        nebula::ClipstralEngine::computeKeepRatioSize(1080, 1920, 448, h, w);
        QCOMPARE(w, 448);
        QCOMPARE(h, 252);
        QCOMPARE(h % 28, 0);
        QCOMPARE(w % 28, 0);

        nebula::ClipstralEngine::computeKeepRatioSize(200, 900, 672, h, w);
        QCOMPARE(w, 672);
        QCOMPARE(h, 168);
    }

    void subtitleParserMergesTimedCues() {
        const QString srt =
            "1\n00:00:01,000 --> 00:00:05,000\nWelcome back to the mystery podcast.\n\n"
            "2\n00:00:06,000 --> 00:00:12,000\nToday we discuss bigfoot sightings in Oregon.\n\n"
            "3\n00:01:20,000 --> 00:01:30,000\nLater we look at giant footprints near the creek.\n";
        auto chunks = nebula::MediaIndexer::parseSubtitlesToChunks(srt, 45.0, 480);
        QCOMPARE(int(chunks.size()), 2);
        QVERIFY(chunks[0].text.contains("bigfoot"));
        QCOMPARE(chunks[0].startSec, 1.0);
        QVERIFY(chunks[1].text.contains("footprints"));
        QCOMPARE(chunks[1].startSec, 80.0);
    }

    void umapAndClusteringSeparateDistinctClusters() {
        constexpr int N = 18;
        constexpr int D = 32;
        std::vector<float> emb(N * D, 0.0f);
        std::mt19937 rng(7);
        std::normal_distribution<float> noise(0.0f, 0.05f);

        // Create 3 well-separated orthogonal clusters
        for (int i = 0; i < N; ++i) {
            int c = i / 6;
            emb[i * D + c * 4 + 0] = 1.0f;
            emb[i * D + c * 4 + 1] = 0.8f;
            double norm = 0.0;
            for (int d = 0; d < D; ++d) {
                emb[i * D + d] += noise(rng);
                norm += emb[i * D + d] * emb[i * D + d];
            }
            norm = std::sqrt(norm);
            for (int d = 0; d < D; ++d)
                emb[i * D + d] /= float(norm);
        }

        auto coords = nebula::computeUmap3D(emb, N, D);
        QCOMPARE(int(coords.size()), N);
        for (const auto &p : coords) {
            QVERIFY(std::isfinite(p[0]) && std::fabs(p[0]) <= 1.0f);
            QVERIFY(std::isfinite(p[1]) && std::fabs(p[1]) <= 1.0f);
            QVERIFY(std::isfinite(p[2]) && std::fabs(p[2]) <= 1.0f);
        }

        auto cl = nebula::clusterEmbeddingsGmmAic(emb, N, D, 0);
        QCOMPARE(cl.numClusters, 3);
        QVERIFY(!cl.aicByK.empty());
        QVERIFY(std::isfinite(cl.bestAic));
        QCOMPARE(int(cl.responsibilities.size()), N);
        // Every pair inside cluster 0 should share the same cluster assignment with high posterior
        for (int i = 1; i < 6; ++i) {
            QCOMPARE(cl.assignments[i], cl.assignments[0]);
            QVERIFY(cl.responsibilities[i] > 0.8f);
        }
        QVERIFY(cl.assignments[0] != cl.assignments[6]);
        QVERIFY(cl.assignments[6] != cl.assignments[12]);

        // Verify 4D snake section projection returns finite bounded 3D coordinates
        std::vector<float> secEmb(emb.begin(), emb.begin() + D);
        auto p3 = nebula::projectIntoUmap3D(secEmb, secEmb, coords[0], emb, coords, N, D, 2, 6);
        QVERIFY(std::isfinite(p3[0]) && std::fabs(p3[0]) <= 1.2f);
        QVERIFY(std::isfinite(p3[1]) && std::fabs(p3[1]) <= 1.2f);
        QVERIFY(std::isfinite(p3[2]) && std::fabs(p3[2]) <= 1.2f);
    }

    void whisperDefaultAndSectionPersistence() {
        nebula::IndexOptions opts;
        QVERIFY(opts.transcribeSpeech);

        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        nebula::MediaStore store;
        QString err;
        QVERIFY(store.open(dir.filePath("sec.db"), err));

        nebula::MediaItem item;
        item.path = dir.filePath("demo.mp4");
        item.filename = "demo.mp4";
        item.folder = dir.path();
        item.mediaType = "video";
        item.visualEmbed = {1.0f, 0.0f};
        item.combinedEmbed = {1.0f, 0.0f};

        nebula::VideoSection s0, s1;
        s0.sectionIndex = 0; s0.startSec = 0.0; s0.endSec = 10.0;
        s0.semanticLabel = "Forest & Wilderness"; s0.labelScore = 0.61f;
        s0.snippet = "Walking through the woods"; s0.posX = 0.1f; s0.posY = 0.2f; s0.posZ = 0.3f;
        s1.sectionIndex = 1; s1.startSec = 10.0; s1.endSec = 20.0;
        s1.semanticLabel = "Bigfoot & Cryptids"; s1.labelScore = 0.74f;
        s1.snippet = "Huge footprints by the creek"; s1.posX = 0.4f; s1.posY = 0.5f; s1.posZ = 0.6f;
        item.sections = {s0, s1};

        QVERIFY(store.upsertItem(item) > 0);
        auto loaded = store.loadAll(dir.path());
        QCOMPARE(int(loaded.size()), 1);
        QCOMPARE(int(loaded[0].sections.size()), 2);
        QCOMPARE(loaded[0].sections[1].semanticLabel, QString("Bigfoot & Cryptids"));
        QVERIFY(std::fabs(loaded[0].sections[1].posY - 0.5f) < 1e-4f);
    }

    void organizerMovesCollisionSafelyAndUndoesAndRedoes() {
        QTemporaryDir dir;
        QVERIFY(dir.isValid());
        const QString f1 = dir.filePath("ep1_bigfoot.mp4");
        const QString f2 = dir.filePath("ep2_ocean.mp4");
        write(f1, "video1");
        write(f2, "video2");

        nebula::MediaStore store;
        QString err;
        QVERIFY(store.open(dir.filePath("test.db"), err));

        nebula::MediaItem m1, m2;
        m1.path = f1; m1.filename = "ep1_bigfoot.mp4"; m1.folder = dir.path();
        m1.mediaType = "video"; m1.visualEmbed = {1.0f, 0.0f}; m1.combinedEmbed = {1.0f, 0.0f};
        m2.path = f2; m2.filename = "ep2_ocean.mp4"; m2.folder = dir.path();
        m2.mediaType = "video"; m2.visualEmbed = {0.0f, 1.0f}; m2.combinedEmbed = {0.0f, 1.0f};
        m1.id = store.upsertItem(m1);
        m2.id = store.upsertItem(m2);
        QVERIFY(m1.id > 0 && m2.id > 0);

        nebula::Organizer org(store);
        auto items = store.loadAll(dir.path());
        auto plan = org.planManualSelection(items, {m1.id}, dir.path(), "Bigfoot Episodes");
        QCOMPARE(int(plan.moves.size()), 1);

        int moved = 0;
        QVERIFY(org.applyPlan(plan, moved, err));
        QCOMPARE(moved, 1);
        QVERIFY(!QFileInfo::exists(f1));
        QVERIFY(QFileInfo::exists(dir.filePath("Bigfoot Episodes/ep1_bigfoot.mp4")));
        QCOMPARE(store.undoableBatchCount(), 1);

        int restored = 0;
        QString desc;
        QVERIFY(org.undoLatest(restored, desc, err));
        QCOMPARE(restored, 1);
        QVERIFY(QFileInfo::exists(f1));
        QVERIFY(!QFileInfo::exists(dir.filePath("Bigfoot Episodes/ep1_bigfoot.mp4")));
        QCOMPARE(store.redoableBatchCount(), 1);

        int redone = 0;
        QVERIFY(org.redoLatest(redone, desc, err));
        QCOMPARE(redone, 1);
        QVERIFY(QFileInfo::exists(dir.filePath("Bigfoot Episodes/ep1_bigfoot.mp4")));
    }

    void themeFallsBackAndReadsAccent() {
        QTemporaryDir dir;
        Theme fallback(dir.path());
        QCOMPARE(fallback.accent(), QString("#FFD60A"));
        QCOMPARE(fallback.accentForeground(), QString("black"));

        QDir(dir.path()).mkpath("theme");
        write(dir.path() + "/theme/colors.toml", "accent = \"#112233\"\n");
        Theme themed(dir.path());
        QCOMPARE(themed.accent(), QString("#112233"));
        QCOMPARE(themed.accentForeground(), QString("white"));
    }

    void themeFollowsHyprlandRounding() {
        QTemporaryDir dir;
        const QString response = dir.filePath("response.json");
        const QString command = dir.filePath("hyprctl");
        write(command, "#!/bin/sh\ncat '" + response.toUtf8() + "'\n");
        QVERIFY(QFile::setPermissions(command, QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner));
        write(response, "{\"int\":0}");

        Theme theme(dir.path(), nullptr, command);
        QCOMPARE(theme.radius(), 0);
        write(response, "{\"int\":6}");
        QTRY_COMPARE(theme.radius(), 6);
    }

    void translatorFollowsLanguageAndPlurals() {
        QTemporaryDir dir;
        write(dir.path() + "/language", "da\n");
        write(dir.path() + "/en.json", R"({"%n items": {"one": "%n item", "other": "%n items"}})");
        write(dir.path() + "/da.json", R"({"Explorer": "Udforsk", "%n items": {"one": "%n element", "other": "%n elementer"}})");

        Translator translator(dir.path() + "/language", dir.path());
        QCOMPARE(translator.language(), QString("da"));
        QCOMPARE(translator.translate("Main", "Explorer"), QString("Udforsk"));
        QCOMPARE(translator.translate("Main", "%n items", nullptr, 1), QString("%n element"));
        QCOMPARE(translator.translate("Main", "%n items", nullptr, 5), QString("%n elementer"));
    }

    void startupAutoLaysOutZeroPositionLibraryAcrossSubfolders() {
        QTemporaryDir dir;
        QDir(dir.path()).mkpath("videos/sub_a");
        QDir(dir.path()).mkpath("videos/sub_b");
        const QString dbPath = dir.filePath("unlaid_out.db");

        // Simulate an interrupted indexing run: 12 items across subfolders, all with valid
        // 1024-dim embeddings and 4D snake sections, but stuck at (0,0,0) with cluster_id = -1.
        {
            nebula::MediaStore store;
            QString err;
            QVERIFY(store.open(dbPath, err));

            constexpr int D = nebula::ClipstralEngine::kEmbedDim;
            std::mt19937 rng(99);
            std::normal_distribution<float> noise(0.0f, 0.04f);

            for (int i = 0; i < 12; ++i) {
                nebula::MediaItem it;
                const QString sub = (i < 4) ? "videos/sub_a" : (i < 8 ? "videos" : "videos/sub_b");
                it.folder = dir.filePath(sub);
                it.filename = QString("clip_%1.mp4").arg(i);
                it.path = it.folder + "/" + it.filename;
                it.mtime = 1700000000 + i;
                it.sizeBytes = 4096 + i;
                it.durationSec = 60.0;
                it.mediaType = "video";

                // 3 distinct semantic directions
                int grp = i / 4;
                std::vector<float> emb(D, 0.0f);
                emb[grp * 3] = 1.0f;
                double norm = 0.0;
                for (int d = 0; d < D; ++d) {
                    emb[d] += noise(rng);
                    norm += double(emb[d]) * double(emb[d]);
                }
                norm = std::sqrt(norm);
                for (float &v : emb)
                    v = float(v / norm);
                it.visualEmbed = emb;
                it.combinedEmbed = emb;
                // Deliberately left at (0,0,0), clusterId = -1

                for (int s = 0; s < 4; ++s) {
                    nebula::VideoSection sec;
                    sec.sectionIndex = s;
                    sec.startSec = s * 15.0;
                    sec.endSec = (s + 1) * 15.0;
                    sec.visualEmbed = emb;
                    sec.combinedEmbed = emb;
                    sec.semanticLabel = "Test";
                    it.sections.push_back(std::move(sec));
                }
                QVERIFY(store.upsertItem(it) > 0);
            }
        }

        // Opening Backend on that DB must automatically detect the (0,0,0) pile, derive the
        // common root (<tmp>/videos), compute non-zero 3D UMAP + GMM-AIC clusters + 4D snakes!
        FakeFilePicker picker;
        Backend backend(dbPath, dir.filePath("missing_model"), &picker);

        QCOMPARE(backend.rootDir(), QDir::cleanPath(dir.filePath("videos")));
        QCOMPARE(backend.itemCount(), 12);
        QVERIFY(!backend.clusters().empty());

        int nonZeroItems = 0;
        int nonZeroSections = 0;
        for (const auto &it : backend.items()) {
            if (std::fabs(it.posX) > 1e-4f || std::fabs(it.posY) > 1e-4f || std::fabs(it.posZ) > 1e-4f)
                ++nonZeroItems;
            QVERIFY(it.clusterId >= 0);
            for (const auto &sec : it.sections) {
                if (std::fabs(sec.posX) > 1e-4f || std::fabs(sec.posY) > 1e-4f || std::fabs(sec.posZ) > 1e-4f)
                    ++nonZeroSections;
            }
        }
        QCOMPARE(nonZeroItems, 12);
        QCOMPARE(nonZeroSections, 48);

        // Clearing cache wipes SQLite index & resets state so user can rebuild on a fresh folder
        backend.clearCache();
        QCOMPARE(backend.itemCount(), 0);
        QVERIFY(backend.rootDir().isEmpty());
        QVERIFY(backend.clusters().empty());

        // Reopening the same DB confirms persistence of the cleared state
        Backend reopened(dbPath, dir.filePath("missing_model"), &picker);
        QCOMPARE(reopened.itemCount(), 0);
        QVERIFY(reopened.rootDir().isEmpty());
    }

    void threeTierLabelerExtractsFineGrainedOfflineAndLlmLabels() {
        // Tier 2 taxonomy size & label sanitization checks
        QVERIFY(nebula::SemanticLabeler::fineGrainedTaxonomy().size() >= 200);
        QCOMPARE(nebula::SemanticLabeler::cleanLlmLabel("<think>Let me analyze...</think>\n\"Blender Geometry Nodes.\""),
                 QString("Blender Geometry Nodes"));
        QCOMPARE(nebula::SemanticLabeler::cleanLlmLabel("1. Title: Pacific Northwest Sasquatch!"),
                 QString("Pacific Northwest Sasquatch"));

        // Tier 1 c-TF-IDF distinctive keyphrase extraction across 3 topic clusters
        std::vector<nebula::MediaItem> items;
        auto addItem = [&](int id, int cid, const QString &fname, const QString &transcript) {
            nebula::MediaItem it;
            it.id = id;
            it.clusterId = cid;
            it.filename = fname;
            it.path = "/tmp/" + fname;
            it.folder = "/tmp";
            it.transcriptPreview = transcript;
            nebula::TranscriptChunk ch;
            ch.text = transcript;
            it.chunks.push_back(ch);
            items.push_back(std::move(it));
        };

        addItem(1, 0, "blender_geometry_nodes_trees.mp4", "Procedural geometry nodes instancing foliage in Blender shader editor.");
        addItem(2, 0, "blender_geometry_nodes_water.mp4", "Using geometry nodes simulation zones and Blender procedural meshes.");
        addItem(3, 1, "sasquatch_olympic_peninsula.mp4", "Eyewitness sasquatch tracks discovered near Olympic Peninsula creek.");
        addItem(4, 1, "bigfoot_thermal_expedition.mp4", "Thermal camera footage of sasquatch vocalizations in Olympic Peninsula woods.");
        addItem(5, 2, "sourdough_hydration_crumb.mp4", "High hydration sourdough starter levain bulk fermentation and Dutch oven bake.");
        addItem(6, 2, "artisan_sourdough_scoring.mp4", "Cold proofed sourdough boule scoring technique for open crumb fermentation.");

        auto phrases = nebula::SemanticLabeler::extractClusterKeyphrases(items, 8);
        QVERIFY(!phrases[0].isEmpty());
        QVERIFY(!phrases[1].isEmpty());
        QVERIFY(!phrases[2].isEmpty());
        QVERIFY(phrases[0].join(" ").contains("geometry") || phrases[0].join(" ").contains("blender"));
        QVERIFY(phrases[1].join(" ").contains("sasquatch") || phrases[1].join(" ").contains("peninsula"));
        QVERIFY(phrases[2].join(" ").contains("sourdough") || phrases[2].join(" ").contains("fermentation"));

        std::vector<nebula::ClusterInfo> clusters(3);
        for (int c = 0; c < 3; ++c) {
            clusters[c].clusterId = c;
            clusters[c].memberCount = 2;
        }
        nebula::SemanticLabeler offlineLabeler;
        auto offlineRes = offlineLabeler.labelClustersOffline(items, clusters);
        QCOMPARE(static_cast<int>(offlineRes.size()), 3);
        for (const auto &r : offlineRes) {
            QVERIFY(!r.label.startsWith("Cluster "));
            QVERIFY(r.label.size() >= 4);
        }

        // Tier 3 end-to-end mock OpenAI-compatible HTTP server (GET /v1/models + POST /v1/chat/completions)
        QTcpServer server;
        QVERIFY(server.listen(QHostAddress::LocalHost, 0));
        const quint16 port = server.serverPort();

        int chatCalls = 0;
        QObject::connect(&server, &QTcpServer::newConnection, &server, [&]() {
            while (QTcpSocket *sock = server.nextPendingConnection()) {
                QObject::connect(sock, &QTcpSocket::readyRead, sock, [sock, &chatCalls]() {
                    QByteArray req = sock->readAll();
                    QByteArray body;
                    int status = 200;
                    if (req.startsWith("GET /v1/models")) {
                        body = "{\"data\":[{\"id\":\"qwen2.5-vl-local\"}]}";
                    } else if (req.startsWith("POST /v1/chat/completions")) {
                        ++chatCalls;
                        if (req.contains("JSON array")) {
                            body = "{\"choices\":[{\"message\":{\"content\":\"[\\\"Blender Intro\\\",\\\"Node Setup\\\"]\"}}]}";
                        } else {
                            static const char *titles[] = {
                                "Blender Geometry Nodes",
                                "Olympic Peninsula Sasquatch",
                                "Artisan Sourdough Baking"
                            };
                            const char *t = titles[(chatCalls - 1) % 3];
                            body = QByteArray("{\"choices\":[{\"message\":{\"content\":\"<think>thinking</think>\\n")
                                   + t + "\"}}]}";
                        }
                    }
                    QByteArray resp = "HTTP/1.1 " + QByteArray::number(status) + " OK\r\n"
                                      "Content-Type: application/json\r\n"
                                      "Content-Length: " + QByteArray::number(body.size()) + "\r\n"
                                      "Connection: close\r\n\r\n" + body;
                    sock->write(resp);
                    sock->flush();
                    sock->disconnectFromHost();
                });
            }
        });

        nebula::LlmConfig cfg;
        cfg.enabled = true;
        cfg.endpoint = QString("http://127.0.0.1:%1/v1").arg(port);
        cfg.useVision = false;

        // Run blocking client calls in a worker thread while Qt event loop pumps the mock QTcpServer
        nebula::LlmTestResult testRes;
        std::vector<nebula::ClusterLabelResult> llmRes;
        std::vector<QString> secLabels;
        bool secOk = false;
        QString secErr;
        std::atomic<bool> done{false};
        std::atomic<bool> cancel{false};

        nebula::MediaItem snakeItem = items[0];
        nebula::VideoSection s0, s1;
        s0.sectionIndex = 0; s0.startSec = 0; s0.endSec = 10; s0.semanticLabel = "Code";
        s1.sectionIndex = 1; s1.startSec = 10; s1.endSec = 20; s1.semanticLabel = "3D";
        snakeItem.sections = {s0, s1};

        std::thread worker([&]() {
            testRes = nebula::SemanticLabeler::testLlmConnection(cfg);
            llmRes = offlineLabeler.labelClustersWithLlm(items, clusters, "combined", cfg, cancel);
            secOk = offlineLabeler.labelVideoSectionsWithLlm(snakeItem, cfg, secLabels, secErr, cancel);
            done.store(true);
        });
        while (!done.load()) {
            QCoreApplication::processEvents(QEventLoop::AllEvents, 10);
        }
        worker.join();

        QVERIFY2(testRes.ok, qPrintable(testRes.error));
        QCOMPARE(testRes.detectedModel, QString("qwen2.5-vl-local"));
        QCOMPARE(static_cast<int>(llmRes.size()), 3);
        QCOMPARE(llmRes[0].label, QString("Blender Geometry Nodes"));
        QCOMPARE(llmRes[0].source, QString("llm"));
        QCOMPARE(llmRes[1].label, QString("Olympic Peninsula Sasquatch"));
        QCOMPARE(llmRes[2].label, QString("Artisan Sourdough Baking"));
        QVERIFY2(secOk, qPrintable(secErr));
        QCOMPARE(static_cast<int>(secLabels.size()), 2);
        QCOMPARE(secLabels[0], QString("Blender Intro"));
        QCOMPARE(secLabels[1], QString("Node Setup"));
    }

    void customAxesProjectsMetadataAndRestoresUmap() {
        QTemporaryDir dir;
        const QString dbPath = dir.filePath("axes_test.db");
        {
            nebula::MediaStore store;
            QString err;
            QVERIFY(store.open(dbPath, err));
            constexpr int D = nebula::ClipstralEngine::kEmbedDim;
            for (int i = 0; i < 6; ++i) {
                nebula::MediaItem it;
                it.folder = dir.path();
                it.filename = QString("vid_%1.mp4").arg(i);
                it.path = dir.filePath(it.filename);
                it.mtime = 1700000000 + i * 86400;
                it.sizeBytes = (i + 1) * 10 * 1024 * 1024;
                it.durationSec = (i + 1) * 60.0; // 1m .. 6m
                it.width = 1920;
                it.height = 1080;
                it.mediaType = "video";
                it.visualEmbed.assign(D, 0.0f);
                it.visualEmbed[i % 3] = 1.0f;
                it.combinedEmbed = it.visualEmbed;
                // Increasing speech density with i
                it.transcriptPreview = QString("word ").repeated((i + 1) * 20);
                QVERIFY(store.upsertItem(it) > 0);
            }
        }

        FakeFilePicker picker;
        Backend backend(dbPath, dir.filePath("missing_model"), &picker);
        QCOMPARE(backend.itemCount(), 6);
        QCOMPARE(backend.projectionMode(), QString("umap"));
        const float umapX0 = backend.items()[0].posX;

        backend.applyCustomAxes("Length", "Talkiness", "Size");
        QCOMPARE(backend.projectionMode(), QString("axes"));
        // Longest video (index 5) must have strictly greater X than shortest video (index 0)
        QVERIFY(backend.items()[5].posX > backend.items()[0].posX);
        // Largest video (index 5) must have strictly greater Z than smallest video (index 0)
        QVERIFY(backend.items()[5].posZ > backend.items()[0].posZ);
        QCOMPARE(backend.axisMeta().value("xTitle").toString(), QString("Length"));

        // Switching back to UMAP restores original SQLite UMAP positions intact!
        backend.useUmapProjection();
        QCOMPARE(backend.projectionMode(), QString("umap"));
        QVERIFY(std::fabs(backend.items()[0].posX - umapX0) < 1e-4f);
    }

    void multiLibraryWorkspacesDuplicatesExportsAndPowerSearch() {
        QTemporaryDir dir;
        QDir(dir.path()).mkpath("lib_a");
        QDir(dir.path()).mkpath("lib_b");
        const QString dbPath = dir.filePath("workspaces.db");

        const QString fA1 = dir.filePath("lib_a/bigfoot_expedition.mp4");
        const QString fA2 = dir.filePath("lib_a/bigfoot_expedition_copy.mp4");
        const QString fA3 = dir.filePath("lib_a/bigfoot_podcast_ep1.mp4");
        const QString fB1 = dir.filePath("lib_b/sourdough_bake.mp4");
        write(fA1, "vidA1");
        write(fA2, "vidA2");
        write(fA3, "vidA3");
        write(fB1, "vidB1");

        {
            nebula::MediaStore store;
            QString err;
            QVERIFY(store.open(dbPath, err));
            constexpr int D = nebula::ClipstralEngine::kEmbedDim;

            auto makeItem = [&](const QString &p, int axis, const QString &transcript) {
                nebula::MediaItem it;
                QFileInfo fi(p);
                it.path = fi.absoluteFilePath();
                it.filename = fi.fileName();
                it.folder = fi.absolutePath();
                it.mtime = 1700000000;
                it.sizeBytes = 1024;
                it.durationSec = 90.0;
                it.mediaType = "video";
                it.visualEmbed.assign(D, 0.0f);
                it.visualEmbed[axis] = 1.0f;
                it.combinedEmbed = it.visualEmbed;
                it.transcriptPreview = transcript;
                nebula::TranscriptChunk ch;
                ch.startSec = 12.0;
                ch.endSec = 24.0;
                ch.text = transcript;
                it.chunks.push_back(ch);
                return it;
            };

            // fA1 and fA2 share identical visual/combined embedding -> near-duplicate!
            QVERIFY(store.upsertItem(makeItem(fA1, 0, "Tracking bigfoot footprints in dense fog")) > 0);
            QVERIFY(store.upsertItem(makeItem(fA2, 0, "Tracking bigfoot footprints in dense fog")) > 0);
            QVERIFY(store.upsertItem(makeItem(fA3, 1, "Bigfoot studio podcast interview discussion")) > 0);
            QVERIFY(store.upsertItem(makeItem(fB1, 2, "Artisan sourdough levain baking")) > 0);
            QVERIFY(store.registerLibrary(dir.filePath("lib_a")));
            QVERIFY(store.registerLibrary(dir.filePath("lib_b")));
        }

        FakeFilePicker picker;
        Backend backend(dbPath, dir.filePath("missing_model"), &picker);
        backend.openDirectory(dir.filePath("lib_a"), false);
        QCOMPARE(backend.itemCount(), 3);
        QCOMPARE(backend.libraries().size(), 2);

        // Near-duplicate detector finds (fA1, fA2) at 100% similarity
        backend.scanDuplicates(0.95);
        QCOMPARE(backend.duplicatePairs().size(), 1);
        QVERIFY(backend.duplicatePairs().first().toMap().value("similarity").toDouble() > 0.99);

        // Boolean negative search: `bigfoot -podcast` matches expedition clips, excludes podcast
        backend.setSearchQuery("bigfoot -podcast");
        QCOMPARE(backend.matchingCount(), 2);
        QCOMPARE(backend.searchMatches().size(), 2);

        // Reverse "Find Similar" search against item 0 matches item 0 & its duplicate item 1
        backend.findSimilarToMedia(0);
        QVERIFY(!backend.similarSourceLabel().isEmpty());
        QCOMPARE(backend.matchingCount(), 2);
        backend.clearSearch();

        // Cluster rename locks the custom label against future relabels
        QVERIFY(!backend.clusters().empty());
        int cid = backend.clusters().front().clusterId;
        backend.renameCluster(cid, "My Locked Sasquatch Vault");
        QCOMPARE(backend.clusters().front().label, QString("My Locked Sasquatch Vault"));
        QVERIFY(backend.clusters().front().locked);

        // Export .m3u playlist & zero-copy symlink folder
        QString err;
        const QString m3uPath = dir.filePath("out.m3u");
        QVERIFY(nebula::Organizer::exportPlaylistM3u(backend.items(), m3uPath, err));
        QFile mf(m3uPath);
        QVERIFY(mf.open(QIODevice::ReadOnly));
        QByteArray m3uData = mf.readAll();
        QVERIFY(m3uData.startsWith("#EXTM3U"));
        QVERIFY(m3uData.contains("bigfoot_expedition.mp4"));

        int symCount = 0;
        QVERIFY(nebula::Organizer::exportSymlinks(backend.items(), dir.filePath("symlinks"), "Bigfoot", symCount, err));
        QCOMPARE(symCount, 3);
        QVERIFY(QFileInfo(dir.filePath("symlinks/Bigfoot/bigfoot_expedition.mp4")).isSymLink());

        // Switching to lib_b keeps lib_a cached; removing lib_a leaves lib_b intact!
        backend.switchLibrary(dir.filePath("lib_b"));
        QCOMPARE(backend.itemCount(), 1);
        backend.removeLibrary(dir.filePath("lib_a"));
        QCOMPARE(backend.libraries().size(), 1);
        QCOMPARE(backend.itemCount(), 1);
    }

private:
    static void write(const QString &path, const QByteArray &contents) {
        QFile file(path);
        QVERIFY(file.open(QIODevice::WriteOnly));
        file.write(contents);
    }
};

QTEST_MAIN(NebulaTests)
#include "nebula_tests.moc"
