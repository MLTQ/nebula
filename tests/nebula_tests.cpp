#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QTemporaryDir>
#include <QtTest>

#include <cmath>
#include <random>

#include "backend.h"
#include "bpe_tokenizer.h"
#include "clipstral_cuda.h"
#include "indexer.h"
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

private:
    static void write(const QString &path, const QByteArray &contents) {
        QFile file(path);
        QVERIFY(file.open(QIODevice::WriteOnly));
        file.write(contents);
    }
};

QTEST_MAIN(NebulaTests)
#include "nebula_tests.moc"
