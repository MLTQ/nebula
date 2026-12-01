#include "labeler.h"

#include <QBuffer>
#include <QByteArray>
#include <QElapsedTimer>
#include <QFileInfo>
#include <QHash>
#include <QImage>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>
#include <QRegularExpression>
#include <QSet>
#include <QSslSocket>
#include <QTcpSocket>
#include <QUrl>

#include <algorithm>
#include <cmath>
#include <memory>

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

std::vector<float> normalizeVec(const std::vector<float> &v) {
    if (v.empty())
        return {};
    double sq = 0.0;
    for (float x : v)
        sq += double(x) * double(x);
    double inv = 1.0 / std::sqrt(std::max(sq, 1e-12));
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i)
        out[i] = static_cast<float>(v[i] * inv);
    return out;
}

const std::vector<float> *selectItemEmbed(const MediaItem &it, const QString &mode) {
    constexpr size_t D = ClipstralEngine::kEmbedDim;
    if (mode == "visual" && it.visualEmbed.size() == D)
        return &it.visualEmbed;
    if (mode == "transcript" && it.textEmbed.size() == D)
        return &it.textEmbed;
    if (it.combinedEmbed.size() == D)
        return &it.combinedEmbed;
    if (it.visualEmbed.size() == D)
        return &it.visualEmbed;
    return nullptr;
}

QString cleanFilenameText(const QString &filename) {
    QString base = QFileInfo(filename).completeBaseName();
    // Strip common trailing YouTube/media IDs like [dQw4w9WgXcQ] or (1080p)
    static const QRegularExpression bracketId(R"(\[[A-Za-z0-9_-]{6,15}\])");
    base.remove(bracketId);
    static const QRegularExpression resTag(R"(\b(1080p|720p|480p|2160p|4k|60fps|30fps|x264|x265|hevc|av1|h264|aac|mp4|mkv|webm|mov)\b)",
                                           QRegularExpression::CaseInsensitiveOption);
    base.remove(resTag);
    // Split camelCase boundaries slightly
    static const QRegularExpression camel(R"(([a-z])([A-Z]))");
    base.replace(camel, R"(\1 \2)");
    base.replace('_', ' ');
    base.replace('-', ' ');
    base.replace('.', ' ');
    static const QRegularExpression ws(R"(\s+)");
    base.replace(ws, " ");
    return base.trimmed();
}

const QSet<QString> &stopWords() {
    static const QSet<QString> words = {
        // Common English stopwords
        "the", "and", "for", "that", "this", "with", "you", "are", "was", "were", "have", "has", "had",
        "not", "but", "what", "all", "can", "when", "your", "there", "use", "each", "which", "she", "how",
        "their", "will", "other", "about", "out", "many", "then", "them", "these", "some", "her", "would",
        "make", "him", "into", "time", "look", "two", "more", "write", "see", "way", "could", "people",
        "than", "first", "been", "call", "who", "its", "now", "find", "long", "down", "day", "did", "get",
        "come", "made", "may", "part", "over", "new", "after", "back", "only", "very", "well", "also",
        "here", "just", "from", "they", "our", "his", "one", "where", "most", "much", "such", "even",
        "because", "through", "before", "should", "being", "while", "those", "both", "does", "done",
        "doing", "going", "went", "gone", "gets", "getting", "got", "take", "taking", "took", "taken",
        "give", "given", "gave", "put", "putting", "keep", "kept", "let", "lets", "say", "said", "says",
        "saying", "tell", "told", "ask", "asked", "seem", "seems", "try", "tried", "trying", "want",
        "wanted", "need", "needed", "feel", "felt", "become", "leave", "left", "mean", "means", "meant",
        "still", "around", "again", "every", "never", "always", "another", "same", "between", "under",
        "might", "must", "without", "within", "against", "during", "though", "although", "since", "until",
        "however", "still", "already", "almost", "enough", "often", "sometimes", "usually", "maybe",
        "perhaps", "probably", "definitely", "actually", "basically", "literally", "really", "pretty",
        "quite", "rather", "super", "totally", "completely", "simply", "especially", "actually",
        // Spoken podcast/video filler words
        "yeah", "yep", "nope", "okay", "alright", "right", "like", "know", "think", "thought", "thing",
        "things", "stuff", "kind", "sort", "gonna", "wanna", "gotta", "kinda", "sorta", "dont", "doesnt",
        "didnt", "cant", "wont", "isnt", "arent", "wasnt", "werent", "havent", "hasnt", "hadnt", "wouldnt",
        "couldnt", "shouldnt", "thats", "theres", "heres", "whats", "whos", "youre", "theyre", "were",
        "ive", "youve", "weve", "theyve", "ill", "youll", "well", "theyll", "hes", "shes", "lets",
        "guys", "folks", "everyone", "everybody", "somebody", "someone", "anyone", "anything", "something",
        "nothing", "everything", "today", "tonight", "yesterday", "tomorrow", "welcome", "hello", "hey",
        "thanks", "thank", "please", "sorry", "excuse", "wait", "listen", "watch", "watching", "video",
        "videos", "channel", "subscribe", "comment", "comments", "click", "link", "description", "episode",
        "clip", "clips", "full", "official", "hd", "raw", "final", "edit", "edited", "test", "sample",
        "untitled", "screen", "recording", "capture", "copy", "file", "files", "download", "downloaded",
        "little", "big", "great", "good", "bad", "best", "better", "nice", "cool", "awesome", "interesting",
        "different", "important", "whole", "entire", "start", "started", "starting", "end", "ending",
        "point", "actually", "honestly", "obviously", "basically", "essentially", "anyway", "anyways",
        "talking", "talk", "talked", "show", "showing", "shown", "work", "working", "worked", "using",
        "used", "makes", "making", "looks", "looking", "looked", "comes", "coming", "came", "goes",
        "know", "knowing", "knew", "seeing", "seen", "saw", "hear", "heard", "hearing", "find", "found",
        "check", "checked", "checking", "called", "name", "named", "number", "year", "years", "month",
        "months", "week", "weeks", "days", "hour", "hours", "minute", "minutes", "second", "seconds",
        "moment", "times", "place", "world", "life", "hand", "hands", "head", "side", "back", "front",
        "open", "close", "move", "moving", "turn", "turned", "change", "changed", "help", "play", "playing",
        "music", "applause", "laughter"
    };
    return words;
}

QByteArray decodeChunkedBody(const QByteArray &raw) {
    QByteArray out;
    int pos = 0;
    while (pos < raw.size()) {
        int crlf = raw.indexOf("\r\n", pos);
        if (crlf < 0)
            break;
        QByteArray sizeHex = raw.mid(pos, crlf - pos).trimmed();
        int semi = sizeHex.indexOf(';');
        if (semi >= 0)
            sizeHex = sizeHex.left(semi);
        bool ok = false;
        int chunkSize = sizeHex.toInt(&ok, 16);
        if (!ok || chunkSize <= 0)
            break;
        pos = crlf + 2;
        if (pos + chunkSize > raw.size()) {
            out.append(raw.mid(pos));
            break;
        }
        out.append(raw.mid(pos, chunkSize));
        pos += chunkSize + 2; // skip trailing \r\n
    }
    return out;
}

struct HttpResponse {
    bool transportOk = false;
    int statusCode = 0;
    QByteArray body;
    QString error;
};

// Lightweight synchronous HTTP/1.1 client over QTcpSocket/QSslSocket.
// Needs no QEventLoop, works safely from any std::thread, and honors cancelFlag every ~150 ms.
HttpResponse httpRequestJson(const QString &method,
                             const QString &fullUrl,
                             const QByteArray &jsonBody,
                             const QString &apiKey,
                             int timeoutMs,
                             std::atomic<bool> *cancelFlag = nullptr) {
    HttpResponse resp;
    QUrl url(fullUrl);
    if (!url.isValid() || url.host().isEmpty()) {
        resp.error = QString("Invalid LLM endpoint URL: %1").arg(fullUrl);
        return resp;
    }

    const bool useTls = (url.scheme().toLower() == "https");
    const int port = url.port(useTls ? 443 : 80);
    QString pathAndQuery = url.path();
    if (pathAndQuery.isEmpty())
        pathAndQuery = "/";
    if (url.hasQuery())
        pathAndQuery += "?" + url.query();

    std::unique_ptr<QTcpSocket> sock;
    if (useTls) {
        auto *ssl = new QSslSocket();
        sock.reset(ssl);
        ssl->connectToHostEncrypted(url.host(), static_cast<quint16>(port));
        QElapsedTimer ct;
        ct.start();
        while (!ssl->waitForEncrypted(150)) {
            if (cancelFlag && cancelFlag->load()) {
                resp.error = "Cancelled";
                return resp;
            }
            if (ssl->state() == QAbstractSocket::UnconnectedState || ct.elapsed() >= std::min(timeoutMs, 10000)) {
                resp.error = ssl->errorString().isEmpty() ? "TLS connection failed" : ssl->errorString();
                return resp;
            }
        }
    } else {
        sock = std::make_unique<QTcpSocket>();
        sock->connectToHost(url.host(), static_cast<quint16>(port));
        QElapsedTimer ct;
        ct.start();
        while (!sock->waitForConnected(150)) {
            if (cancelFlag && cancelFlag->load()) {
                resp.error = "Cancelled";
                return resp;
            }
            if (sock->state() == QAbstractSocket::UnconnectedState || ct.elapsed() >= std::min(timeoutMs, 8000)) {
                resp.error = sock->errorString().isEmpty() ? "Connection refused / timed out" : sock->errorString();
                return resp;
            }
        }
    }

    QString hostHeader = url.host();
    if ((useTls && port != 443) || (!useTls && port != 80))
        hostHeader += QString(":%1").arg(port);

    QByteArray req;
    req += method.toUtf8() + " " + pathAndQuery.toUtf8() + " HTTP/1.1\r\n";
    req += "Host: " + hostHeader.toUtf8() + "\r\n";
    req += "User-Agent: Nebula/0.3\r\n";
    req += "Accept: application/json\r\n";
    req += "Connection: close\r\n";
    if (!apiKey.trimmed().isEmpty())
        req += "Authorization: Bearer " + apiKey.trimmed().toUtf8() + "\r\n";
    if (!jsonBody.isEmpty()) {
        req += "Content-Type: application/json\r\n";
        req += "Content-Length: " + QByteArray::number(jsonBody.size()) + "\r\n";
    }
    req += "\r\n";
    req += jsonBody;

    qint64 written = 0;
    while (written < req.size()) {
        qint64 w = sock->write(req.constData() + written, req.size() - written);
        if (w < 0) {
            resp.error = sock->errorString();
            return resp;
        }
        written += w;
        if (!sock->waitForBytesWritten(5000)) {
            resp.error = "Timed out sending request to LLM server";
            return resp;
        }
    }

    QByteArray raw;
    QElapsedTimer rt;
    rt.start();
    int headerEnd = -1;
    int contentLength = -1;
    bool chunked = false;

    while (rt.elapsed() < timeoutMs) {
        if (cancelFlag && cancelFlag->load()) {
            sock->abort();
            resp.error = "Cancelled";
            return resp;
        }
        if (sock->bytesAvailable() > 0 || sock->waitForReadyRead(150)) {
            raw.append(sock->readAll());
            if (headerEnd < 0) {
                headerEnd = raw.indexOf("\r\n\r\n");
                if (headerEnd >= 0) {
                    const QByteArray hdr = raw.left(headerEnd);
                    const QList<QByteArray> lines = hdr.split('\n');
                    for (int i = 1; i < lines.size(); ++i) {
                        const QByteArray low = lines[i].trimmed().toLower();
                        if (low.startsWith("content-length:")) {
                            contentLength = low.mid(15).trimmed().toInt();
                        } else if (low.startsWith("transfer-encoding:") && low.contains("chunked")) {
                            chunked = true;
                        }
                    }
                }
            }
            if (headerEnd >= 0) {
                int bodyBytes = raw.size() - (headerEnd + 4);
                if (contentLength >= 0 && bodyBytes >= contentLength)
                    break;
                if (chunked && raw.endsWith("0\r\n\r\n"))
                    break;
            }
        } else if (sock->state() == QAbstractSocket::UnconnectedState) {
            raw.append(sock->readAll());
            break;
        }
    }

    sock->close();

    if (headerEnd < 0) {
        resp.error = raw.isEmpty() ? "Timed out waiting for LLM response" : "Malformed HTTP response from LLM server";
        return resp;
    }

    const QByteArray hdrBlock = raw.left(headerEnd);
    const int firstNl = hdrBlock.indexOf('\n');
    const QByteArray statusLine = (firstNl >= 0 ? hdrBlock.left(firstNl) : hdrBlock).trimmed();
    const QList<QByteArray> parts = statusLine.split(' ');
    if (parts.size() >= 2)
        resp.statusCode = parts[1].toInt();

    QByteArray body = raw.mid(headerEnd + 4);
    if (chunked)
        body = decodeChunkedBody(body);
    else if (contentLength >= 0 && body.size() > contentLength)
        body.truncate(contentLength);

    resp.body = std::move(body);
    resp.transportOk = (resp.statusCode > 0);
    if (!resp.transportOk)
        resp.error = "Empty HTTP status from LLM server";
    return resp;
}

QString normalizeBaseEndpoint(QString ep) {
    ep = ep.trimmed();
    while (ep.endsWith('/'))
        ep.chop(1);
    if (ep.endsWith("/chat/completions"))
        ep.chop(17);
    while (ep.endsWith('/'))
        ep.chop(1);
    if (!ep.isEmpty() && !ep.contains("://"))
        ep = "http://" + ep;
    return ep;
}

QByteArray resizeThumbnailForVlm(const QByteArray &jpg) {
    if (jpg.isEmpty())
        return {};
    QImage img;
    if (!img.loadFromData(jpg))
        return jpg;
    if (img.width() > 320)
        img = img.scaledToWidth(320, Qt::SmoothTransformation);
    QByteArray out;
    QBuffer buf(&out);
    buf.open(QIODevice::WriteOnly);
    img.save(&buf, "JPEG", 74);
    return out;
}

QString extractChatCompletionText(const QByteArray &body) {
    const QJsonObject root = QJsonDocument::fromJson(body).object();
    const QJsonArray choices = root.value("choices").toArray();
    if (choices.isEmpty())
        return {};
    const QJsonObject msg = choices.first().toObject().value("message").toObject();
    const QJsonValue contentVal = msg.value("content");
    if (contentVal.isString())
        return contentVal.toString();
    if (contentVal.isArray()) {
        QStringList parts;
        for (const auto &v : contentVal.toArray()) {
            if (v.isObject() && v.toObject().value("type").toString() == "text")
                parts.append(v.toObject().value("text").toString());
        }
        return parts.join(" ");
    }
    return {};
}

} // namespace

// ============================================================================
// Tier 2: ~220-Concept Fine-Grained Visual & Content Taxonomy
// ============================================================================

const QStringList &SemanticLabeler::fineGrainedTaxonomy() {
    static const QStringList concepts = {
        // Software, Dev & Screen Recordings
        "Terminal & Shell", "Code Editor & IDE", "Linux Desktop & Tiling WM", "Web Browser Demo",
        "3D Modeling & Blender", "CAD & 3D Engineering", "Video Editing Timeline", "Audio DAW & Mixing",
        "Photo Editing & Photoshop", "UI & Graphic Design", "Slide Presentation", "Spreadsheet & Charts",
        "Diagram & Flowchart", "Whiteboard Explanation", "Math & Equations", "AI & Neural Networks",
        "GPU & Systems Programming", "Game Engine Editor", "Mobile App Screen", "OS Setup & Config",
        "Data Visualization", "Map & GIS View", "Document & PDF Reading", "Command-Line Benchmark",

        // Animation, Film & Visual Arts
        "2D Hand-Drawn Animation", "Anime & Manga", "3D CGI Animation", "Stop-Motion & Claymation",
        "Pixel Art & Sprites", "Motion Graphics & Intro", "Comic & Illustration", "VFX & Compositing",
        "Sci-Fi Film Scene", "Fantasy & Medieval Scene", "Action & Chase Scene", "Horror & Suspense",
        "Drama & Dialogue Scene", "Comedy Skit & Parody", "Documentary Footage", "Archival & Vintage Film",
        "Film Breakdown & Review", "Movie Trailer", "Abstract Visuals & Shaders", "Time-Lapse Sequence",
        "Slow-Motion Footage", "Black & White Cinema", "Neon Cyberpunk Visuals", "Miniature & Diorama",

        // Gaming & Virtual Worlds
        "First-Person Shooter", "Action RPG & Fantasy Game", "Open-World Adventure", "Racing Simulator",
        "Flight & Space Simulator", "Strategy & City Builder", "Platformer & Indie Game", "Fighting Game",
        "Survival & Crafting Game", "Retro Console Game", "VR Gameplay", "Speedrun & Challenge",
        "Esports Tournament", "Tabletop & Board Games", "Chess & Puzzles", "Minecraft & Voxel Building",

        // People, Podcasts, Talk & Education
        "Studio Podcast", "Two-Person Interview", "Panel & Roundtable", "Webcam Talking Head",
        "Video Essay", "Stage Keynote & Speech", "University Lecture", "Classroom Tutorial",
        "Street Interview", "Reaction & Commentary", "News Broadcast", "Debate & Discussion",
        "Live Stream & Chat", "Stand-Up Comedy", "Storytelling & Narration", "Book & Media Review",
        "Daily Vlog", "Travel Vlog", "Behind the Scenes", "Q&A Session", "Product Unboxing",
        "Tech Hardware Review", "Phone & Laptop Review", "Audio & Headphones Review",

        // Outdoors, Nature & Landscapes
        "Dense Forest & Woods", "Pine Forest & Fog", "Mountain Peaks & Ridges", "Hiking Trail",
        "Ocean Waves & Coast", "Tropical Beach", "Underwater & Coral Reef", "River & Waterfall",
        "Lake & Reflection", "Desert & Canyon", "Snow & Winter Mountains", "Autumn Foliage",
        "Sunset & Golden Hour", "Sunrise & Mist", "Night Sky & Milky Way", "Aurora & Northern Lights",
        "Storm & Lightning", "Drone Aerial Landscape", "Camping & Campfire", "Bushcraft & Survival",
        "National Park Scenery", "Volcano & Lava", "Cave & Underground", "Glacier & Ice",

        // Animals & Wildlife
        "Wild Mammals & Deer", "Bears & Predators", "Birds & Raptors", "Marine Life & Whales",
        "Insects & Macro Nature", "Reptiles & Amphibians", "Dogs & Puppies", "Cats & Kittens",
        "Horses & Farm Animals", "Aquarium & Fish", "Zoo & Safari", "Trail Camera Footage",

        // Cities, Architecture & Travel
        "City Skyline", "Downtown Street Walk", "Night City & Neon Signs", "Subway & Train Ride",
        "Airport & Aviation Travel", "Historic Architecture", "Modern Interior Design", "Cozy Room & Desk Setup",
        "European Old Town", "Tokyo & Japan Streets", "Road Trip & Highway", "Dashcam Driving",
        "Bridge & Infrastructure", "Abandoned Building & Urbex", "Museum & Gallery", "Theme Park & Rides",

        // Food, Cooking & Drink
        "Home Cooking & Prep", "Chef & Restaurant Kitchen", "Baking & Sourdough", "Pastry & Desserts",
        "BBQ & Grilling", "Pizza & Italian Food", "Ramen & Asian Cuisine", "Street Food Market",
        "Coffee & Espresso", "Tea & Brewing", "Cocktails & Bartending", "Food Tasting & Review",
        "Recipe Overhead Shot", "Fermentation & Pickling", "Farming & Harvest", "Gardening & Plants",

        // Crafts, Maker & Workshop
        "Woodworking & Carpentry", "Metalworking & Welding", "Blacksmithing & Forging", "3D Printing & Fabrication",
        "Electronics & Soldering", "PC Building & Watercooling", "Mechanical Keyboards", "Car Repair & Mechanic",
        "Home Renovation & DIY", "Painting & Fine Art", "Sketching & Drawing", "Sculpture & Pottery",
        "Sewing & Leathercraft", "Watchmaking & Precision", "Restoration & Polishing", "Model Building & RC",

        // Sports, Fitness & Action
        "Weightlifting & Gym", "Running & Track", "Cycling & Mountain Bike", "Swimming & Pool",
        "Martial Arts & MMA", "Boxing & Sparring", "Basketball & Court", "Soccer & Football",
        "Baseball & Stadium", "Tennis & Racket Sports", "Golf & Course", "Skateboarding",
        "Snowboarding & Skiing", "Surfing & Waves", "Rock Climbing & Bouldering", "Kayaking & Sailing",
        "Yoga & Stretching", "Parkour & Stunts", "Motorsports & F1", "Drifting & Street Cars",

        // Vehicles, Aviation & Space
        "Sports Car & Supercar", "Off-Road & 4x4 Truck", "Classic Vintage Car", "Motorcycle & Riding",
        "Commercial & Fighter Jet", "Helicopter & Rotorcraft", "FPV Drone Flight", "Boats & Yachts",
        "Trains & Locomotives", "Heavy Machinery & Cranes", "Rocket Launch & Spaceflight",
        "Space Station & Orbit", "Deep Space & Telescopes", "Mars & Planetary Science",

        // Science, History & Culture
        "Physics & Lab Experiment", "Chemistry & Reactions", "Biology & Microscopy", "Robotics & Humanoids",
        "Laser & Optics Lab", "High Voltage & Tesla Coil", "Engineering Breakdown", "Ancient History & Ruins",
        "Archaeology & Fossils", "Military History & Armor", "World War Footage", "Geopolitics & Maps",
        "Economics & Finance", "Stock Charts & Trading", "Philosophy & Psychology", "True Crime & Investigation",

        // Music & Performance
        "Live Concert & Stage", "Rock & Metal Band", "Acoustic Guitar", "Electric Guitar Solo",
        "Piano & Keyboard", "Drums & Percussion", "Orchestra & Classical", "Electronic & Modular Synth",
        "DJ Set & Club", "Hip-Hop & Rap", "Vocal & Singing", "Music Video",
        "Dance & Choreography", "Theater & Musical", "Street Musician", "Studio Recording Session",

        // Paranormal, Cryptids & Mystery
        "Bigfoot & Sasquatch", "Cryptids & Folklore", "UFO & Aerial Phenomena", "Paranormal Investigation",
        "Conspiracy & Mystery", "Urban Legends", "Deep Sea Mysteries", "Lost Civilizations",

        // Photography & Media Production
        "Camera & Lens Review", "Film Photography & Darkroom", "Lighting & Studio Setup",
        "Color Grading Breakdown", "Cinematography Reel", "Macro Photography"
    };
    return concepts;
}

SemanticLabeler::SemanticLabeler(ClipstralEngine *engine, BpeTokenizer *tokenizer, MediaStore *store)
    : m_engine(engine), m_tokenizer(tokenizer), m_store(store) {}

void SemanticLabeler::ensureTaxonomyLoaded() {
    if (!m_taxonomy.empty())
        return;

    const auto &vocab = fineGrainedTaxonomy();
    QHash<QString, std::vector<float>> cached;
    if (m_store && m_store->isOpen())
        cached = m_store->loadConceptEmbeddings();

    const bool canEncode = (m_engine && m_engine->isLoaded() && m_tokenizer && m_tokenizer->isLoaded());
    std::vector<std::pair<QString, std::vector<float>>> newlyEncoded;

    m_taxonomy.reserve(vocab.size());
    for (const QString &label : vocab) {
        auto it = cached.constFind(label);
        if (it != cached.constEnd() && it.value().size() == ClipstralEngine::kEmbedDim) {
            m_taxonomy.push_back({label, it.value()});
        } else if (canEncode) {
            auto emb = m_engine->encodeText(m_tokenizer->encode(label));
            if (emb.size() == ClipstralEngine::kEmbedDim) {
                newlyEncoded.emplace_back(label, emb);
                m_taxonomy.push_back({label, std::move(emb)});
            }
        }
    }

    if (!newlyEncoded.empty() && m_store && m_store->isOpen()) {
        m_store->saveConceptEmbeddings(newlyEncoded);
    }
}

std::pair<QString, float> SemanticLabeler::bestVisualConcept(const std::vector<float> &embed) const {
    if (m_taxonomy.empty() || embed.size() != ClipstralEngine::kEmbedDim)
        return {QStringLiteral("Scene"), 0.0f};
    int bestIdx = 0;
    float bestSim = -2.0f;
    for (int i = 0; i < static_cast<int>(m_taxonomy.size()); ++i) {
        float s = dotVec(embed, m_taxonomy[i].embed);
        if (s > bestSim) {
            bestSim = s;
            bestIdx = i;
        }
    }
    return {m_taxonomy[bestIdx].label, std::max(0.0f, bestSim)};
}

std::vector<std::pair<QString, float>> SemanticLabeler::topVisualConcepts(const std::vector<float> &embed,
                                                                          int topK) const {
    std::vector<std::pair<QString, float>> scored;
    if (m_taxonomy.empty() || embed.size() != ClipstralEngine::kEmbedDim || topK <= 0)
        return scored;
    scored.reserve(m_taxonomy.size());
    for (const auto &c : m_taxonomy)
        scored.emplace_back(c.label, std::max(0.0f, dotVec(embed, c.embed)));
    int k = std::min(topK, static_cast<int>(scored.size()));
    std::partial_sort(scored.begin(), scored.begin() + k, scored.end(),
                      [](const auto &a, const auto &b) { return a.second > b.second; });
    scored.resize(k);
    return scored;
}

// ============================================================================
// Tier 1: Pure-C++ c-TF-IDF Keyphrase Extraction + Clipstral Reranking
// ============================================================================

QStringList SemanticLabeler::tokenizeWords(const QString &text) {
    static const QRegularExpression wordRx(R"([A-Za-z][A-Za-z0-9']{2,})");
    const auto &stops = stopWords();
    QStringList out;
    auto it = wordRx.globalMatch(text);
    while (it.hasNext()) {
        QString w = it.next().captured(0).toLower();
        w.remove('\'');
        if (w.size() < 3 || w.size() > 24)
            continue;
        if (stops.contains(w))
            continue;
        // Skip hex-like / random hash tokens with digits mixed awkwardly
        int digits = 0;
        for (QChar ch : w)
            if (ch.isDigit()) ++digits;
        if (digits >= 3 && digits > w.size() / 2)
            continue;
        out.append(w);
    }
    return out;
}

QString SemanticLabeler::titleCasePhrase(const QString &phrase) {
    static const QSet<QString> upperAcronyms = {
        "ai", "gpu", "cpu", "cuda", "fp8", "bf16", "llm", "vlm", "api", "ui", "ux",
        "3d", "2d", "vr", "ar", "fpv", "fps", "rpg", "mma", "ufo", "diy", "cad",
        "daw", "vfx", "cgi", "css", "html", "sql", "ssh", "usb", "led", "pcb", "rc",
        "os", "wm", "ide", "cli", "sdk", "ml", "dl", "nlp", "snes", "nes", "ps5", "pc"
    };
    const QStringList words = phrase.split(' ', Qt::SkipEmptyParts);
    QStringList out;
    out.reserve(words.size());
    for (QString w : words) {
        if (upperAcronyms.contains(w.toLower())) {
            out.append(w.toUpper());
        } else if (!w.isEmpty()) {
            w[0] = w[0].toUpper();
            out.append(w);
        }
    }
    return out.join(' ');
}

QHash<int, QStringList> SemanticLabeler::extractClusterKeyphrases(const std::vector<MediaItem> &items,
                                                                  int topPerCluster) {
    QHash<int, QHash<QString, double>> tfPerCluster;
    QHash<int, QHash<QString, int>> docFreqPerCluster;
    QHash<QString, double> totalTf;
    QHash<int, double> totalTokensPerCluster;
    QHash<int, int> clusterItemCount;

    for (const auto &it : items) {
        if (it.clusterId < 0)
            continue;
        const int cid = it.clusterId;
        clusterItemCount[cid] += 1;

        QSet<QString> seenInThisVideo;
        auto ingestTokens = [&](const QStringList &toks, double weight) {
            auto &tf = tfPerCluster[cid];
            auto &df = docFreqPerCluster[cid];
            for (int i = 0; i < toks.size(); ++i) {
                const QString &w1 = toks[i];
                tf[w1] += weight;
                totalTf[w1] += weight;
                totalTokensPerCluster[cid] += weight;
                if (!seenInThisVideo.contains(w1)) {
                    seenInThisVideo.insert(w1);
                    df[w1] += 1;
                }
                if (i + 1 < toks.size() && toks[i + 1] != w1) {
                    const QString bg = w1 + " " + toks[i + 1];
                    const double bgW = weight * 1.45;
                    tf[bg] += bgW;
                    totalTf[bg] += bgW;
                    if (!seenInThisVideo.contains(bg)) {
                        seenInThisVideo.insert(bg);
                        df[bg] += 1;
                    }
                    if (i + 2 < toks.size() && toks[i + 2] != toks[i + 1] && toks[i + 2] != w1) {
                        const QString tg = bg + " " + toks[i + 2];
                        const double tgW = weight * 1.55;
                        tf[tg] += tgW;
                        totalTf[tg] += tgW;
                        if (!seenInThisVideo.contains(tg)) {
                            seenInThisVideo.insert(tg);
                            df[tg] += 1;
                        }
                    }
                }
            }
        };

        // Cleaned filename carries dense topic signal (weighted 2.5x)
        const QString titleClean = cleanFilenameText(it.filename);
        if (!titleClean.isEmpty())
            ingestTokens(tokenizeWords(titleClean), 2.5);

        // Whisper transcript chunks (full spoken content!)
        if (!it.chunks.empty()) {
            for (const auto &ch : it.chunks)
                ingestTokens(tokenizeWords(ch.text), 1.0);
        } else if (!it.transcriptPreview.isEmpty()) {
            ingestTokens(tokenizeWords(it.transcriptPreview), 1.0);
        }
    }

    double sumTokens = 0.0;
    for (auto it = totalTokensPerCluster.constBegin(); it != totalTokensPerCluster.constEnd(); ++it)
        sumTokens += it.value();
    const double avgTokens = totalTokensPerCluster.isEmpty()
        ? 1.0
        : std::max(1.0, sumTokens / double(totalTokensPerCluster.size()));

    QHash<int, QStringList> result;
    for (auto cit = tfPerCluster.constBegin(); cit != tfPerCluster.constEnd(); ++cit) {
        const int cid = cit.key();
        const auto &tfMap = cit.value();
        const auto &dfMap = docFreqPerCluster[cid];
        const int nVideos = std::max(1, clusterItemCount.value(cid, 1));

        std::vector<std::pair<double, QString>> scored;
        scored.reserve(tfMap.size());

        for (auto tit = tfMap.constBegin(); tit != tfMap.constEnd(); ++tit) {
            const QString &term = tit.key();
            const double tf = tit.value();
            const int df = dfMap.value(term, 1);

            // Require at least 2 occurrences (or presence in >=2 videos) to suppress one-off noise
            if (tf < 2.0 && df < 2 && nVideos > 1)
                continue;

            const double globalTf = std::max(tf, totalTf.value(term, tf));
            // Classic BERTopic c-TF-IDF with cluster-purity & multi-video coverage multipliers
            const double idf = std::log(1.0 + avgTokens / globalTf);
            const double purity = tf / globalTf; // 1.0 when term is unique to this cluster
            const double coverage = (nVideos >= 2) ? (1.0 + 0.45 * std::min(df, nVideos) / double(nVideos)) : 1.0;
            const bool isPhrase = term.contains(' ');
            const double phraseBonus = isPhrase ? 1.25 : 1.0;

            double score = std::log1p(tf) * idf * (0.45 + 0.55 * purity) * coverage * phraseBonus;
            scored.emplace_back(score, term);
        }

        std::sort(scored.begin(), scored.end(),
                  [](const auto &a, const auto &b) { return a.first > b.first; });

        // Deduplicate subsumed terms (don't keep "bigfoot" right after "bigfoot sighting" if redundant)
        QStringList chosen;
        for (const auto &kv : scored) {
            if (chosen.size() >= topPerCluster)
                break;
            bool redundant = false;
            for (const QString &prev : chosen) {
                if (prev.contains(kv.second) || kv.second.contains(prev)) {
                    // Keep a longer phrase if it adds meaningful words, skip exact substring unigram
                    if (!kv.second.contains(' ') && prev.contains(kv.second)) {
                        redundant = true;
                        break;
                    }
                }
            }
            if (!redundant)
                chosen.append(kv.second);
        }
        result.insert(cid, chosen);
    }
    return result;
}

std::vector<ClusterLabelResult> SemanticLabeler::labelClustersOffline(
    const std::vector<MediaItem> &items,
    const std::vector<ClusterInfo> &clusters,
    const QString &embeddingMode) {

    ensureTaxonomyLoaded();

    constexpr int D = ClipstralEngine::kEmbedDim;
    QHash<int, std::vector<float>> centroids;
    for (const auto &it : items) {
        if (it.clusterId < 0)
            continue;
        const auto *emb = selectItemEmbed(it, embeddingMode);
        if (!emb)
            continue;
        auto &acc = centroids[it.clusterId];
        if (acc.empty())
            acc.assign(D, 0.0f);
        for (int d = 0; d < D; ++d)
            acc[d] += (*emb)[d];
    }
    for (auto it = centroids.begin(); it != centroids.end(); ++it)
        it.value() = normalizeVec(it.value());

    const QHash<int, QStringList> keyphrasesByCluster = extractClusterKeyphrases(items, 16);
    const bool canEncodeText = (m_engine && m_engine->isLoaded() && m_tokenizer && m_tokenizer->isLoaded());

    std::vector<ClusterLabelResult> results;
    results.reserve(clusters.size());
    QSet<QString> usedLabels;

    for (const auto &ci : clusters) {
        ClusterLabelResult r;
        r.clusterId = ci.clusterId;
        const QStringList phrases = keyphrasesByCluster.value(ci.clusterId);
        r.keyphrases = phrases.mid(0, 8);

        const auto centIt = centroids.constFind(ci.clusterId);
        const bool hasCent = (centIt != centroids.constEnd() && centIt.value().size() == D);

        // Tier 2 top visual concepts for this cluster centroid
        std::vector<std::pair<QString, float>> topVis;
        if (hasCent && !m_taxonomy.empty())
            topVis = topVisualConcepts(centIt.value(), 4);

        // Tier 1: Rerank c-TF-IDF keyphrases with Clipstral's text tower against the cluster centroid
        QString bestPhrase;
        float bestPhraseScore = -1.0f;
        if (!phrases.isEmpty() && canEncodeText && hasCent) {
            const int limit = std::min<int>(phrases.size(), 14);
            for (int i = 0; i < limit; ++i) {
                const QString cand = titleCasePhrase(phrases[i]);
                auto emb = m_engine->encodeText(m_tokenizer->encode(cand));
                if (emb.size() != D)
                    continue;
                float sim = dotVec(emb, centIt.value());
                // Slight rank bonus for top c-TF-IDF specificity + multi-word phrase richness
                float rankBonus = 0.05f * (1.0f - float(i) / float(limit));
                float multiWordBonus = cand.contains(' ') ? 0.025f : 0.0f;
                float total = sim + rankBonus + multiWordBonus;
                if (total > bestPhraseScore) {
                    bestPhraseScore = total;
                    bestPhrase = cand;
                }
            }
        } else if (!phrases.isEmpty()) {
            bestPhrase = titleCasePhrase(phrases.first());
            bestPhraseScore = 0.22f;
        }

        const QString bestVisLabel = topVis.empty() ? QString() : topVis.front().first;
        const float bestVisScore = topVis.empty() ? 0.0f : topVis.front().second;

        // Combine Tier 1 + Tier 2 intelligently without distorting clusters into wrong buckets
        QString finalLabel;
        if (!bestPhrase.isEmpty() && bestPhraseScore >= std::max(0.21f, bestVisScore - 0.04f)) {
            finalLabel = bestPhrase;
            r.source = QStringLiteral("ctfidf");
        } else if (!bestVisLabel.isEmpty() && bestVisScore >= 0.14f) {
            finalLabel = bestVisLabel;
            r.source = QStringLiteral("taxonomy");
            // Enrich or disambiguate with top distinctive keyword when helpful
            if (!bestPhrase.isEmpty() && !bestVisLabel.toLower().contains(bestPhrase.toLower())) {
                if (usedLabels.contains(finalLabel) || bestPhraseScore >= 0.17f) {
                    // Keep short and punchy: e.g. "Anime · Mecha"
                    const QString shortVis = bestVisLabel.section(" & ", 0, 0);
                    finalLabel = shortVis + QStringLiteral(" · ") + bestPhrase;
                    r.source = QStringLiteral("ctfidf");
                }
            }
        } else if (!bestPhrase.isEmpty()) {
            finalLabel = bestPhrase;
            r.source = QStringLiteral("ctfidf");
        } else {
            finalLabel = QString("Cluster %1").arg(ci.clusterId + 1);
            r.source = QStringLiteral("fallback");
        }

        // If still colliding with an already-used label, try second visual concept or distinctive phrase
        if (usedLabels.contains(finalLabel)) {
            bool disambiguated = false;
            for (const QString &p : phrases) {
                const QString tc = titleCasePhrase(p);
                const QString cand = finalLabel.section(" · ", 0, 0) + QStringLiteral(" · ") + tc;
                if (!usedLabels.contains(cand)) {
                    finalLabel = cand;
                    disambiguated = true;
                    break;
                }
            }
            if (!disambiguated && topVis.size() >= 2 && topVis[1].second >= bestVisScore - 0.03f) {
                if (!usedLabels.contains(topVis[1].first)) {
                    finalLabel = topVis[1].first;
                    disambiguated = true;
                }
            }
            if (!disambiguated)
                finalLabel = QString("%1 (%2)").arg(finalLabel).arg(ci.clusterId + 1);
        }

        usedLabels.insert(finalLabel);
        r.label = finalLabel;
        results.push_back(std::move(r));
    }

    return results;
}

std::pair<QString, float> SemanticLabeler::labelSectionOffline(const VideoSection &sec,
                                                               const std::vector<float> &secEmbed) const {
    auto [visLbl, visScore] = bestVisualConcept(secEmbed);
    if (!sec.snippet.trimmed().isEmpty()) {
        const QStringList toks = tokenizeWords(sec.snippet);
        if (!toks.isEmpty()) {
            // Pick the longest/most specific non-stopword bigram or unigram in this section's speech
            QString bestTok = toks.first();
            for (const QString &t : toks) {
                if (t.size() > bestTok.size())
                    bestTok = t;
            }
            const QString kw = titleCasePhrase(bestTok);
            if (!kw.isEmpty() && !visLbl.toLower().contains(kw.toLower())) {
                const QString shortVis = visLbl.section(" & ", 0, 0);
                return {shortVis + QStringLiteral(" · ") + kw, visScore};
            }
        }
    }
    return {visLbl, visScore};
}

// ============================================================================
// Tier 3: Local OpenAI-Compatible LLM / VLM Cluster & Section Labeling
// ============================================================================

QString SemanticLabeler::cleanLlmLabel(const QString &raw) {
    QString s = raw;
    // Strip reasoning tags emitted by thinking models (Qwen3, DeepSeek-R1, etc.)
    static const QRegularExpression thinkRx(R"(<think>[\s\S]*?</think>)", QRegularExpression::CaseInsensitiveOption);
    s.remove(thinkRx);
    // If an unclosed <think> tag remains, drop everything from <think> onward
    int openThink = s.indexOf("<think>", 0, Qt::CaseInsensitive);
    if (openThink >= 0)
        s = s.left(openThink);

    // Strip markdown code fences
    static const QRegularExpression fenceRx(R"(```[a-zA-Z]*\s*([\s\S]*?)```)");
    auto fm = fenceRx.match(s);
    if (fm.hasMatch())
        s = fm.captured(1);

    // Take first non-empty line
    const QStringList lines = s.split('\n', Qt::SkipEmptyParts);
    QString picked;
    for (QString line : lines) {
        line = line.trimmed();
        if (line.isEmpty())
            continue;
        // Strip leading bullets, numbering, and/or "Title:" prefixes (may appear stacked like "1. Title: ...")
        static const QRegularExpression leadRx(R"(^(?:(?:[-*•]+|\d+[.)]|(?:title|label|name|folder)\s*:)\s*)+)",
                                               QRegularExpression::CaseInsensitiveOption);
        line.remove(leadRx);
        line.remove('"');
        line.remove('\'');
        line.remove('`');
        line.remove('*');
        line = line.trimmed();
        if (!line.isEmpty()) {
            picked = line;
            break;
        }
    }

    // Remove trailing punctuation
    while (!picked.isEmpty() && QString(".,;:!?").contains(picked.back()))
        picked.chop(1);

    // Clamp overly long responses to <= 6 words / 44 chars
    QStringList words = picked.split(QRegularExpression(R"(\s+)"), Qt::SkipEmptyParts);
    if (words.size() > 6)
        words = words.mid(0, 6);
    picked = words.join(' ').trimmed();
    if (picked.size() > 44)
        picked = picked.left(44).trimmed();
    return picked;
}

LlmTestResult SemanticLabeler::testLlmConnection(const LlmConfig &cfg) {
    LlmTestResult out;
    const QString base = normalizeBaseEndpoint(cfg.endpoint);
    if (base.isEmpty()) {
        out.error = QStringLiteral("Enter an OpenAI-compatible endpoint URL (e.g. http://127.0.0.1:8080/v1)");
        return out;
    }

    QElapsedTimer timer;
    timer.start();
    auto resp = httpRequestJson("GET", base + "/models", {}, cfg.apiKey, std::min(cfg.timeoutMs, 8000));
    out.latencyMs = double(timer.elapsed());

    if (!resp.transportOk) {
        out.error = resp.error;
        return out;
    }
    if (resp.statusCode >= 400) {
        out.error = QString("HTTP %1: %2").arg(resp.statusCode).arg(QString::fromUtf8(resp.body.left(180)));
        return out;
    }

    const QJsonObject root = QJsonDocument::fromJson(resp.body).object();
    const QJsonArray data = root.value("data").toArray();
    for (const auto &v : data) {
        const QString id = v.toObject().value("id").toString().trimmed();
        if (!id.isEmpty())
            out.availableModels.append(id);
    }
    // Also support Ollama-style /api/tags fallback shape if "models" array is present
    if (out.availableModels.isEmpty()) {
        for (const auto &v : root.value("models").toArray()) {
            const QString id = v.toObject().value("name").toString().trimmed();
            if (!id.isEmpty())
                out.availableModels.append(id);
        }
    }

    out.ok = true;
    out.detectedModel = !cfg.model.trimmed().isEmpty()
        ? cfg.model.trimmed()
        : (out.availableModels.isEmpty() ? QStringLiteral("default") : out.availableModels.first());
    return out;
}

std::vector<ClusterLabelResult> SemanticLabeler::labelClustersWithLlm(
    const std::vector<MediaItem> &items,
    const std::vector<ClusterInfo> &clusters,
    const QString &embeddingMode,
    const LlmConfig &cfg,
    std::atomic<bool> &cancelFlag,
    const std::function<void(int done, int total, const ClusterLabelResult &latest)> &onClusterLabeled) {

    // Always start with Tier 1 + Tier 2 offline labels so we have rich keywords, visual tags,
    // and an instant high-quality fallback for any cluster if the LLM is unavailable or cancelled.
    auto results = labelClustersOffline(items, clusters, embeddingMode);
    if (!cfg.enabled || clusters.empty() || cancelFlag.load())
        return results;

    const QString base = normalizeBaseEndpoint(cfg.endpoint);
    if (base.isEmpty())
        return results;

    // Resolve model ID once via GET /models if user left Model blank
    QString modelId = cfg.model.trimmed();
    if (modelId.isEmpty()) {
        auto probe = testLlmConnection(cfg);
        if (!probe.ok)
            return results;
        modelId = probe.detectedModel;
    }

    constexpr int D = ClipstralEngine::kEmbedDim;

    // Compute per-cluster centroids so we pick the MOST representative videos (closest to center)
    QHash<int, std::vector<float>> centroids;
    QHash<int, std::vector<const MediaItem *>> membersByCluster;
    for (const auto &it : items) {
        if (it.clusterId < 0)
            continue;
        membersByCluster[it.clusterId].push_back(&it);
        const auto *emb = selectItemEmbed(it, embeddingMode);
        if (!emb)
            continue;
        auto &acc = centroids[it.clusterId];
        if (acc.empty())
            acc.assign(D, 0.0f);
        for (int d = 0; d < D; ++d)
            acc[d] += (*emb)[d];
    }
    for (auto it = centroids.begin(); it != centroids.end(); ++it)
        it.value() = normalizeVec(it.value());

    bool visionWorks = cfg.useVision;
    QStringList assignedTitles;
    const int total = static_cast<int>(results.size());

    for (int idx = 0; idx < total; ++idx) {
        if (cancelFlag.load())
            break;

        auto &res = results[idx];
        auto members = membersByCluster.value(res.clusterId);
        if (members.empty())
            continue;

        const auto cent = centroids.value(res.clusterId);
        if (cent.size() == D) {
            std::sort(members.begin(), members.end(), [&](const MediaItem *a, const MediaItem *b) {
                const auto *ea = selectItemEmbed(*a, embeddingMode);
                const auto *eb = selectItemEmbed(*b, embeddingMode);
                float sa = ea ? dotVec(*ea, cent) : -1.0f;
                float sb = eb ? dotVec(*eb, cent) : -1.0f;
                return sa > sb;
            });
        }

        // Gather rich, compact evidence for this cluster
        QStringList filenames;
        QStringList transcripts;
        QList<QByteArray> thumbs;
        const int maxExamples = std::min<int>(static_cast<int>(members.size()), 6);
        for (int m = 0; m < maxExamples; ++m) {
            const MediaItem *it = members[m];
            filenames.append(cleanFilenameText(it->filename));

            QString excerpt;
            if (!it->transcriptPreview.trimmed().isEmpty()) {
                excerpt = it->transcriptPreview.trimmed().left(160);
            } else if (!it->chunks.empty()) {
                excerpt = it->chunks.front().text.trimmed().left(160);
            }
            if (!excerpt.isEmpty() && transcripts.size() < 4)
                transcripts.append(excerpt);

            if (visionWorks && thumbs.size() < 3 && !it->thumbnailJpg.isEmpty()) {
                QByteArray smallJpg = resizeThumbnailForVlm(it->thumbnailJpg);
                if (!smallJpg.isEmpty())
                    thumbs.append(smallJpg);
            }
        }

        QStringList visHints;
        if (cent.size() == D && !m_taxonomy.empty()) {
            for (const auto &v : topVisualConcepts(cent, 3))
                visHints.append(v.first);
        }

        QString userPrompt;
        userPrompt += QString("Name this cluster of %1 local videos with a SPECIFIC, fine-grained 2-4 word folder title.\n").arg(members.size());
        userPrompt += "Avoid vague generic buckets like 'Movies & Animation', 'News & Commentary', 'General Videos', or 'Miscellaneous'.\n";
        userPrompt += "Be concrete about the actual subject, creator, show, game, software, or visual style.\n\n";
        if (!filenames.isEmpty())
            userPrompt += "Representative filenames:\n- " + filenames.join("\n- ") + "\n\n";
        if (!res.keyphrases.isEmpty())
            userPrompt += "Distinctive transcript keywords: " + res.keyphrases.join(", ") + "\n\n";
        if (!transcripts.isEmpty())
            userPrompt += "Spoken excerpts:\n- " + transcripts.join("\n- ") + "\n\n";
        if (!visHints.isEmpty())
            userPrompt += "Visual similarity hints: " + visHints.join(", ") + "\n\n";
        if (!assignedTitles.isEmpty())
            userPrompt += "Already used titles for other clusters (make this one distinct): " + assignedTitles.join(", ") + "\n\n";
        userPrompt += "Reply with ONLY the 2-4 word title, nothing else.";

        auto sendPrompt = [&](bool includeImages) -> HttpResponse {
            QJsonArray messages;
            messages.append(QJsonObject{
                {"role", "system"},
                {"content", "You are a precise media library organizer. Output ONLY a crisp, specific 2-4 word title with no quotes, markdown, or explanation."}
            });

            if (includeImages && !thumbs.isEmpty()) {
                QJsonArray parts;
                parts.append(QJsonObject{{"type", "text"}, {"text", userPrompt}});
                for (const QByteArray &jpg : thumbs) {
                    const QString dataUri = QStringLiteral("data:image/jpeg;base64,") + QString::fromLatin1(jpg.toBase64());
                    parts.append(QJsonObject{
                        {"type", "image_url"},
                        {"image_url", QJsonObject{{"url", dataUri}}}
                    });
                }
                messages.append(QJsonObject{{"role", "user"}, {"content", parts}});
            } else {
                messages.append(QJsonObject{{"role", "user"}, {"content", userPrompt}});
            }

            QJsonObject payload{
                {"model", modelId},
                {"messages", messages},
                {"temperature", 0.2},
                {"max_tokens", 256}
            };
            return httpRequestJson("POST", base + "/chat/completions",
                                   QJsonDocument(payload).toJson(QJsonDocument::Compact),
                                   cfg.apiKey, cfg.timeoutMs, &cancelFlag);
        };

        HttpResponse resp = sendPrompt(visionWorks && !thumbs.isEmpty());

        // If server rejected multimodal image_url (text-only LLM), gracefully retry text-only!
        if (visionWorks && !thumbs.isEmpty() && (!resp.transportOk || resp.statusCode >= 400)) {
            if (!cancelFlag.load()) {
                visionWorks = false;
                resp = sendPrompt(false);
            }
        }

        if (resp.transportOk && resp.statusCode >= 200 && resp.statusCode < 300) {
            const QString cleaned = cleanLlmLabel(extractChatCompletionText(resp.body));
            if (!cleaned.isEmpty() && cleaned.size() >= 2) {
                res.label = cleaned;
                res.source = QStringLiteral("llm");
            }
        }

        assignedTitles.append(res.label);
        if (onClusterLabeled)
            onClusterLabeled(idx + 1, total, res);
    }

    return results;
}

bool SemanticLabeler::labelVideoSectionsWithLlm(const MediaItem &item,
                                                const LlmConfig &cfg,
                                                std::vector<QString> &labelsOut,
                                                QString &errorOut,
                                                std::atomic<bool> &cancelFlag) {
    labelsOut.clear();
    if (item.sections.empty()) {
        errorOut = QStringLiteral("Video has no 4D snake sections.");
        return false;
    }
    const QString base = normalizeBaseEndpoint(cfg.endpoint);
    if (base.isEmpty()) {
        errorOut = QStringLiteral("LLM endpoint is not configured.");
        return false;
    }

    QString modelId = cfg.model.trimmed();
    if (modelId.isEmpty()) {
        auto probe = testLlmConnection(cfg);
        if (!probe.ok) {
            errorOut = probe.error;
            return false;
        }
        modelId = probe.detectedModel;
    }

    const int nSec = static_cast<int>(item.sections.size());
    QString prompt;
    prompt += QString("Label each of the %1 chronological sections of the video \"%2\".\n")
                  .arg(nSec)
                  .arg(cleanFilenameText(item.filename));
    prompt += "Give each section a specific, vivid 2-5 word chapter label describing what happens or is discussed.\n";
    prompt += QString("Return ONLY a JSON array of exactly %1 strings, e.g. [\"Intro & Setup\", \"...\"].\n\n").arg(nSec);

    QList<QByteArray> thumbs;
    for (int i = 0; i < nSec; ++i) {
        const auto &s = item.sections[i];
        prompt += QString("Section %1 (%2s-%3s): visual_hint=\"%4\"")
                      .arg(i + 1)
                      .arg(int(s.startSec))
                      .arg(int(s.endSec))
                      .arg(s.semanticLabel);
        if (!s.snippet.trimmed().isEmpty())
            prompt += QString(", transcript=\"%1\"").arg(s.snippet.trimmed().left(140));
        prompt += "\n";

        if (cfg.useVision && !s.thumbnailJpg.isEmpty()) {
            QByteArray smallJpg = resizeThumbnailForVlm(s.thumbnailJpg);
            if (!smallJpg.isEmpty())
                thumbs.append(smallJpg);
        }
    }

    auto sendReq = [&](bool includeImages) -> HttpResponse {
        QJsonArray messages;
        messages.append(QJsonObject{
            {"role", "system"},
            {"content", "You label video timeline chapters. Reply ONLY with a valid JSON array of short 2-5 word strings."}
        });
        if (includeImages && thumbs.size() == nSec) {
            QJsonArray parts;
            parts.append(QJsonObject{{"type", "text"}, {"text", prompt}});
            for (const QByteArray &jpg : thumbs) {
                const QString dataUri = QStringLiteral("data:image/jpeg;base64,") + QString::fromLatin1(jpg.toBase64());
                parts.append(QJsonObject{
                    {"type", "image_url"},
                    {"image_url", QJsonObject{{"url", dataUri}}}
                });
            }
            messages.append(QJsonObject{{"role", "user"}, {"content", parts}});
        } else {
            messages.append(QJsonObject{{"role", "user"}, {"content", prompt}});
        }
        QJsonObject payload{
            {"model", modelId},
            {"messages", messages},
            {"temperature", 0.2},
            {"max_tokens", 512}
        };
        return httpRequestJson("POST", base + "/chat/completions",
                               QJsonDocument(payload).toJson(QJsonDocument::Compact),
                               cfg.apiKey, cfg.timeoutMs, &cancelFlag);
    };

    HttpResponse resp = sendReq(cfg.useVision && thumbs.size() == nSec);
    if (cfg.useVision && thumbs.size() == nSec && (!resp.transportOk || resp.statusCode >= 400)) {
        if (!cancelFlag.load())
            resp = sendReq(false);
    }

    if (!resp.transportOk) {
        errorOut = resp.error;
        return false;
    }
    if (resp.statusCode >= 400) {
        errorOut = QString("HTTP %1: %2").arg(resp.statusCode).arg(QString::fromUtf8(resp.body.left(180)));
        return false;
    }

    QString text = extractChatCompletionText(resp.body);
    static const QRegularExpression thinkRx(R"(<think>[\s\S]*?</think>)", QRegularExpression::CaseInsensitiveOption);
    text.remove(thinkRx);

    // Extract JSON array [...] from response
    int lbr = text.indexOf('[');
    int rbr = text.lastIndexOf(']');
    if (lbr >= 0 && rbr > lbr) {
        const QJsonArray arr = QJsonDocument::fromJson(text.mid(lbr, rbr - lbr + 1).toUtf8()).array();
        if (arr.size() == nSec) {
            labelsOut.reserve(nSec);
            for (const auto &v : arr) {
                QString lbl = cleanLlmLabel(v.toString());
                labelsOut.push_back(lbl.isEmpty() ? QStringLiteral("Section") : lbl);
            }
            return true;
        }
    }

    // Fallback: parse numbered lines if model didn't return strict JSON
    const QStringList lines = text.split('\n', Qt::SkipEmptyParts);
    for (const QString &line : lines) {
        QString cleaned = cleanLlmLabel(line);
        if (!cleaned.isEmpty())
            labelsOut.push_back(cleaned);
        if (static_cast<int>(labelsOut.size()) == nSec)
            break;
    }
    if (static_cast<int>(labelsOut.size()) == nSec)
        return true;

    errorOut = QStringLiteral("Could not parse section labels from LLM response");
    return false;
}

} // namespace nebula
