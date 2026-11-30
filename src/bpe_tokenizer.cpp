#include "bpe_tokenizer.h"

#include <QFile>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <limits>
#include <set>

namespace nebula {

namespace {

// Standard GPT-2 / HuggingFace ByteLevel byte-to-unicode mapping table.
void initByteToUnicode(QString table[256]) {
    std::set<int> direct;
    for (int b = '!'; b <= '~'; ++b) direct.insert(b);
    for (int b = 0xA1; b <= 0xAC; ++b) direct.insert(b);
    for (int b = 0xAE; b <= 0xFF; ++b) direct.insert(b);

    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        if (direct.count(b)) {
            table[b] = QString(QChar(b));
        } else {
            table[b] = QString(QChar(extra++));
        }
    }
}

} // namespace

bool BpeTokenizer::load(const QString &tokenizerJsonPath, QString &errorOut) {
    m_loaded = false;
    m_vocab.clear();
    m_merges.clear();
    initByteToUnicode(m_byteToChar);

    QFile f(tokenizerJsonPath);
    if (!f.open(QIODevice::ReadOnly)) {
        errorOut = QString("Could not open tokenizer: %1").arg(tokenizerJsonPath);
        return false;
    }

    QJsonParseError err{};
    const QJsonDocument doc = QJsonDocument::fromJson(f.readAll(), &err);
    if (err.error != QJsonParseError::NoError || !doc.isObject()) {
        errorOut = QString("Failed to parse tokenizer JSON: %1").arg(err.errorString());
        return false;
    }

    const QJsonObject root = doc.object();
    const QJsonObject model = root.value("model").toObject();
    const QJsonObject vocab = model.value("vocab").toObject();
    m_vocab.reserve(vocab.size());
    for (auto it = vocab.begin(); it != vocab.end(); ++it) {
        m_vocab.insert(it.key(), it.value().toInt());
    }

    const QJsonArray merges = model.value("merges").toArray();
    m_merges.reserve(merges.size());
    for (int i = 0; i < merges.size(); ++i) {
        const QJsonValue v = merges.at(i);
        if (v.isArray()) {
            const QJsonArray pair = v.toArray();
            if (pair.size() == 2) {
                QString key;
                key.reserve(pair.at(0).toString().size() + 1 + pair.at(1).toString().size());
                key.append(pair.at(0).toString());
                key.append(QChar(0x1F));
                key.append(pair.at(1).toString());
                m_merges.insert(key, i);
            }
        } else if (v.isString()) {
            const QString s = v.toString();
            int sp = s.indexOf(' ');
            if (sp > 0) {
                QString key = s.left(sp) + QChar(0x1F) + s.mid(sp + 1);
                m_merges.insert(key, i);
            }
        }
    }

    // Extract the Split pre-tokenizer regex from tokenizer.json
    QString pattern = QStringLiteral(
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)");
    const QJsonObject pre = root.value("pre_tokenizer").toObject();
    if (pre.value("type").toString() == "Sequence") {
        const QJsonArray list = pre.value("pretokenizers").toArray();
        for (const auto &item : list) {
            const QJsonObject obj = item.toObject();
            if (obj.value("type").toString() == "Split") {
                const QString rx = obj.value("pattern").toObject().value("Regex").toString();
                if (!rx.isEmpty())
                    pattern = rx;
            }
        }
    }
    m_splitRegex = QRegularExpression(pattern, QRegularExpression::UseUnicodePropertiesOption);
    if (!m_splitRegex.isValid()) {
        errorOut = QString("Invalid tokenizer regex: %1").arg(m_splitRegex.errorString());
        return false;
    }

    m_unkId = m_vocab.value("<unk>", 0);
    m_bosId = m_vocab.value("<s>", 1);
    m_eosId = m_vocab.value("</s>", 2);
    m_loaded = !m_vocab.isEmpty();
    return m_loaded;
}

QString BpeTokenizer::bytesToUnicode(const QByteArray &utf8) const {
    QString out;
    out.reserve(utf8.size());
    for (unsigned char b : utf8)
        out.append(m_byteToChar[b]);
    return out;
}

void BpeTokenizer::bpePiece(const QString &piece, std::vector<int32_t> &out) const {
    const QString mapped = bytesToUnicode(piece.toUtf8());
    if (mapped.isEmpty())
        return;

    // Fast path: whole mapped piece is directly in vocab
    if (auto it = m_vocab.constFind(mapped); it != m_vocab.constEnd() && mapped.size() == 1) {
        out.push_back(it.value());
        return;
    }

    std::vector<QString> symbols;
    symbols.reserve(static_cast<size_t>(mapped.size()));
    for (int i = 0; i < mapped.size(); ++i)
        symbols.emplace_back(mapped.mid(i, 1));

    while (symbols.size() > 1) {
        int bestRank = std::numeric_limits<int>::max();
        size_t bestIdx = std::numeric_limits<size_t>::max();
        QString key;
        for (size_t i = 0; i + 1 < symbols.size(); ++i) {
            key.clear();
            key.append(symbols[i]);
            key.append(QChar(0x1F));
            key.append(symbols[i + 1]);
            auto it = m_merges.constFind(key);
            if (it != m_merges.constEnd() && it.value() < bestRank) {
                bestRank = it.value();
                bestIdx = i;
            }
        }
        if (bestIdx == std::numeric_limits<size_t>::max())
            break;

        const QString merged = symbols[bestIdx] + symbols[bestIdx + 1];
        const QString left = symbols[bestIdx];
        const QString right = symbols[bestIdx + 1];
        std::vector<QString> next;
        next.reserve(symbols.size());
        size_t i = 0;
        while (i < symbols.size()) {
            if (i + 1 < symbols.size() && symbols[i] == left && symbols[i + 1] == right) {
                next.push_back(merged);
                i += 2;
            } else {
                next.push_back(std::move(symbols[i]));
                ++i;
            }
        }
        symbols.swap(next);
    }

    for (const auto &sym : symbols) {
        auto it = m_vocab.constFind(sym);
        out.push_back(it != m_vocab.constEnd() ? it.value() : m_unkId);
    }
}

std::vector<int32_t> BpeTokenizer::encode(const QString &text, int maxTokens) const {
    std::vector<int32_t> ids;
    ids.reserve(64);
    ids.push_back(m_bosId);

    if (m_loaded && !text.isEmpty()) {
        auto it = m_splitRegex.globalMatch(text);
        while (it.hasNext()) {
            const auto match = it.next();
            bpePiece(match.captured(0), ids);
            if (maxTokens > 2 && static_cast<int>(ids.size()) >= maxTokens - 1) {
                ids.resize(static_cast<size_t>(maxTokens - 1));
                break;
            }
        }
    }

    ids.push_back(m_eosId);
    return ids;
}

} // namespace nebula
