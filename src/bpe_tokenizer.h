#pragma once

#include <QHash>
#include <QRegularExpression>
#include <QString>
#include <cstdint>
#include <vector>

namespace nebula {

// Native C++ ByteLevel BPE tokenizer for Mistral Clipstral (Tekken 131k vocab).
// Reads HuggingFace tokenizer.json directly and matches AutoTokenizer output
// including <s> (1) and </s> (2) special tokens.
class BpeTokenizer {
public:
    bool load(const QString &tokenizerJsonPath, QString &errorOut);
    bool isLoaded() const { return m_loaded; }

    // Encodes UTF-8 text into token IDs wrapped with [BOS=1, ..., EOS=2].
    // If maxTokens > 0, truncates interior tokens so total length <= maxTokens.
    std::vector<int32_t> encode(const QString &text, int maxTokens = 2048) const;

private:
    QString bytesToUnicode(const QByteArray &utf8) const;
    void bpePiece(const QString &piece, std::vector<int32_t> &out) const;

    bool m_loaded = false;
    int32_t m_unkId = 0;
    int32_t m_bosId = 1;
    int32_t m_eosId = 2;
    QString m_byteToChar[256];
    QRegularExpression m_splitRegex;
    QHash<QString, int32_t> m_vocab;
    QHash<QString, int32_t> m_merges;
};

} // namespace nebula
