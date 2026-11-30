#include "nebula_viewport.h"
#include "backend.h"

#include <QCursor>
#include <QHoverEvent>
#include <QMatrix4x4>
#include <QMouseEvent>
#include <QOpenGLBuffer>
#include <QOpenGLExtraFunctions>
#include <QOpenGLFramebufferObject>
#include <QOpenGLFramebufferObjectFormat>
#include <QOpenGLShaderProgram>
#include <QOpenGLVertexArrayObject>
#include <QWheelEvent>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {

constexpr int kThumbW = 256;
constexpr int kThumbH = 144;

QColor clusterPaletteColor(int clusterId) {
    static const QColor palette[] = {
        QColor("#38bdf8"), // sky
        QColor("#f472b6"), // pink
        QColor("#34d399"), // emerald
        QColor("#fbbf24"), // amber
        QColor("#a78bfa"), // violet
        QColor("#fb7185"), // rose
        QColor("#2dd4bf"), // teal
        QColor("#fb923c"), // orange
        QColor("#818cf8"), // indigo
        QColor("#a3e635"), // lime
    };
    if (clusterId < 0)
        return QColor("#64748b");
    return palette[clusterId % 10];
}

// ============================================================================
// OpenGL 3.3 Core Renderer
// ============================================================================

class NebulaRenderer : public QQuickFramebufferObject::Renderer, protected QOpenGLExtraFunctions {
public:
    NebulaRenderer() = default;
    ~NebulaRenderer() override {
        if (m_texArray)
            glDeleteTextures(1, &m_texArray);
    }

    QOpenGLFramebufferObject *createFramebufferObject(const QSize &size) override {
        QOpenGLFramebufferObjectFormat fmt;
        fmt.setAttachment(QOpenGLFramebufferObject::CombinedDepthStencil);
        fmt.setSamples(4);
        return new QOpenGLFramebufferObject(size, fmt);
    }

    void synchronize(QQuickFramebufferObject *item) override {
        auto *vp = static_cast<NebulaViewport *>(item);
        m_nodes = vp->nodes();
        m_curSat = vp->curSat();
        m_curOpacity = vp->curOpacity();
        m_curScale = vp->curScale();
        m_accent = vp->accentQColor();
        m_showClusterColors = vp->showClusterColors() || vp->organizerMode();
        m_yaw = vp->cameraYaw();
        m_pitch = vp->cameraPitch();
        m_dist = vp->cameraDist();
        m_target = vp->cameraTarget();
        m_hoveredIndex = vp->hoveredIndex();
        m_prevHoveredIndex = vp->prevHoveredIndex();
        m_hoverAnim = vp->hoverAnim();
        m_prevHoverAnim = vp->prevHoverAnim();

        if (vp->thumbnailVersion() != m_uploadedThumbVersion) {
            m_pendingThumbs = vp->pendingThumbnails();
            m_uploadedThumbVersion = vp->thumbnailVersion();
            m_thumbsDirty = true;
        }
    }

    void render() override {
        if (!m_initialized)
            initGl();
        if (!m_glReady)
            return;

        if (m_thumbsDirty) {
            uploadThumbnails();
            m_thumbsDirty = false;
        }

        const QSize sz = framebufferObject()->size();
        const float aspect = sz.height() > 0 ? float(sz.width()) / float(sz.height()) : 1.0f;

        glViewport(0, 0, sz.width(), sz.height());
        glClearColor(0.043f, 0.047f, 0.063f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        // Compute camera vectors
        QVector3D eye(
            m_target.x() + m_dist * std::cos(m_pitch) * std::sin(m_yaw),
            m_target.y() + m_dist * std::sin(m_pitch),
            m_target.z() + m_dist * std::cos(m_pitch) * std::cos(m_yaw));
        QVector3D forward = (m_target - eye).normalized();
        QVector3D worldUp(0.0f, 1.0f, 0.0f);
        QVector3D right = QVector3D::crossProduct(forward, worldUp).normalized();
        QVector3D up = QVector3D::crossProduct(right, forward).normalized();

        QMatrix4x4 proj;
        proj.perspective(46.0f, aspect, 0.05f, 40.0f);
        QMatrix4x4 view;
        view.lookAt(eye, m_target, worldUp);
        QMatrix4x4 vpMat = proj * view;

        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glDisable(GL_CULL_FACE);

        // 1. Subtle 3D spatial reference grid on y = -1.05 plane + faint axes
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);
        m_lineProg.bind();
        m_lineProg.setUniformValue("uVP", vpMat);
        m_gridVao.bind();
        glDrawArrays(GL_LINES, 0, m_gridVertexCount);
        m_gridVao.release();
        m_lineProg.release();

        // 2. Depth-sorted floating thumbnail billboards (back-to-front for crisp alpha blending)
        if (!m_nodes.empty() && m_texArray != 0) {
            std::vector<int> order;
            order.reserve(m_nodes.size());
            for (int i = 0; i < static_cast<int>(m_nodes.size()); ++i) {
                if (i != m_hoveredIndex)
                    order.push_back(i);
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                float da = (m_nodes[a].pos - eye).lengthSquared();
                float db = (m_nodes[b].pos - eye).lengthSquared();
                return da > db;
            });

            m_cardProg.bind();
            m_cardProg.setUniformValue("uVP", vpMat);
            m_cardProg.setUniformValue("uCamRight", right);
            m_cardProg.setUniformValue("uCamUp", up);
            m_cardProg.setUniformValue("uTexArray", 0);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D_ARRAY, m_texArray);
            m_quadVao.bind();

            auto drawNode = [&](int idx, float extraScale, bool forceVivid, bool isHovered) {
                const auto &n = m_nodes[idx];
                float baseScale = (idx < static_cast<int>(m_curScale.size())) ? m_curScale[idx] : n.targetScale;
                float sat = forceVivid ? 1.0f : ((idx < static_cast<int>(m_curSat.size())) ? m_curSat[idx] : n.targetSaturation);
                float alpha = forceVivid ? 1.0f : ((idx < static_cast<int>(m_curOpacity.size())) ? m_curOpacity[idx] : n.targetOpacity);

                // Base billboard half-height scales smoothly with library size so thumbnails float airily in 3D space
                float densityScale = (m_nodes.size() > 80) ? 0.068f : (m_nodes.size() > 25 ? 0.085f : 0.105f);
                float h = densityScale * baseScale * extraScale;
                float w = h * n.aspect;

                QColor border(48, 54, 68, 190);
                float borderWidth = 0.025f;
                float glow = 0.0f;

                if (n.isSelected) {
                    border = m_accent;
                    borderWidth = 0.055f;
                    glow = 0.45f;
                } else if (isHovered) {
                    border = m_accent;
                    borderWidth = 0.045f;
                    glow = 0.65f;
                } else if (n.isMatch) {
                    border = m_accent;
                    borderWidth = 0.040f;
                    glow = 0.35f;
                } else if (m_showClusterColors && n.clusterId >= 0) {
                    border = clusterPaletteColor(n.clusterId);
                    borderWidth = 0.032f;
                }

                m_cardProg.setUniformValue("uCenter", n.pos);
                m_cardProg.setUniformValue("uHalfSize", QVector2D(w, h));
                m_cardProg.setUniformValue("uLayer", float(std::max(n.texLayer, 0)));
                m_cardProg.setUniformValue("uSaturation", sat);
                m_cardProg.setUniformValue("uOpacity", alpha);
                m_cardProg.setUniformValue("uBorderColor", QVector4D(border.redF(), border.greenF(), border.blueF(), border.alphaF()));
                m_cardProg.setUniformValue("uBorderWidth", borderWidth);
                m_cardProg.setUniformValue("uGlow", glow);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            };

            glDepthMask(GL_TRUE);
            for (int idx : order) {
                float extra = 1.0f;
                if (idx == m_prevHoveredIndex && m_prevHoverAnim > 0.01f)
                    extra = 1.0f + 1.75f * m_prevHoverAnim;
                drawNode(idx, extra, false, false);
            }

            // Draw hovered card last with depth test disabled so its enlarged preview always pops cleanly on top!
            if (m_hoveredIndex >= 0 && m_hoveredIndex < static_cast<int>(m_nodes.size())) {
                glDisable(GL_DEPTH_TEST);
                float hoverExtra = 1.0f + 1.85f * m_hoverAnim;
                drawNode(m_hoveredIndex, hoverExtra, true, true);
                glEnable(GL_DEPTH_TEST);
            }

            m_quadVao.release();
            m_cardProg.release();
        }

        glDepthMask(GL_TRUE);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
    }

private:
    void initGl() {
        m_initialized = true;
        initializeOpenGLFunctions();

        const char *lineVS = R"GLSL(
            #version 330 core
            layout(location = 0) in vec3 aPos;
            layout(location = 1) in vec4 aCol;
            uniform mat4 uVP;
            out vec4 vCol;
            void main() {
                vCol = aCol;
                gl_Position = uVP * vec4(aPos, 1.0);
            }
        )GLSL";
        const char *lineFS = R"GLSL(
            #version 330 core
            in vec4 vCol;
            out vec4 fragColor;
            void main() {
                fragColor = vCol;
            }
        )GLSL";

        if (!m_lineProg.addShaderFromSourceCode(QOpenGLShader::Vertex, lineVS) ||
            !m_lineProg.addShaderFromSourceCode(QOpenGLShader::Fragment, lineFS) ||
            !m_lineProg.link()) {
            std::fprintf(stderr, "Nebula line shader error: %s\n", qPrintable(m_lineProg.log()));
            return;
        }

        const char *cardVS = R"GLSL(
            #version 330 core
            layout(location = 0) in vec2 aCorner;
            layout(location = 1) in vec2 aUv;
            uniform mat4 uVP;
            uniform vec3 uCenter;
            uniform vec3 uCamRight;
            uniform vec3 uCamUp;
            uniform vec2 uHalfSize;
            out vec2 vUv;
            out vec2 vLocal;
            void main() {
                vec3 worldPos = uCenter + uCamRight * (aCorner.x * uHalfSize.x) + uCamUp * (aCorner.y * uHalfSize.y);
                vUv = aUv;
                vLocal = aCorner;
                gl_Position = uVP * vec4(worldPos, 1.0);
            }
        )GLSL";

        const char *cardFS = R"GLSL(
            #version 330 core
            in vec2 vUv;
            in vec2 vLocal;
            uniform sampler2DArray uTexArray;
            uniform float uLayer;
            uniform float uSaturation;
            uniform float uOpacity;
            uniform vec4 uBorderColor;
            uniform float uBorderWidth;
            uniform float uGlow;
            out vec4 fragColor;

            float roundedBoxSdf(vec2 p, vec2 b, float r) {
                vec2 q = abs(p) - b + vec2(r);
                return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
            }

            void main() {
                float d = roundedBoxSdf(vLocal, vec2(0.98, 0.98), 0.08);
                if (d > 0.02) discard;

                vec3 rgb = texture(uTexArray, vec3(vUv, uLayer)).rgb;
                float luma = dot(rgb, vec3(0.2126, 0.7152, 0.0722));
                vec3 grey = vec3(luma * 0.72);
                vec3 col = mix(grey, rgb, clamp(uSaturation, 0.0, 1.0));

                // Subtle bottom vignette for visual polish
                col *= mix(0.88, 1.0, smoothstep(0.0, 0.25, 1.0 - vUv.y));

                // Anti-aliased crisp border + subtle match/hover rim glow
                float aa = max(fwidth(d), 0.008);
                float outerAlpha = 1.0 - smoothstep(-aa, aa, d);
                float borderMask = smoothstep(-uBorderWidth - aa, -uBorderWidth + aa, d);
                vec3 finalRgb = mix(col, uBorderColor.rgb * (1.0 + uGlow * 0.35), borderMask * uBorderColor.a);

                fragColor = vec4(finalRgb, outerAlpha * uOpacity);
            }
        )GLSL";

        if (!m_cardProg.addShaderFromSourceCode(QOpenGLShader::Vertex, cardVS) ||
            !m_cardProg.addShaderFromSourceCode(QOpenGLShader::Fragment, cardFS) ||
            !m_cardProg.link()) {
            std::fprintf(stderr, "Nebula card shader error: %s\n", qPrintable(m_cardProg.log()));
            return;
        }

        // Build unit billboard quad
        const float quadVerts[] = {
            -1.0f, -1.0f, 0.0f, 1.0f,
             1.0f, -1.0f, 1.0f, 1.0f,
            -1.0f,  1.0f, 0.0f, 0.0f,
             1.0f,  1.0f, 1.0f, 0.0f,
        };
        m_quadVao.create();
        m_quadVao.bind();
        m_quadVbo.create();
        m_quadVbo.bind();
        m_quadVbo.allocate(quadVerts, sizeof(quadVerts));
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), nullptr);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(float), reinterpret_cast<void *>(2 * sizeof(float)));
        m_quadVao.release();

        // Build subtle floor reference grid + origin triad
        std::vector<float> gridVerts;
        auto addLine = [&](float x1, float y1, float z1, float x2, float y2, float z2,
                           float r, float g, float b, float a) {
            gridVerts.insert(gridVerts.end(), {x1, y1, z1, r, g, b, a, x2, y2, z2, r, g, b, a});
        };
        const float yFloor = -1.08f;
        const int halfLines = 6;
        const float step = 0.28f;
        const float extent = halfLines * step;
        for (int i = -halfLines; i <= halfLines; ++i) {
            float p = i * step;
            float a = (i == 0) ? 0.22f : 0.09f;
            addLine(-extent, yFloor, p, extent, yFloor, p, 0.55f, 0.62f, 0.78f, a);
            addLine(p, yFloor, -extent, p, yFloor, extent, 0.55f, 0.62f, 0.78f, a);
        }
        // Subtle vertical center axis
        addLine(0.0f, -1.08f, 0.0f, 0.0f, 1.08f, 0.0f, 0.55f, 0.62f, 0.78f, 0.08f);
        m_gridVertexCount = static_cast<int>(gridVerts.size() / 7);

        m_gridVao.create();
        m_gridVao.bind();
        m_gridVbo.create();
        m_gridVbo.bind();
        m_gridVbo.allocate(gridVerts.data(), static_cast<int>(gridVerts.size() * sizeof(float)));
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 7 * sizeof(float), nullptr);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 7 * sizeof(float), reinterpret_cast<void *>(3 * sizeof(float)));
        m_gridVao.release();

        m_glReady = true;
    }

    void uploadThumbnails() {
        if (m_texArray) {
            glDeleteTextures(1, &m_texArray);
            m_texArray = 0;
        }
        int layers = std::max(1, static_cast<int>(m_pendingThumbs.size()));
        glGenTextures(1, &m_texArray);
        glBindTexture(GL_TEXTURE_2D_ARRAY, m_texArray);
        glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, kThumbW, kThumbH, layers, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        QImage fallback(kThumbW, kThumbH, QImage::Format_RGBA8888);
        fallback.fill(QColor(30, 34, 44));

        for (int i = 0; i < layers; ++i) {
            QImage img = (i < static_cast<int>(m_pendingThumbs.size()) && !m_pendingThumbs[i].isNull())
                ? m_pendingThumbs[i].scaled(kThumbW, kThumbH, Qt::IgnoreAspectRatio, Qt::SmoothTransformation)
                                    .convertToFormat(QImage::Format_RGBA8888)
                : fallback;
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, i, kThumbW, kThumbH, 1, GL_RGBA, GL_UNSIGNED_BYTE, img.constBits());
        }
        glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
        glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
        m_pendingThumbs.clear();
    }

    bool m_initialized = false;
    bool m_glReady = false;
    QOpenGLShaderProgram m_lineProg;
    QOpenGLShaderProgram m_cardProg;
    QOpenGLVertexArrayObject m_quadVao, m_gridVao;
    QOpenGLBuffer m_quadVbo, m_gridVbo;
    GLuint m_texArray = 0;
    int m_gridVertexCount = 0;

    std::vector<ViewportNode> m_nodes;
    std::vector<float> m_curSat, m_curOpacity, m_curScale;
    std::vector<QImage> m_pendingThumbs;
    uint64_t m_uploadedThumbVersion = 0;
    bool m_thumbsDirty = false;

    QColor m_accent = QColor("#FFD60A");
    bool m_showClusterColors = false;
    float m_yaw = 0.55f, m_pitch = 0.34f, m_dist = 2.85f;
    QVector3D m_target;
    int m_hoveredIndex = -1, m_prevHoveredIndex = -1;
    float m_hoverAnim = 0.0f, m_prevHoverAnim = 0.0f;
};

} // namespace

// ============================================================================
// NebulaViewport QQuickFramebufferObject
// ============================================================================

NebulaViewport::NebulaViewport(QQuickItem *parent) : QQuickFramebufferObject(parent) {
    setMirrorVertically(true);
    setAcceptHoverEvents(true);
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton | Qt::MiddleButton);

    m_animTimer.setInterval(16); // ~60 FPS smooth animations only while active
    connect(&m_animTimer, &QTimer::timeout, this, &NebulaViewport::tickAnimation);
}

QQuickFramebufferObject::Renderer *NebulaViewport::createRenderer() const {
    return new NebulaRenderer();
}

void NebulaViewport::setBackend(Backend *b) {
    if (m_backend == b)
        return;
    if (m_backend)
        disconnect(m_backend, nullptr, this, nullptr);
    m_backend = b;
    if (m_backend) {
        connect(m_backend, &Backend::libraryChanged, this, &NebulaViewport::syncFromBackend);
        connect(m_backend, &Backend::searchResultsChanged, this, &NebulaViewport::syncHighlightsFromBackend);
        connect(m_backend, &Backend::selectionChanged, this, &NebulaViewport::syncHighlightsFromBackend);
        syncFromBackend();
    }
    emit backendChanged();
}

void NebulaViewport::setAccentColor(const QString &hex) {
    QColor c(hex);
    if (c.isValid() && c != m_accentColor) {
        m_accentColor = c;
        emit accentColorChanged();
        update();
    }
}

void NebulaViewport::setOrganizerMode(bool v) {
    if (m_organizerMode != v) {
        m_organizerMode = v;
        emit organizerModeChanged();
        update();
    }
}

void NebulaViewport::setBoxSelectMode(bool v) {
    if (m_boxSelectMode != v) {
        m_boxSelectMode = v;
        emit boxSelectModeChanged();
    }
}

void NebulaViewport::setShowClusterColors(bool v) {
    if (m_showClusterColors != v) {
        m_showClusterColors = v;
        emit showClusterColorsChanged();
        update();
    }
}

void NebulaViewport::resetCamera() {
    m_targetYaw = 0.55f;
    m_targetPitch = 0.34f;
    m_targetDist = 2.85f;
    m_targetFocus = QVector3D(0.0f, 0.0f, 0.0f);
    startAnim();
}

void NebulaViewport::focusMatches() {
    QVector3D sum(0, 0, 0);
    int count = 0;
    for (const auto &n : m_nodes) {
        if (n.isMatch || n.isSelected) {
            sum += n.pos;
            ++count;
        }
    }
    if (count > 0) {
        m_targetFocus = sum / float(count);
        m_targetDist = (count == 1) ? 1.45f : 2.15f;
        startAnim();
    } else {
        resetCamera();
    }
}

void NebulaViewport::zoomStep(qreal delta) {
    m_targetDist = std::clamp(m_targetDist * float(std::exp(-delta * 0.15)), 0.55f, 8.0f);
    startAnim();
}

void NebulaViewport::orbitStep(qreal dYaw, qreal dPitch) {
    m_targetYaw += float(dYaw);
    m_targetPitch = std::clamp(m_targetPitch + float(dPitch), -1.35f, 1.35f);
    startAnim();
}

void NebulaViewport::syncFromBackend() {
    if (!m_backend)
        return;

    const auto &items = m_backend->items();
    const int n = static_cast<int>(items.size());
    m_nodes.resize(n);
    m_thumbnails.resize(n);
    m_curSat.resize(n, 1.0f);
    m_curOpacity.resize(n, 0.96f);
    m_curScale.resize(n, 1.0f);

    for (int i = 0; i < n; ++i) {
        const auto &it = items[i];
        auto &node = m_nodes[i];
        node.mediaId = it.id;
        node.pos = QVector3D(it.posX, it.posY, it.posZ);
        node.aspect = (it.width > 0 && it.height > 0)
            ? std::clamp(float(it.width) / float(it.height), 0.6f, 2.1f)
            : (16.0f / 9.0f);
        node.clusterId = it.clusterId;
        node.texLayer = i;

        QImage img;
        if (!it.thumbnailJpg.isEmpty())
            img.loadFromData(it.thumbnailJpg);
        m_thumbnails[i] = img;
    }

    ++m_thumbVersion;
    m_hoveredIndex = -1;
    m_prevHoveredIndex = -1;
    syncHighlightsFromBackend();
    update();
}

void NebulaViewport::syncHighlightsFromBackend() {
    if (!m_backend)
        return;
    const auto &scores = m_backend->matchScores();
    const auto &matches = m_backend->matchFlags();
    const auto &selected = m_backend->selectedIds();
    const bool hasQuery = !m_backend->searchQuery().trimmed().isEmpty();

    for (size_t i = 0; i < m_nodes.size(); ++i) {
        auto &n = m_nodes[i];
        n.matchScore = (i < scores.size()) ? scores[i] : 0.0f;
        n.isMatch = hasQuery && (i < matches.size()) && matches[i];
        n.isSelected = selected.contains(n.mediaId);

        if (hasQuery) {
            if (n.isMatch) {
                n.targetSaturation = 1.0f;
                n.targetOpacity = 1.0f;
                n.targetScale = 1.24f;
            } else {
                // Grey out and dim non-relevant episodes while keeping relevant matches vivid!
                n.targetSaturation = 0.0f;
                n.targetOpacity = 0.24f;
                n.targetScale = 0.78f;
            }
        } else {
            n.targetSaturation = 1.0f;
            n.targetOpacity = n.isSelected ? 1.0f : 0.95f;
            n.targetScale = n.isSelected ? 1.18f : 1.0f;
        }
    }
    startAnim();
}

void NebulaViewport::startAnim() {
    if (!m_animTimer.isActive())
        m_animTimer.start();
    update();
}

void NebulaViewport::tickAnimation() {
    bool active = false;
    auto smooth = [&](float &cur, float tgt, float rate) {
        float diff = tgt - cur;
        if (std::fabs(diff) > 0.0015f) {
            cur += diff * rate;
            active = true;
        } else {
            cur = tgt;
        }
    };

    smooth(m_yaw, m_targetYaw, 0.22f);
    smooth(m_pitch, m_targetPitch, 0.22f);
    smooth(m_dist, m_targetDist, 0.22f);
    float tx = m_target.x(), ty = m_target.y(), tz = m_target.z();
    smooth(tx, m_targetFocus.x(), 0.20f);
    smooth(ty, m_targetFocus.y(), 0.20f);
    smooth(tz, m_targetFocus.z(), 0.20f);
    m_target = QVector3D(tx, ty, tz);

    smooth(m_hoverAnim, m_hoveredIndex >= 0 ? 1.0f : 0.0f, 0.28f);
    smooth(m_prevHoverAnim, 0.0f, 0.25f);
    if (m_prevHoverAnim <= 0.002f)
        m_prevHoveredIndex = -1;

    for (size_t i = 0; i < m_nodes.size(); ++i) {
        smooth(m_curSat[i], m_nodes[i].targetSaturation, 0.20f);
        smooth(m_curOpacity[i], m_nodes[i].targetOpacity, 0.20f);
        smooth(m_curScale[i], m_nodes[i].targetScale, 0.20f);
    }

    update();
    if (!active)
        m_animTimer.stop();
}

QVector3D NebulaViewport::cameraEye() const {
    return QVector3D(
        m_target.x() + m_dist * std::cos(m_pitch) * std::sin(m_yaw),
        m_target.y() + m_dist * std::sin(m_pitch),
        m_target.z() + m_dist * std::cos(m_pitch) * std::cos(m_yaw));
}

QMatrix4x4 NebulaViewport::buildViewProjMatrix() const {
    float aspect = height() > 0.0 ? float(width() / height()) : 1.0f;
    QMatrix4x4 proj;
    proj.perspective(46.0f, aspect, 0.05f, 40.0f);
    QMatrix4x4 view;
    view.lookAt(cameraEye(), m_target, QVector3D(0.0f, 1.0f, 0.0f));
    return proj * view;
}

int NebulaViewport::pickNodeAt(const QPointF &pos, QPointF *outScreenCenter) const {
    if (m_nodes.empty() || width() <= 1.0 || height() <= 1.0)
        return -1;

    const QMatrix4x4 vp = buildViewProjMatrix();
    const QVector3D eye = cameraEye();
    const QVector3D forward = (m_target - eye).normalized();
    const QVector3D right = QVector3D::crossProduct(forward, QVector3D(0.0f, 1.0f, 0.0f)).normalized();
    const QVector3D up = QVector3D::crossProduct(right, forward).normalized();
    const float densityScale = (m_nodes.size() > 80) ? 0.068f : (m_nodes.size() > 25 ? 0.085f : 0.105f);

    int bestIdx = -1;
    float bestDepth = 1e9f;
    QPointF bestScreen;

    auto project = [&](const QVector3D &p, float &outZ) -> QPointF {
        QVector4D clip = vp * QVector4D(p, 1.0f);
        if (clip.w() <= 0.01f) {
            outZ = -1.0f;
            return QPointF(-9999, -9999);
        }
        QVector3D ndc = clip.toVector3DAffine();
        outZ = ndc.z();
        return QPointF((ndc.x() * 0.5 + 0.5) * width(), (1.0 - (ndc.y() * 0.5 + 0.5)) * height());
    };

    for (int i = 0; i < static_cast<int>(m_nodes.size()); ++i) {
        const auto &n = m_nodes[i];
        float z = 0.0f;
        QPointF center = project(n.pos, z);
        if (z < -1.0f || z > 1.0f)
            continue;

        float sc = (i < static_cast<int>(m_curScale.size())) ? m_curScale[i] : n.targetScale;
        if (i == m_hoveredIndex)
            sc *= (1.0f + 1.85f * m_hoverAnim);
        float h = densityScale * sc;
        float w = h * n.aspect;

        float dummyZ = 0.0f;
        QPointF pRight = project(n.pos + right * w, dummyZ);
        QPointF pUp = project(n.pos + up * h, dummyZ);
        double halfW = std::max(14.0, std::fabs(pRight.x() - center.x()) + 4.0);
        double halfH = std::max(10.0, std::fabs(pUp.y() - center.y()) + 4.0);

        if (std::fabs(pos.x() - center.x()) <= halfW && std::fabs(pos.y() - center.y()) <= halfH) {
            // Favor already-hovered item slightly to eliminate edge jitter while enlarging
            float effZ = (i == m_hoveredIndex) ? (z - 0.05f) : z;
            if (effZ < bestDepth) {
                bestDepth = effZ;
                bestIdx = i;
                bestScreen = center;
            }
        }
    }

    if (outScreenCenter && bestIdx >= 0)
        *outScreenCenter = bestScreen;
    return bestIdx;
}

void NebulaViewport::selectNodesInRect(const QRectF &rect, bool additive) {
    if (!m_backend)
        return;
    const QMatrix4x4 vp = buildViewProjMatrix();
    QList<int64_t> ids;
    if (additive)
        ids = m_backend->selectedIds().values();

    for (const auto &n : m_nodes) {
        QVector4D clip = vp * QVector4D(n.pos, 1.0f);
        if (clip.w() <= 0.01f)
            continue;
        QVector3D ndc = clip.toVector3DAffine();
        QPointF pt((ndc.x() * 0.5 + 0.5) * width(), (1.0 - (ndc.y() * 0.5 + 0.5)) * height());
        if (rect.contains(pt) && !ids.contains(n.mediaId))
            ids.append(n.mediaId);
    }
    m_backend->setSelectedIds(ids);
}

void NebulaViewport::hoverMoveEvent(QHoverEvent *event) {
    QPointF pos = event->position();
    QPointF screenCenter;
    int idx = pickNodeAt(pos, &screenCenter);
    if (idx != m_hoveredIndex) {
        if (m_hoveredIndex >= 0) {
            m_prevHoveredIndex = m_hoveredIndex;
            m_prevHoverAnim = m_hoverAnim;
        }
        m_hoveredIndex = idx;
        m_hoverAnim = 0.0f;
        m_hoverScreenPos = idx >= 0 ? screenCenter : pos;
        setCursor(QCursor(idx >= 0 ? Qt::PointingHandCursor : Qt::OpenHandCursor));
        if (m_backend)
            m_backend->setHoveredIndex(idx);
        emit hoveredChanged();
        startAnim();
    } else if (idx >= 0 && (screenCenter - m_hoverScreenPos).manhattanLength() > 2.0) {
        m_hoverScreenPos = screenCenter;
        emit hoveredChanged();
    }
}

void NebulaViewport::hoverLeaveEvent(QHoverEvent *) {
    if (m_hoveredIndex >= 0) {
        m_prevHoveredIndex = m_hoveredIndex;
        m_prevHoverAnim = m_hoverAnim;
        m_hoveredIndex = -1;
        m_hoverAnim = 0.0f;
        if (m_backend)
            m_backend->setHoveredIndex(-1);
        emit hoveredChanged();
        startAnim();
    }
}

void NebulaViewport::mousePressEvent(QMouseEvent *event) {
    m_pressPos = event->position();
    m_lastMousePos = m_pressPos;
    m_dragButton = event->button();
    m_dragged = false;

    bool startBox = (event->button() == Qt::LeftButton) &&
                    ((m_organizerMode && m_boxSelectMode) ||
                     (m_organizerMode && (event->modifiers() & Qt::ShiftModifier)));
    if (startBox) {
        m_boxSelecting = true;
        m_selectionBox = QRectF(m_pressPos, m_pressPos);
        emit selectionBoxChanged();
    }
    event->accept();
}

void NebulaViewport::mouseMoveEvent(QMouseEvent *event) {
    QPointF pos = event->position();
    QPointF delta = pos - m_lastMousePos;
    m_lastMousePos = pos;

    if ((pos - m_pressPos).manhattanLength() > 5.0)
        m_dragged = true;

    if (m_boxSelecting) {
        m_selectionBox = QRectF(m_pressPos, pos).normalized();
        emit selectionBoxChanged();
        return;
    }

    if (m_dragButton == Qt::LeftButton && !(event->modifiers() & Qt::ShiftModifier)) {
        m_targetYaw -= float(delta.x()) * 0.0075f;
        m_targetPitch = std::clamp(m_targetPitch + float(delta.y()) * 0.0075f, -1.35f, 1.35f);
        startAnim();
    } else if (m_dragButton == Qt::RightButton || m_dragButton == Qt::MiddleButton ||
               (m_dragButton == Qt::LeftButton && (event->modifiers() & Qt::ShiftModifier))) {
        QVector3D eye = cameraEye();
        QVector3D forward = (m_target - eye).normalized();
        QVector3D right = QVector3D::crossProduct(forward, QVector3D(0.0f, 1.0f, 0.0f)).normalized();
        QVector3D up = QVector3D::crossProduct(right, forward).normalized();
        float panScale = m_dist * 0.0018f;
        m_targetFocus -= right * (float(delta.x()) * panScale);
        m_targetFocus += up * (float(delta.y()) * panScale);
        startAnim();
    }
}

void NebulaViewport::mouseReleaseEvent(QMouseEvent *event) {
    if (m_boxSelecting) {
        m_boxSelecting = false;
        if (m_selectionBox.width() > 6.0 && m_selectionBox.height() > 6.0)
            selectNodesInRect(m_selectionBox, (event->modifiers() & Qt::ControlModifier) != 0);
        m_selectionBox = QRectF();
        emit selectionBoxChanged();
        m_dragButton = Qt::NoButton;
        return;
    }

    if (!m_dragged && event->button() == Qt::LeftButton) {
        int idx = pickNodeAt(event->position());
        if (idx >= 0) {
            emit nodeClicked(idx);
            if (m_backend) {
                if (m_organizerMode)
                    m_backend->toggleSelection(idx);
                else
                    m_backend->openMedia(idx);
            }
        }
    }
    m_dragButton = Qt::NoButton;
}

void NebulaViewport::mouseDoubleClickEvent(QMouseEvent *event) {
    if (event->button() != Qt::LeftButton)
        return;
    int idx = pickNodeAt(event->position());
    if (idx >= 0) {
        emit nodeDoubleClicked(idx);
        if (m_backend)
            m_backend->openMedia(idx);
    } else {
        resetCamera();
    }
}

void NebulaViewport::wheelEvent(QWheelEvent *event) {
    float steps = float(event->angleDelta().y()) / 120.0f;
    zoomStep(steps);
    event->accept();
}
