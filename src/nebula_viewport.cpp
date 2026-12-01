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
#include <QQuickOpenGLUtils>
#include <QQuickWindow>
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

// Smooth 4D time-gradient color along a video's snake: cyan (start) -> gold (mid) -> coral (end)
QColor snakeTimeColor(float t) {
    t = std::clamp(t, 0.0f, 1.0f);
    QColor c0("#38bdf8");
    QColor c1("#ffd60a");
    QColor c2("#f472b6");
    auto lerpCol = [](const QColor &a, const QColor &b, float u) {
        return QColor::fromRgbF(
            a.redF() + (b.redF() - a.redF()) * u,
            a.greenF() + (b.greenF() - a.greenF()) * u,
            a.blueF() + (b.blueF() - a.blueF()) * u,
            1.0f);
    };
    return (t < 0.5f) ? lerpCol(c0, c1, t * 2.0f) : lerpCol(c1, c2, (t - 0.5f) * 2.0f);
}

QVector3D catmullRom(const QVector3D &p0, const QVector3D &p1, const QVector3D &p2, const QVector3D &p3, float t) {
    float t2 = t * t;
    float t3 = t2 * t;
    return 0.5f * ((2.0f * p1) +
                   (-p0 + p2) * t +
                   (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3) * t2 +
                   (-p0 + 3.0f * p1 - 3.0f * p2 + p3) * t3);
}

// ============================================================================
// OpenGL 3.3 Core Renderer (Thumbnails + 4D Snakes + GMM Cluster Envelopes)
// ============================================================================

class NebulaRenderer : public QQuickFramebufferObject::Renderer, protected QOpenGLExtraFunctions {
public:
    NebulaRenderer() = default;
    ~NebulaRenderer() override {
        if (m_texArray) glDeleteTextures(1, &m_texArray);
        if (m_snakeTexArray) glDeleteTextures(1, &m_snakeTexArray);
        if (m_hoverFlipTexArray) glDeleteTextures(1, &m_hoverFlipTexArray);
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
        m_snakeNodes = vp->snakeNodes();
        m_ambientSnakes = vp->ambientSnakes();
        m_clusterBubbles = vp->clusterBubbles();
        m_curSat = vp->curSat();
        m_curOpacity = vp->curOpacity();
        m_curScale = vp->curScale();
        m_accent = vp->accentQColor();
        m_showClusterColors = vp->showClusterColors() || vp->organizerMode();
        m_showClusterBubbles = vp->showClusterBubbles() && m_snakeNodes.empty();
        m_showAllSnakes = vp->showAllSnakes() && m_snakeNodes.empty();
        m_customAxesActive = vp->customAxesActive();
        m_yaw = vp->cameraYaw();
        m_pitch = vp->cameraPitch();
        m_dist = vp->cameraDist();
        m_target = vp->cameraTarget();
        m_hoveredIndex = vp->hoveredIndex();
        m_hoveredSectionIndex = vp->hoveredSectionIndex();
        m_prevHoveredIndex = vp->prevHoveredIndex();
        m_highlightedClusterId = vp->highlightedClusterId();
        m_hoverAnim = vp->hoverAnim();
        m_prevHoverAnim = vp->prevHoverAnim();
        m_snakeUnfurl = vp->snakeUnfurlAnim();
        m_hoverFlipFrameIdx = vp->hoverFlipFrameIndex();
        m_hoverScrubPos = vp->hoverScrubPos();

        if (vp->thumbnailVersion() != m_uploadedThumbVersion) {
            m_pendingThumbs = vp->pendingThumbnails();
            m_uploadedThumbVersion = vp->thumbnailVersion();
            m_thumbsDirty = true;
        }
        if (vp->snakeThumbVersion() != m_uploadedSnakeThumbVersion) {
            m_pendingSnakeThumbs = vp->pendingSnakeThumbnails();
            m_uploadedSnakeThumbVersion = vp->snakeThumbVersion();
            m_snakeThumbsDirty = true;
        }
        if (vp->hoverFlipVersion() != m_uploadedHoverFlipVersion) {
            m_pendingHoverFlip = vp->pendingHoverFlipFrames();
            m_uploadedHoverFlipVersion = vp->hoverFlipVersion();
            m_hoverFlipDirty = true;
        }
    }

    void render() override {
        if (!m_initialized)
            initGl();
        if (!m_glReady)
            return;

        if (m_thumbsDirty) {
            uploadTextureArray(m_texArray, m_pendingThumbs);
            m_thumbsDirty = false;
        }
        if (m_snakeThumbsDirty) {
            uploadTextureArray(m_snakeTexArray, m_pendingSnakeThumbs);
            m_snakeThumbsDirty = false;
        }
        if (m_hoverFlipDirty) {
            if (!m_pendingHoverFlip.empty()) {
                m_hoverFlipCount = static_cast<int>(m_pendingHoverFlip.size());
                uploadTextureArray(m_hoverFlipTexArray, m_pendingHoverFlip);
            } else {
                m_hoverFlipCount = 0;
            }
            m_hoverFlipDirty = false;
        }

        const QSize sz = framebufferObject()->size();
        const float aspect = sz.height() > 0 ? float(sz.width()) / float(sz.height()) : 1.0f;

        glViewport(0, 0, sz.width(), sz.height());
        glClearColor(0.043f, 0.047f, 0.063f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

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
        glEnable(GL_DEPTH_TEST);
        glDepthMask(GL_FALSE);

        // 1. Subtle 3D floor grid + optional Custom Axes coordinate frame
        m_lineProg.bind();
        m_lineProg.setUniformValue("uVP", vpMat);
        m_gridVao.bind();
        glDrawArrays(GL_LINES, 0, m_gridVertexCount);
        m_gridVao.release();

        // 2. Dynamic lines: Custom 3D Axes + optional ambient 4D snakes + active blown-up 4D snake spline
        std::vector<float> dynLines;
        auto pushLine = [&](const QVector3D &a, const QVector3D &b, const QColor &col, float alpha) {
            dynLines.insert(dynLines.end(), {
                a.x(), a.y(), a.z(), float(col.redF()), float(col.greenF()), float(col.blueF()), alpha,
                b.x(), b.y(), b.z(), float(col.redF()), float(col.greenF()), float(col.blueF()), alpha
            });
        };

        if (m_customAxesActive) {
            const float ext = 1.02f;
            const QColor colX("#fb923c"); // warm amber/coral X
            const QColor colY("#34d399"); // emerald Y
            const QColor colZ("#38bdf8"); // sky Z

            // Main X, Y, Z coordinate axes through the origin
            pushLine(QVector3D(-ext, 0.0f, 0.0f), QVector3D(ext, 0.0f, 0.0f), colX, 0.72f);
            pushLine(QVector3D(0.0f, -ext, 0.0f), QVector3D(0.0f, ext, 0.0f), colY, 0.72f);
            pushLine(QVector3D(0.0f, 0.0f, -ext), QVector3D(0.0f, 0.0f, ext), colZ, 0.72f);

            // Subtle arrowheads at positive tips
            const float ah = 0.045f;
            pushLine(QVector3D(ext, 0.0f, 0.0f), QVector3D(ext - ah, ah * 0.6f, 0.0f), colX, 0.80f);
            pushLine(QVector3D(ext, 0.0f, 0.0f), QVector3D(ext - ah, -ah * 0.6f, 0.0f), colX, 0.80f);
            pushLine(QVector3D(0.0f, ext, 0.0f), QVector3D(ah * 0.6f, ext - ah, 0.0f), colY, 0.80f);
            pushLine(QVector3D(0.0f, ext, 0.0f), QVector3D(-ah * 0.6f, ext - ah, 0.0f), colY, 0.80f);
            pushLine(QVector3D(0.0f, 0.0f, ext), QVector3D(ah * 0.6f, 0.0f, ext - ah), colZ, 0.80f);
            pushLine(QVector3D(0.0f, 0.0f, ext), QVector3D(-ah * 0.6f, 0.0f, ext - ah), colZ, 0.80f);

            // Tick marks at -0.5 and +0.5 along each axis
            const float tk = 0.025f;
            for (float v : {-0.5f, 0.5f}) {
                pushLine(QVector3D(v, -tk, 0.0f), QVector3D(v, tk, 0.0f), colX, 0.45f);
                pushLine(QVector3D(-tk, v, 0.0f), QVector3D(tk, v, 0.0f), colY, 0.45f);
                pushLine(QVector3D(-tk, 0.0f, v), QVector3D(tk, 0.0f, v), colZ, 0.45f);
            }
        }

        if (m_showAllSnakes) {
            // Subtle time-gradient 4D snake trails for every video in the library
            for (const auto &sp : m_ambientSnakes) {
                int m = static_cast<int>(sp.points.size());
                if (m < 2) continue;
                for (int i = 0; i + 1 < m; ++i) {
                    const QVector3D &p0 = sp.points[std::max(0, i - 1)];
                    const QVector3D &p1 = sp.points[i];
                    const QVector3D &p2 = sp.points[i + 1];
                    const QVector3D &p3 = sp.points[std::min(m - 1, i + 2)];
                    constexpr int sub = 6;
                    QVector3D prev = p1;
                    for (int k = 1; k <= sub; ++k) {
                        float u = float(k) / float(sub);
                        QVector3D cur = catmullRom(p0, p1, p2, p3, u);
                        float tNorm = (float(i) + u) / float(m - 1);
                        pushLine(prev, cur, snakeTimeColor(tNorm), 0.42f);
                        prev = cur;
                    }
                }
            }
        }

        if (m_snakeNodes.size() >= 2) {
            // Bright glowing Catmull-Rom spline for the blown-up 4D snake!
            int m = static_cast<int>(m_snakeNodes.size());
            for (int i = 0; i + 1 < m; ++i) {
                const QVector3D &p0 = m_snakeNodes[std::max(0, i - 1)].pos;
                const QVector3D &p1 = m_snakeNodes[i].pos;
                const QVector3D &p2 = m_snakeNodes[i + 1].pos;
                const QVector3D &p3 = m_snakeNodes[std::min(m - 1, i + 2)].pos;
                constexpr int sub = 12;
                QVector3D prev = p1;
                for (int k = 1; k <= sub; ++k) {
                    float u = float(k) / float(sub);
                    QVector3D cur = catmullRom(p0, p1, p2, p3, u);
                    float tNorm = (float(i) + u) / float(m - 1);
                    QColor c = snakeTimeColor(tNorm);
                    pushLine(prev, cur, c, 0.95f);
                    // Thickened parallel offset for visual weight on HiDPI screens
                    pushLine(prev + up * 0.004f, cur + up * 0.004f, c, 0.55f);
                    pushLine(prev - up * 0.004f, cur - up * 0.004f, c, 0.55f);
                    prev = cur;
                }
            }
        }

        if (!dynLines.empty()) {
            m_dynLineVao.bind();
            m_dynLineVbo.bind();
            m_dynLineVbo.allocate(dynLines.data(), static_cast<int>(dynLines.size() * sizeof(float)));
            glDrawArrays(GL_LINES, 0, static_cast<int>(dynLines.size() / 7));
            m_dynLineVbo.release();
            m_dynLineVao.release();
        }
        m_lineProg.release();

        // 2b. Volumetric diffuse color blobs for GMM+AIC clusters (organic soft nebula clouds!)
        if (m_showClusterBubbles && !m_clusterBubbles.empty()) {
            glDepthMask(GL_FALSE);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE); // smooth additive cosmic nebula glow
            m_blobProg.bind();
            m_blobProg.setUniformValue("uVP", vpMat);
            m_blobProg.setUniformValue("uCamRight", right);
            m_blobProg.setUniformValue("uCamUp", up);
            m_quadVao.bind();

            auto drawPuff = [&](const QVector3D &center, float radius, const QColor &col, float alpha) {
                m_blobProg.setUniformValue("uCenter", center);
                m_blobProg.setUniformValue("uRadius", radius);
                m_blobProg.setUniformValue("uColor", QVector4D(col.redF(), col.greenF(), col.blueF(), alpha));
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            };

            QHash<int, int> countByCluster;
            for (const auto &cb : m_clusterBubbles)
                countByCluster.insert(cb.clusterId, std::max(1, cb.memberCount));

            // Soft central nebula core per cluster (brightens dramatically when hovering that cluster pill!)
            for (const auto &cb : m_clusterBubbles) {
                QColor c = clusterPaletteColor(cb.clusterId);
                float boost = (m_highlightedClusterId < 0)
                    ? 1.0f
                    : (cb.clusterId == m_highlightedClusterId ? 1.85f : 0.20f);
                float coreR = std::clamp(cb.radius * (cb.clusterId == m_highlightedClusterId ? 1.24f : 1.12f), 0.30f, 0.96f);
                drawPuff(cb.center, coreR, c, std::min(0.42f, 0.21f * boost));
                // Inner warm halo
                drawPuff(cb.center, coreR * 0.55f, c, std::min(0.32f, 0.14f * boost));
            }

            // Soft member-hugging puffs so elongated / crescent clusters wrap organically!
            for (const auto &node : m_nodes) {
                if (node.clusterId < 0)
                    continue;
                int mCnt = countByCluster.value(node.clusterId, 1);
                QColor c = clusterPaletteColor(node.clusterId);
                float boost = (m_highlightedClusterId < 0)
                    ? 1.0f
                    : (node.clusterId == m_highlightedClusterId ? 1.75f : 0.18f);
                float puffR = std::clamp(0.17f + 0.15f / std::sqrt(float(mCnt)), 0.17f, 0.34f);
                float puffA = std::clamp(0.26f / std::sqrt(float(mCnt)) * boost, 0.015f, 0.22f);
                drawPuff(node.pos, puffR, c, puffA);
            }

            m_quadVao.release();
            m_blobProg.release();
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        }

        // 3. Library thumbnails (recede gently when a video is blown up into its 4D snake)
        const bool snakeActive = !m_snakeNodes.empty();
        if (!m_nodes.empty() && m_texArray != 0) {
            std::vector<int> order;
            order.reserve(m_nodes.size());
            for (int i = 0; i < static_cast<int>(m_nodes.size()); ++i) {
                if (i != m_hoveredIndex)
                    order.push_back(i);
            }
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                return (m_nodes[a].pos - eye).lengthSquared() > (m_nodes[b].pos - eye).lengthSquared();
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

                float densityScale = (m_nodes.size() > 80) ? 0.068f : (m_nodes.size() > 25 ? 0.085f : 0.105f);
                float h = densityScale * baseScale * extraScale;
                float w = h * n.aspect;

                QColor border(48, 54, 68, 190);
                float borderWidth = 0.025f;
                float glow = 0.0f;

                if (n.isSelected) {
                    border = m_accent; borderWidth = 0.055f; glow = 0.45f;
                } else if (isHovered) {
                    border = m_accent; borderWidth = 0.045f; glow = 0.65f;
                } else if (n.isMatch) {
                    border = m_accent; borderWidth = 0.040f; glow = 0.35f;
                } else if (m_showClusterColors && n.clusterId >= 0) {
                    border = clusterPaletteColor(n.clusterId);
                    borderWidth = 0.030f;
                }

                m_cardProg.setUniformValue("uCenter", n.pos);
                m_cardProg.setUniformValue("uHalfSize", QVector2D(w, h));
                m_cardProg.setUniformValue("uLayer", float(std::max(n.texLayer, 0)));
                m_cardProg.setUniformValue("uSaturation", sat);
                m_cardProg.setUniformValue("uOpacity", alpha);
                m_cardProg.setUniformValue("uBorderColor", QVector4D(border.redF(), border.greenF(), border.blueF(), border.alphaF()));
                m_cardProg.setUniformValue("uBorderWidth", borderWidth);
                m_cardProg.setUniformValue("uGlow", glow);
                m_cardProg.setUniformValue("uScrubPos", -1.0f);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            };

            glDepthMask(snakeActive ? GL_FALSE : GL_TRUE);
            for (int idx : order) {
                float extra = 1.0f;
                if (!snakeActive && idx == m_prevHoveredIndex && m_prevHoverAnim > 0.01f)
                    extra = 1.0f + 1.75f * m_prevHoverAnim;
                drawNode(idx, extra, false, false);
            }

            if (!snakeActive && m_hoveredIndex >= 0 && m_hoveredIndex < static_cast<int>(m_nodes.size())) {
                glDisable(GL_DEPTH_TEST);
                const bool useFlipbook = (m_hoverFlipTexArray != 0 && m_hoverFlipCount >= 2 &&
                                          m_hoverFlipFrameIdx >= 0 && m_hoverFlipFrameIdx < m_hoverFlipCount);
                if (useFlipbook) {
                    // Swap to the hovered video's cached 4D-snake section frames for live flipbook/scrub preview!
                    glBindTexture(GL_TEXTURE_2D_ARRAY, m_hoverFlipTexArray);
                    const auto &n = m_nodes[m_hoveredIndex];
                    float baseScale = (m_hoveredIndex < static_cast<int>(m_curScale.size())) ? m_curScale[m_hoveredIndex] : n.targetScale;
                    float densityScale = (m_nodes.size() > 80) ? 0.068f : (m_nodes.size() > 25 ? 0.085f : 0.105f);
                    float h = densityScale * baseScale * (1.0f + 1.85f * m_hoverAnim);
                    float w = h * n.aspect;
                    m_cardProg.setUniformValue("uCenter", n.pos);
                    m_cardProg.setUniformValue("uHalfSize", QVector2D(w, h));
                    m_cardProg.setUniformValue("uLayer", float(m_hoverFlipFrameIdx));
                    m_cardProg.setUniformValue("uSaturation", 1.0f);
                    m_cardProg.setUniformValue("uOpacity", 1.0f);
                    m_cardProg.setUniformValue("uBorderColor", QVector4D(m_accent.redF(), m_accent.greenF(), m_accent.blueF(), 1.0f));
                    m_cardProg.setUniformValue("uBorderWidth", 0.045f);
                    m_cardProg.setUniformValue("uGlow", 0.65f);
                    m_cardProg.setUniformValue("uScrubPos", m_hoverScrubPos);
                    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                    glBindTexture(GL_TEXTURE_2D_ARRAY, m_texArray);
                } else {
                    drawNode(m_hoveredIndex, 1.0f + 1.85f * m_hoverAnim, true, true);
                }
                glEnable(GL_DEPTH_TEST);
            }

            m_quadVao.release();
            glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
            m_cardProg.release();
        }

        // 4. Active blown-up 4D Snake frame-section thumbnails!
        if (snakeActive && m_snakeTexArray != 0) {
            std::vector<int> sOrder;
            sOrder.reserve(m_snakeNodes.size());
            for (int i = 0; i < static_cast<int>(m_snakeNodes.size()); ++i) {
                if (i != m_hoveredSectionIndex)
                    sOrder.push_back(i);
            }
            std::sort(sOrder.begin(), sOrder.end(), [&](int a, int b) {
                return (m_snakeNodes[a].pos - eye).lengthSquared() > (m_snakeNodes[b].pos - eye).lengthSquared();
            });

            m_cardProg.bind();
            m_cardProg.setUniformValue("uVP", vpMat);
            m_cardProg.setUniformValue("uCamRight", right);
            m_cardProg.setUniformValue("uCamUp", up);
            m_cardProg.setUniformValue("uTexArray", 0);
            glActiveTexture(GL_TEXTURE0);
            glBindTexture(GL_TEXTURE_2D_ARRAY, m_snakeTexArray);
            m_quadVao.bind();

            auto drawSection = [&](int sIdx, float extraScale, bool isHovered) {
                const auto &sn = m_snakeNodes[sIdx];
                float h = 0.095f * extraScale * (0.45f + 0.55f * m_snakeUnfurl);
                float w = h * sn.aspect;
                QColor border = isHovered ? m_accent : snakeTimeColor(sn.timeNorm);

                m_cardProg.setUniformValue("uCenter", sn.pos);
                m_cardProg.setUniformValue("uHalfSize", QVector2D(w, h));
                m_cardProg.setUniformValue("uLayer", float(std::max(sn.texLayer, 0)));
                m_cardProg.setUniformValue("uSaturation", 1.0f);
                m_cardProg.setUniformValue("uOpacity", 1.0f);
                m_cardProg.setUniformValue("uBorderColor", QVector4D(border.redF(), border.greenF(), border.blueF(), 1.0f));
                m_cardProg.setUniformValue("uBorderWidth", isHovered ? 0.052f : 0.042f);
                m_cardProg.setUniformValue("uGlow", isHovered ? 0.70f : 0.35f);
                m_cardProg.setUniformValue("uScrubPos", -1.0f);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            };

            glDepthMask(GL_TRUE);
            for (int sIdx : sOrder)
                drawSection(sIdx, 1.0f, false);

            if (m_hoveredSectionIndex >= 0 && m_hoveredSectionIndex < static_cast<int>(m_snakeNodes.size())) {
                glDisable(GL_DEPTH_TEST);
                drawSection(m_hoveredSectionIndex, 1.0f + 1.65f * m_hoverAnim, true);
                glEnable(GL_DEPTH_TEST);
            }

            m_quadVao.release();
            glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
            m_cardProg.release();
        }

        glDepthMask(GL_TRUE);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_BLEND);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindVertexArray(0);
        glUseProgram(0);
        QQuickOpenGLUtils::resetOpenGLState();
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
            uniform float uScrubPos;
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
                col *= mix(0.88, 1.0, smoothstep(0.0, 0.25, 1.0 - vUv.y));

                // Live hover flipbook scrub bar along the bottom edge of the hovered card
                if (uScrubPos >= 0.0 && vUv.y > 0.92 && vUv.y < 0.97 && vUv.x > 0.03 && vUv.x < 0.97) {
                    float trackNorm = (vUv.x - 0.03) / 0.94;
                    col = (trackNorm <= uScrubPos) ? uBorderColor.rgb : mix(col, vec3(0.05), 0.65);
                }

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

        const char *blobVS = R"GLSL(
            #version 330 core
            layout(location = 0) in vec2 aCorner;
            uniform mat4 uVP;
            uniform vec3 uCenter;
            uniform vec3 uCamRight;
            uniform vec3 uCamUp;
            uniform float uRadius;
            out vec2 vLocal;
            void main() {
                vec3 worldPos = uCenter + uCamRight * (aCorner.x * uRadius) + uCamUp * (aCorner.y * uRadius);
                vLocal = aCorner;
                gl_Position = uVP * vec4(worldPos, 1.0);
            }
        )GLSL";

        const char *blobFS = R"GLSL(
            #version 330 core
            in vec2 vLocal;
            uniform vec4 uColor;
            out vec4 fragColor;
            void main() {
                float r2 = dot(vLocal, vLocal);
                if (r2 >= 1.0) discard;
                float r = sqrt(r2);
                float feather = smoothstep(1.0, 0.18, r);
                float density = exp(-2.8 * r2) * feather;
                vec3 rgb = mix(uColor.rgb, uColor.rgb * 1.22 + vec3(0.05), exp(-5.2 * r2) * 0.42);
                fragColor = vec4(rgb, density * uColor.a);
            }
        )GLSL";

        if (!m_blobProg.addShaderFromSourceCode(QOpenGLShader::Vertex, blobVS) ||
            !m_blobProg.addShaderFromSourceCode(QOpenGLShader::Fragment, blobFS) ||
            !m_blobProg.link()) {
            std::fprintf(stderr, "Nebula blob shader error: %s\n", qPrintable(m_blobProg.log()));
            return;
        }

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

        // Dynamic line VAO/VBO for 4D snake splines + GMM cluster envelopes
        m_dynLineVao.create();
        m_dynLineVao.bind();
        m_dynLineVbo.create();
        m_dynLineVbo.setUsagePattern(QOpenGLBuffer::DynamicDraw);
        m_dynLineVbo.bind();
        m_dynLineVbo.allocate(1024);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 7 * sizeof(float), nullptr);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, 7 * sizeof(float), reinterpret_cast<void *>(3 * sizeof(float)));
        m_dynLineVbo.release();
        m_dynLineVao.release();

        m_glReady = true;
    }

    void uploadTextureArray(GLuint &texId, std::vector<QImage> &imgs) {
        if (texId) {
            glDeleteTextures(1, &texId);
            texId = 0;
        }
        int layers = std::max(1, static_cast<int>(imgs.size()));
        glGenTextures(1, &texId);
        glBindTexture(GL_TEXTURE_2D_ARRAY, texId);
        glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, kThumbW, kThumbH, layers, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D_ARRAY, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);

        QImage fallback(kThumbW, kThumbH, QImage::Format_RGBA8888);
        fallback.fill(QColor(30, 34, 44));

        for (int i = 0; i < layers; ++i) {
            QImage img = (i < static_cast<int>(imgs.size()) && !imgs[i].isNull())
                ? imgs[i].scaled(kThumbW, kThumbH, Qt::IgnoreAspectRatio, Qt::SmoothTransformation)
                         .convertToFormat(QImage::Format_RGBA8888)
                : fallback;
            glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, i, kThumbW, kThumbH, 1, GL_RGBA, GL_UNSIGNED_BYTE, img.constBits());
        }
        glGenerateMipmap(GL_TEXTURE_2D_ARRAY);
        glBindTexture(GL_TEXTURE_2D_ARRAY, 0);
        imgs.clear();
    }

    bool m_initialized = false;
    bool m_glReady = false;
    QOpenGLShaderProgram m_lineProg;
    QOpenGLShaderProgram m_cardProg;
    QOpenGLShaderProgram m_blobProg;
    QOpenGLVertexArrayObject m_quadVao, m_gridVao, m_dynLineVao;
    QOpenGLBuffer m_quadVbo, m_gridVbo, m_dynLineVbo;
    GLuint m_texArray = 0;
    GLuint m_snakeTexArray = 0;
    GLuint m_hoverFlipTexArray = 0;
    int m_hoverFlipCount = 0;
    int m_gridVertexCount = 0;

    std::vector<ViewportNode> m_nodes;
    std::vector<SnakeSectionNode> m_snakeNodes;
    std::vector<AmbientSnakePath> m_ambientSnakes;
    std::vector<ClusterBubble> m_clusterBubbles;
    std::vector<float> m_curSat, m_curOpacity, m_curScale;
    std::vector<QImage> m_pendingThumbs, m_pendingSnakeThumbs, m_pendingHoverFlip;
    uint64_t m_uploadedThumbVersion = 0;
    uint64_t m_uploadedSnakeThumbVersion = 0;
    uint64_t m_uploadedHoverFlipVersion = 0;
    bool m_thumbsDirty = false;
    bool m_snakeThumbsDirty = false;
    bool m_hoverFlipDirty = false;

    QColor m_accent = QColor("#FFD60A");
    bool m_showClusterColors = true;
    bool m_showClusterBubbles = true;
    bool m_showAllSnakes = false;
    bool m_customAxesActive = false;
    float m_yaw = 0.55f, m_pitch = 0.34f, m_dist = 2.85f;
    QVector3D m_target;
    int m_hoveredIndex = -1, m_hoveredSectionIndex = -1, m_prevHoveredIndex = -1;
    int m_highlightedClusterId = -1;
    int m_hoverFlipFrameIdx = -1;
    float m_hoverScrubPos = -1.0f;
    float m_hoverAnim = 0.0f, m_prevHoverAnim = 0.0f, m_snakeUnfurl = 1.0f;
};

} // namespace

// ============================================================================
// NebulaViewport QQuickFramebufferObject
// ============================================================================

NebulaViewport::NebulaViewport(QQuickItem *parent) : QQuickFramebufferObject(parent) {
    setMirrorVertically(true);
    setAcceptHoverEvents(true);
    setAcceptedMouseButtons(Qt::LeftButton | Qt::RightButton | Qt::MiddleButton);

    m_animTimer.setInterval(16);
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
        connect(m_backend, &Backend::snakeChanged, this, &NebulaViewport::syncSnakeFromBackend);
        connect(m_backend, &Backend::clustersChanged, this, &NebulaViewport::syncClustersFromBackend);
        connect(m_backend, &Backend::layoutModeChanged, this, [this]() {
            updateAxisLabels();
            update();
        });
        syncFromBackend();
        syncClustersFromBackend();
        syncSnakeFromBackend();
        updateAxisLabels();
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

void NebulaViewport::setShowClusterBubbles(bool v) {
    if (m_showClusterBubbles != v) {
        m_showClusterBubbles = v;
        emit showClusterBubblesChanged();
        updateClusterBadges();
        update();
    }
}

void NebulaViewport::setShowAllSnakes(bool v) {
    if (m_showAllSnakes != v) {
        m_showAllSnakes = v;
        emit showAllSnakesChanged();
        update();
    }
}

void NebulaViewport::setHighlightedClusterId(int id) {
    if (m_highlightedClusterId == id)
        return;
    m_highlightedClusterId = id;
    emit highlightedClusterIdChanged();
    syncHighlightsFromBackend();
    update();
}

void NebulaViewport::geometryChange(const QRectF &newGeometry, const QRectF &oldGeometry) {
    QQuickFramebufferObject::geometryChange(newGeometry, oldGeometry);
    updateClusterBadges();
    updateAxisLabels();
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

void NebulaViewport::focusNode(int index) {
    if (index < 0 || index >= static_cast<int>(m_nodes.size()))
        return;
    m_targetFocus = m_nodes[index].targetPos;
    m_targetDist = 1.35f;
    startAnim();
}

void NebulaViewport::loadHoverFlipbookForNode(int index) {
    m_hoverFlipFrames.clear();
    m_hoverFlipFrameCount = 0;
    m_hoverFlipFrameIdx = -1;
    m_hoverFlipPhase = 0.0f;
    m_hoverScrubPos = -1.0f;
    m_hoverManualScrub = false;

    if (!m_backend || index < 0 || index >= static_cast<int>(m_backend->items().size())) {
        ++m_hoverFlipVersion;
        return;
    }
    const auto &secs = m_backend->items()[index].sections;
    if (secs.size() < 2) {
        ++m_hoverFlipVersion;
        return;
    }
    m_hoverFlipFrames.reserve(secs.size());
    for (const auto &s : secs) {
        QImage img;
        if (!s.thumbnailJpg.isEmpty() && img.loadFromData(s.thumbnailJpg))
            m_hoverFlipFrames.push_back(std::move(img));
    }
    m_hoverFlipFrameCount = static_cast<int>(m_hoverFlipFrames.size());
    if (m_hoverFlipFrameCount >= 2) {
        m_hoverFlipFrameIdx = 0;
        m_hoverScrubPos = 0.0f;
    }
    ++m_hoverFlipVersion;
}

void NebulaViewport::focusSnake() {
    if (m_snakeNodes.empty())
        return;
    QVector3D sum(0, 0, 0);
    for (const auto &sn : m_snakeNodes)
        sum += sn.pos;
    m_targetFocus = sum / float(m_snakeNodes.size());
    float maxR = 0.35f;
    for (const auto &sn : m_snakeNodes)
        maxR = std::max(maxR, (sn.pos - m_targetFocus).length());
    m_targetDist = std::clamp(maxR * 3.1f + 0.7f, 1.35f, 3.2f);
    startAnim();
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

    // Remember previous 3D positions by mediaId for smooth 60 FPS morph transitions
    // and skip re-uploading GPU thumbnail textures when the exact same set of items is already loaded!
    QHash<int64_t, QVector3D> prevPos;
    prevPos.reserve(static_cast<int>(m_nodes.size()));
    bool sameMediaIds = (static_cast<int>(m_nodes.size()) == n && n > 0);
    for (int i = 0; i < static_cast<int>(m_nodes.size()); ++i) {
        prevPos.insert(m_nodes[i].mediaId, m_nodes[i].pos);
        if (sameMediaIds && m_nodes[i].mediaId != items[i].id)
            sameMediaIds = false;
    }

    m_nodes.resize(n);
    if (!sameMediaIds)
        m_thumbnails.resize(n);
    m_curSat.resize(n, 1.0f);
    m_curOpacity.resize(n, 0.96f);
    m_curScale.resize(n, 1.0f);
    m_ambientSnakes.clear();
    m_ambientSnakes.reserve(n);

    bool anyPosMoved = false;
    for (int i = 0; i < n; ++i) {
        const auto &it = items[i];
        auto &node = m_nodes[i];
        node.mediaId = it.id;
        QVector3D tgt(it.posX, it.posY, it.posZ);
        node.targetPos = tgt;
        auto pit = prevPos.constFind(it.id);
        if (pit != prevPos.constEnd()) {
            node.pos = pit.value();
            if ((node.pos - tgt).lengthSquared() > 1e-6f)
                anyPosMoved = true;
        } else {
            node.pos = tgt;
        }
        node.aspect = (it.width > 0 && it.height > 0)
            ? std::clamp(float(it.width) / float(it.height), 0.6f, 2.1f)
            : (16.0f / 9.0f);
        node.clusterId = it.clusterId;
        node.texLayer = i;

        if (!sameMediaIds) {
            QImage img;
            if (!it.thumbnailJpg.isEmpty())
                img.loadFromData(it.thumbnailJpg);
            m_thumbnails[i] = img;
        }

        if (it.sections.size() >= 2) {
            AmbientSnakePath path;
            path.clusterId = it.clusterId;
            path.points.reserve(it.sections.size());
            for (const auto &sec : it.sections)
                path.points.emplace_back(sec.posX, sec.posY, sec.posZ);
            m_ambientSnakes.push_back(std::move(path));
        }
    }

    if (!sameMediaIds)
        ++m_thumbVersion;
    m_hoveredIndex = -1;
    m_hoveredSectionIndex = -1;
    m_prevHoveredIndex = -1;
    syncClustersFromBackend();
    syncHighlightsFromBackend();
    updateAxisLabels();
    if (anyPosMoved)
        startAnim();
    else
        update();
}

void NebulaViewport::syncClustersFromBackend() {
    if (!m_backend)
        return;
    const auto &cls = m_backend->clusters();
    QHash<int, std::pair<QVector3D, float>> prevCenters;
    for (const auto &old : m_clusterBubbles)
        prevCenters.insert(old.clusterId, {old.center, old.radius});

    m_clusterBubbles.clear();
    m_clusterBubbles.reserve(cls.size());
    bool anyMoved = false;
    for (const auto &c : cls) {
        ClusterBubble cb;
        cb.clusterId = c.clusterId;
        cb.label = c.label;
        cb.memberCount = c.memberCount;
        cb.targetCenter = QVector3D(c.centerX, c.centerY, c.centerZ);
        cb.targetRadius = c.radius;
        auto pit = prevCenters.constFind(c.clusterId);
        if (pit != prevCenters.constEnd()) {
            cb.center = pit.value().first;
            cb.radius = pit.value().second;
            if ((cb.center - cb.targetCenter).lengthSquared() > 1e-6f ||
                std::fabs(cb.radius - cb.targetRadius) > 1e-4f)
                anyMoved = true;
        } else {
            cb.center = cb.targetCenter;
            cb.radius = cb.targetRadius;
        }
        m_clusterBubbles.push_back(std::move(cb));
    }
    updateClusterBadges();
    if (anyMoved)
        startAnim();
    else
        update();
}

void NebulaViewport::syncSnakeFromBackend() {
    if (!m_backend)
        return;

    int idx = m_backend->inspectedIndex();
    m_snakeNodes.clear();
    m_snakeThumbnails.clear();
    m_hoveredSectionIndex = -1;

    if (idx >= 0 && idx < static_cast<int>(m_backend->items().size())) {
        const auto &it = m_backend->items()[idx];
        const float aspect = (it.width > 0 && it.height > 0)
            ? std::clamp(float(it.width) / float(it.height), 0.6f, 2.1f)
            : (16.0f / 9.0f);
        m_snakeOrigin = QVector3D(it.posX, it.posY, it.posZ);
        const int sCount = static_cast<int>(it.sections.size());
        m_snakeNodes.resize(sCount);
        m_snakeThumbnails.resize(sCount);
        for (int s = 0; s < sCount; ++s) {
            const auto &sec = it.sections[s];
            auto &sn = m_snakeNodes[s];
            sn.sectionIndex = sec.sectionIndex;
            sn.pos = QVector3D(sec.posX, sec.posY, sec.posZ);
            sn.aspect = aspect;
            sn.timeNorm = (sCount > 1) ? float(s) / float(sCount - 1) : 0.0f;
            sn.texLayer = s;

            QImage img;
            if (!sec.thumbnailJpg.isEmpty())
                img.loadFromData(sec.thumbnailJpg);
            m_snakeThumbnails[s] = img;
        }
        m_snakeUnfurl = 0.05f;
        ++m_snakeThumbVersion;
        focusSnake();
    } else {
        m_snakeUnfurl = 1.0f;
    }

    syncHighlightsFromBackend();
    updateClusterBadges();
    startAnim();
}

void NebulaViewport::syncHighlightsFromBackend() {
    if (!m_backend)
        return;
    const auto &scores = m_backend->matchScores();
    const auto &matches = m_backend->matchFlags();
    const auto &selected = m_backend->selectedIds();
    const bool hasQuery = !m_backend->searchQuery().trimmed().isEmpty();
    const bool snakeActive = !m_snakeNodes.empty();

    for (size_t i = 0; i < m_nodes.size(); ++i) {
        auto &n = m_nodes[i];
        n.matchScore = (i < scores.size()) ? scores[i] : 0.0f;
        n.isMatch = hasQuery && (i < matches.size()) && matches[i];
        n.isSelected = selected.contains(n.mediaId);

        if (snakeActive) {
            // Gently recede surrounding library thumbnails so the blown-up 4D snake pops clearly!
            n.targetSaturation = 0.18f;
            n.targetOpacity = 0.14f;
            n.targetScale = 0.72f;
        } else if (hasQuery) {
            if (n.isMatch) {
                n.targetSaturation = 1.0f;
                n.targetOpacity = 1.0f;
                n.targetScale = 1.24f;
            } else {
                n.targetSaturation = 0.0f;
                n.targetOpacity = 0.24f;
                n.targetScale = 0.78f;
            }
        } else if (m_highlightedClusterId >= 0) {
            if (n.clusterId == m_highlightedClusterId) {
                n.targetSaturation = 1.0f;
                n.targetOpacity = 1.0f;
                n.targetScale = 1.15f;
            } else {
                n.targetSaturation = 0.16f;
                n.targetOpacity = 0.24f;
                n.targetScale = 0.80f;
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

    float oldYaw = m_yaw, oldPitch = m_pitch, oldDist = m_dist;
    QVector3D oldTarget = m_target;

    smooth(m_yaw, m_targetYaw, 0.22f);
    smooth(m_pitch, m_targetPitch, 0.22f);
    smooth(m_dist, m_targetDist, 0.22f);
    float tx = m_target.x(), ty = m_target.y(), tz = m_target.z();
    smooth(tx, m_targetFocus.x(), 0.20f);
    smooth(ty, m_targetFocus.y(), 0.20f);
    smooth(tz, m_targetFocus.z(), 0.20f);
    m_target = QVector3D(tx, ty, tz);

    bool anyHover = (m_hoveredIndex >= 0 || m_hoveredSectionIndex >= 0);
    smooth(m_hoverAnim, anyHover ? 1.0f : 0.0f, 0.28f);
    smooth(m_prevHoverAnim, 0.0f, 0.25f);
    if (m_prevHoverAnim <= 0.002f)
        m_prevHoveredIndex = -1;
    if (!m_snakeNodes.empty())
        smooth(m_snakeUnfurl, 1.0f, 0.22f);

    // Live hover flipbook preview cycling (~2.4 fps) using cached 4D-snake frames!
    if (m_hoveredIndex >= 0 && m_snakeNodes.empty() && m_hoverFlipFrameCount >= 2) {
        active = true;
        if (!m_hoverManualScrub && m_hoverAnim > 0.35f) {
            m_hoverFlipPhase += 0.016f * 2.4f;
            if (m_hoverFlipPhase >= float(m_hoverFlipFrameCount))
                m_hoverFlipPhase -= float(m_hoverFlipFrameCount);
            m_hoverFlipFrameIdx = std::clamp(int(m_hoverFlipPhase), 0, m_hoverFlipFrameCount - 1);
            m_hoverScrubPos = (m_hoverFlipFrameCount > 1)
                ? float(m_hoverFlipFrameIdx) / float(m_hoverFlipFrameCount - 1)
                : 0.0f;
        }
    }

    bool anyClusterMoved = false;
    for (size_t i = 0; i < m_nodes.size(); ++i) {
        smooth(m_curSat[i], m_nodes[i].targetSaturation, 0.20f);
        smooth(m_curOpacity[i], m_nodes[i].targetOpacity, 0.20f);
        smooth(m_curScale[i], m_nodes[i].targetScale, 0.20f);
        float nx = m_nodes[i].pos.x(), ny = m_nodes[i].pos.y(), nz = m_nodes[i].pos.z();
        smooth(nx, m_nodes[i].targetPos.x(), 0.18f);
        smooth(ny, m_nodes[i].targetPos.y(), 0.18f);
        smooth(nz, m_nodes[i].targetPos.z(), 0.18f);
        m_nodes[i].pos = QVector3D(nx, ny, nz);
    }
    for (auto &cb : m_clusterBubbles) {
        QVector3D oldC = cb.center;
        float cx = cb.center.x(), cy = cb.center.y(), cz = cb.center.z();
        smooth(cx, cb.targetCenter.x(), 0.18f);
        smooth(cy, cb.targetCenter.y(), 0.18f);
        smooth(cz, cb.targetCenter.z(), 0.18f);
        smooth(cb.radius, cb.targetRadius, 0.18f);
        cb.center = QVector3D(cx, cy, cz);
        if ((cb.center - oldC).lengthSquared() > 1e-7f)
            anyClusterMoved = true;
    }

    if (anyClusterMoved ||
        std::fabs(m_yaw - oldYaw) > 1e-4f || std::fabs(m_pitch - oldPitch) > 1e-4f ||
        std::fabs(m_dist - oldDist) > 1e-4f || (m_target - oldTarget).lengthSquared() > 1e-7f) {
        updateClusterBadges();
        updateAxisLabels();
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

void NebulaViewport::updateClusterBadges() {
    QVariantList badges;
    if (m_showClusterBubbles && m_snakeNodes.empty() && width() > 10.0 && height() > 10.0) {
        const QMatrix4x4 vp = buildViewProjMatrix();
        for (const auto &cb : m_clusterBubbles) {
            QVector3D topAnchor = cb.center + QVector3D(0.0f, std::min(cb.radius, 0.48f) + 0.06f, 0.0f);
            QVector4D clip = vp * QVector4D(topAnchor, 1.0f);
            if (clip.w() <= 0.05f)
                continue;
            QVector3D ndc = clip.toVector3DAffine();
            if (ndc.z() < -1.0f || ndc.z() > 1.0f)
                continue;
            double sx = (ndc.x() * 0.5 + 0.5) * width();
            double sy = (1.0 - (ndc.y() * 0.5 + 0.5)) * height();
            if (sx < 40 || sx > width() - 40 || sy < 76 || sy > height() - 60)
                continue;
            QVariantMap m;
            m["clusterId"] = cb.clusterId;
            m["label"] = cb.label;
            m["memberCount"] = cb.memberCount;
            m["color"] = clusterPaletteColor(cb.clusterId).name();
            m["x"] = sx;
            m["y"] = sy;
            badges.append(m);
        }
    }
    m_clusterBadges = badges;
    emit clusterBadgesChanged();
}

void NebulaViewport::updateAxisLabels() {
    QVariantList labels;
    if (customAxesActive() && width() > 10.0 && height() > 10.0) {
        const QVariantMap meta = m_backend->axisMeta();
        const QMatrix4x4 vp = buildViewProjMatrix();

        auto pushEndpoint = [&](const QVector3D &worldPt, const QString &axisTag,
                                const QString &text, const QString &color, bool isPos) {
            if (text.isEmpty())
                return;
            QVector4D clip = vp * QVector4D(worldPt, 1.0f);
            if (clip.w() <= 0.05f)
                return;
            QVector3D ndc = clip.toVector3DAffine();
            if (ndc.z() < -1.0f || ndc.z() > 1.0f)
                return;
            double sx = (ndc.x() * 0.5 + 0.5) * width();
            double sy = (1.0 - (ndc.y() * 0.5 + 0.5)) * height();
            if (sx < 24 || sx > width() - 24 || sy < 70 || sy > height() - 52)
                return;
            QVariantMap m;
            m["x"] = sx;
            m["y"] = sy;
            m["axis"] = axisTag;
            m["text"] = text;
            m["color"] = color;
            m["isPositive"] = isPos;
            labels.append(m);
        };

        const float tip = 1.09f;
        const QString xTitle = meta.value("xTitle").toString();
        const QString yTitle = meta.value("yTitle").toString();
        const QString zTitle = meta.value("zTitle").toString();
        const QString xPos = meta.value("xPos").toString();
        const QString yPos = meta.value("yPos").toString();
        const QString zPos = meta.value("zPos").toString();

        pushEndpoint(QVector3D(tip, 0, 0), "X",
                     (xPos == xTitle || xPos.isEmpty()) ? ("X: " + xTitle + " →") : ("X: " + xTitle + " (" + xPos + ") →"),
                     "#fb923c", true);
        pushEndpoint(QVector3D(-tip, 0, 0), "X", meta.value("xNeg").toString(), "#fb923c", false);

        pushEndpoint(QVector3D(0, tip, 0), "Y",
                     (yPos == yTitle || yPos.isEmpty()) ? ("Y: " + yTitle + " ↑") : ("Y: " + yTitle + " (" + yPos + ") ↑"),
                     "#34d399", true);
        pushEndpoint(QVector3D(0, -tip, 0), "Y", meta.value("yNeg").toString(), "#34d399", false);

        pushEndpoint(QVector3D(0, 0, tip), "Z",
                     (zPos == zTitle || zPos.isEmpty()) ? ("Z: " + zTitle + " ↗") : ("Z: " + zTitle + " (" + zPos + ") ↗"),
                     "#38bdf8", true);
        pushEndpoint(QVector3D(0, 0, -tip), "Z", meta.value("zNeg").toString(), "#38bdf8", false);
    }
    m_axisLabels = labels;
    emit axisLabelsChanged();
}

int NebulaViewport::pickSnakeSectionAt(const QPointF &pos, QPointF *outScreenCenter) const {
    if (m_snakeNodes.empty() || width() <= 1.0 || height() <= 1.0)
        return -1;

    const QMatrix4x4 vp = buildViewProjMatrix();
    const QVector3D eye = cameraEye();
    const QVector3D forward = (m_target - eye).normalized();
    const QVector3D right = QVector3D::crossProduct(forward, QVector3D(0.0f, 1.0f, 0.0f)).normalized();
    const QVector3D up = QVector3D::crossProduct(right, forward).normalized();

    auto project = [&](const QVector3D &p, float &outZ) -> QPointF {
        QVector4D clip = vp * QVector4D(p, 1.0f);
        if (clip.w() <= 0.01f) { outZ = -1.0f; return QPointF(-9999, -9999); }
        QVector3D ndc = clip.toVector3DAffine();
        outZ = ndc.z();
        return QPointF((ndc.x() * 0.5 + 0.5) * width(), (1.0 - (ndc.y() * 0.5 + 0.5)) * height());
    };

    int bestIdx = -1;
    float bestDepth = 1e9f;
    QPointF bestScreen;

    for (int i = 0; i < static_cast<int>(m_snakeNodes.size()); ++i) {
        const auto &sn = m_snakeNodes[i];
        float z = 0.0f;
        QPointF center = project(sn.pos, z);
        if (z < -1.0f || z > 1.0f) continue;

        float extra = (i == m_hoveredSectionIndex) ? (1.0f + 1.65f * m_hoverAnim) : 1.0f;
        float h = 0.095f * extra;
        float w = h * sn.aspect;
        float dummyZ = 0.0f;
        QPointF pR = project(sn.pos + right * w, dummyZ);
        QPointF pU = project(sn.pos + up * h, dummyZ);
        double halfW = std::max(16.0, std::fabs(pR.x() - center.x()) + 5.0);
        double halfH = std::max(12.0, std::fabs(pU.y() - center.y()) + 5.0);

        if (std::fabs(pos.x() - center.x()) <= halfW && std::fabs(pos.y() - center.y()) <= halfH) {
            float effZ = (i == m_hoveredSectionIndex) ? (z - 0.05f) : z;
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

int NebulaViewport::pickNodeAt(const QPointF &pos, QPointF *outScreenCenter, QRectF *outScreenRect) const {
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
    QRectF bestRect;

    auto project = [&](const QVector3D &p, float &outZ) -> QPointF {
        QVector4D clip = vp * QVector4D(p, 1.0f);
        if (clip.w() <= 0.01f) { outZ = -1.0f; return QPointF(-9999, -9999); }
        QVector3D ndc = clip.toVector3DAffine();
        outZ = ndc.z();
        return QPointF((ndc.x() * 0.5 + 0.5) * width(), (1.0 - (ndc.y() * 0.5 + 0.5)) * height());
    };

    for (int i = 0; i < static_cast<int>(m_nodes.size()); ++i) {
        const auto &n = m_nodes[i];
        float z = 0.0f;
        QPointF center = project(n.pos, z);
        if (z < -1.0f || z > 1.0f) continue;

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
            float effZ = (i == m_hoveredIndex) ? (z - 0.05f) : z;
            if (effZ < bestDepth) {
                bestDepth = effZ;
                bestIdx = i;
                bestScreen = center;
                bestRect = QRectF(center.x() - halfW, center.y() - halfH, halfW * 2.0, halfH * 2.0);
            }
        }
    }

    if (outScreenCenter && bestIdx >= 0)
        *outScreenCenter = bestScreen;
    if (outScreenRect && bestIdx >= 0)
        *outScreenRect = bestRect;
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
        if (clip.w() <= 0.01f) continue;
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

    if (!m_snakeNodes.empty()) {
        int sIdx = pickSnakeSectionAt(pos, &screenCenter);
        if (sIdx != m_hoveredSectionIndex) {
            m_hoveredSectionIndex = sIdx;
            m_hoveredIndex = -1;
            m_hoverAnim = 0.0f;
            m_hoverScreenPos = sIdx >= 0 ? screenCenter : pos;
            setCursor(QCursor(sIdx >= 0 ? Qt::PointingHandCursor : Qt::OpenHandCursor));
            if (m_backend)
                m_backend->setHoveredSectionIndex(sIdx);
            emit hoveredChanged();
            startAnim();
        } else if (sIdx >= 0 && (screenCenter - m_hoverScreenPos).manhattanLength() > 2.0) {
            m_hoverScreenPos = screenCenter;
            emit hoveredChanged();
        }
        return;
    }

    QRectF screenRect;
    int idx = pickNodeAt(pos, &screenCenter, &screenRect);
    if (idx != m_hoveredIndex) {
        if (m_hoveredIndex >= 0) {
            m_prevHoveredIndex = m_hoveredIndex;
            m_prevHoverAnim = m_hoverAnim;
        }
        m_hoveredIndex = idx;
        m_hoveredSectionIndex = -1;
        m_hoverAnim = 0.0f;
        m_hoverCardRect = screenRect;
        m_hoverScreenPos = idx >= 0 ? screenCenter : pos;
        loadHoverFlipbookForNode(idx);
        setCursor(QCursor(idx >= 0 ? Qt::PointingHandCursor : Qt::OpenHandCursor));
        if (m_backend)
            m_backend->setHoveredIndex(idx);
        emit hoveredChanged();
        startAnim();
    } else if (idx >= 0) {
        if (screenRect.width() > 30.0 && m_hoverFlipFrameCount >= 2 && m_hoverAnim > 0.45f) {
            // Scrub directly through cached frames as cursor moves horizontally across the enlarged card
            float scrub = std::clamp(float((pos.x() - screenRect.left()) / screenRect.width()), 0.0f, 0.999f);
            m_hoverManualScrub = true;
            m_hoverScrubPos = scrub;
            m_hoverFlipFrameIdx = std::clamp(int(scrub * m_hoverFlipFrameCount), 0, m_hoverFlipFrameCount - 1);
            update();
        }
        if ((screenCenter - m_hoverScreenPos).manhattanLength() > 2.0) {
            m_hoverScreenPos = screenCenter;
            emit hoveredChanged();
        }
    }
}

void NebulaViewport::hoverLeaveEvent(QHoverEvent *) {
    if (m_hoveredIndex >= 0 || m_hoveredSectionIndex >= 0) {
        m_prevHoveredIndex = m_hoveredIndex;
        m_prevHoverAnim = m_hoverAnim;
        m_hoveredIndex = -1;
        m_hoveredSectionIndex = -1;
        m_hoverAnim = 0.0f;
        m_hoverFlipFrameCount = 0;
        m_hoverFlipFrameIdx = -1;
        m_hoverScrubPos = -1.0f;
        m_hoverManualScrub = false;
        if (m_backend) {
            m_backend->setHoveredIndex(-1);
            m_backend->setHoveredSectionIndex(-1);
        }
        emit hoveredChanged();
        startAnim();
    }
}

void NebulaViewport::mousePressEvent(QMouseEvent *event) {
    m_pressPos = event->position();
    m_lastMousePos = m_pressPos;
    m_dragButton = event->button();
    m_dragged = false;

    bool startBox = (event->button() == Qt::LeftButton) && m_snakeNodes.empty() &&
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
        if (!m_snakeNodes.empty()) {
            int sIdx = pickSnakeSectionAt(event->position());
            if (sIdx >= 0 && m_backend) {
                // Clicking any frame-section along the 4D snake jumps straight to that timestamp in video player!
                m_backend->openSnakeSection(sIdx);
            } else if (m_backend) {
                // Clicking empty space collapses the 4D snake back to the full nebula
                m_backend->closeSnakeInspection();
                resetCamera();
            }
            m_dragButton = Qt::NoButton;
            return;
        }

        int idx = pickNodeAt(event->position());
        if (idx >= 0) {
            emit nodeClicked(idx);
            if (m_backend) {
                if (m_organizerMode)
                    m_backend->toggleSelection(idx);
                else
                    // Single-click in Explorer mode blows the video up into its 4D Snake!
                    m_backend->inspectVideoSnake(idx);
            }
        }
    } else if (!m_dragged && event->button() == Qt::RightButton && m_snakeNodes.empty()) {
        int idx = pickNodeAt(event->position());
        if (idx >= 0) {
            emit nodeRightClicked(idx, event->position().x(), event->position().y());
        }
    }
    m_dragButton = Qt::NoButton;
}

void NebulaViewport::mouseDoubleClickEvent(QMouseEvent *event) {
    if (event->button() != Qt::LeftButton)
        return;
    if (!m_snakeNodes.empty()) {
        int sIdx = pickSnakeSectionAt(event->position());
        if (sIdx >= 0 && m_backend)
            m_backend->openSnakeSection(sIdx);
        else {
            if (m_backend) m_backend->closeSnakeInspection();
            resetCamera();
        }
        return;
    }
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
