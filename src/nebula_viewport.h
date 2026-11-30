#pragma once

#include <QColor>
#include <QImage>
#include <QPointF>
#include <QQuickFramebufferObject>
#include <QRectF>
#include <QTimer>
#include <QVector3D>
#include <cstdint>
#include <vector>

#include "backend.h"

struct ViewportNode {
    int64_t mediaId = 0;
    QVector3D pos;
    float aspect = 16.0f / 9.0f;
    float targetScale = 1.0f;
    float targetSaturation = 1.0f;
    float targetOpacity = 1.0f;
    float matchScore = 0.0f;
    bool isMatch = false;
    bool isSelected = false;
    int clusterId = -1;
    int texLayer = -1;
};

// Hardware-accelerated OpenGL 3.3 Core 3D UMAP thumbnail nebula.
// Displays floating camera-facing video thumbnails in 3D space with real-time
// search desaturation/dimming, smooth hover enlargement, click-to-open,
// orbit/pan/zoom navigation, and 3D box selection for Organizer mode.
class NebulaViewport : public QQuickFramebufferObject {
    Q_OBJECT
    Q_PROPERTY(Backend *mediaBackend READ backend WRITE setBackend NOTIFY backendChanged)
    Q_PROPERTY(QString accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)
    Q_PROPERTY(bool organizerMode READ organizerMode WRITE setOrganizerMode NOTIFY organizerModeChanged)
    Q_PROPERTY(bool boxSelectMode READ boxSelectMode WRITE setBoxSelectMode NOTIFY boxSelectModeChanged)
    Q_PROPERTY(bool showClusterColors READ showClusterColors WRITE setShowClusterColors NOTIFY showClusterColorsChanged)
    Q_PROPERTY(int hoveredIndex READ hoveredIndex NOTIFY hoveredChanged)
    Q_PROPERTY(qreal hoverScreenX READ hoverScreenX NOTIFY hoveredChanged)
    Q_PROPERTY(qreal hoverScreenY READ hoverScreenY NOTIFY hoveredChanged)
    Q_PROPERTY(bool boxSelecting READ boxSelecting NOTIFY selectionBoxChanged)
    Q_PROPERTY(QRectF selectionBox READ selectionBox NOTIFY selectionBoxChanged)

public:
    explicit NebulaViewport(QQuickItem *parent = nullptr);

    Renderer *createRenderer() const override;

    Backend *backend() const { return m_backend; }
    void setBackend(Backend *b);

    QString accentColor() const { return m_accentColor.name(); }
    void setAccentColor(const QString &hex);

    bool organizerMode() const { return m_organizerMode; }
    void setOrganizerMode(bool v);

    bool boxSelectMode() const { return m_boxSelectMode; }
    void setBoxSelectMode(bool v);

    bool showClusterColors() const { return m_showClusterColors; }
    void setShowClusterColors(bool v);

    int hoveredIndex() const { return m_hoveredIndex; }
    qreal hoverScreenX() const { return m_hoverScreenPos.x(); }
    qreal hoverScreenY() const { return m_hoverScreenPos.y(); }

    bool boxSelecting() const { return m_boxSelecting; }
    QRectF selectionBox() const { return m_selectionBox; }

    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void focusMatches();
    Q_INVOKABLE void zoomStep(qreal delta);
    Q_INVOKABLE void orbitStep(qreal dYaw, qreal dPitch);

    // Accessed by the OpenGL Renderer inside synchronize()
    const std::vector<ViewportNode> &nodes() const { return m_nodes; }
    const std::vector<QImage> &pendingThumbnails() const { return m_thumbnails; }
    uint64_t thumbnailVersion() const { return m_thumbVersion; }
    QColor accentQColor() const { return m_accentColor; }
    float cameraYaw() const { return m_yaw; }
    float cameraPitch() const { return m_pitch; }
    float cameraDist() const { return m_dist; }
    QVector3D cameraTarget() const { return m_target; }
    float hoverAnim() const { return m_hoverAnim; }
    int prevHoveredIndex() const { return m_prevHoveredIndex; }
    float prevHoverAnim() const { return m_prevHoverAnim; }
    const std::vector<float> &curSat() const { return m_curSat; }
    const std::vector<float> &curOpacity() const { return m_curOpacity; }
    const std::vector<float> &curScale() const { return m_curScale; }

signals:
    void backendChanged();
    void accentColorChanged();
    void organizerModeChanged();
    void boxSelectModeChanged();
    void showClusterColorsChanged();
    void hoveredChanged();
    void selectionBoxChanged();
    void nodeClicked(int index);
    void nodeDoubleClicked(int index);

protected:
    void hoverMoveEvent(QHoverEvent *event) override;
    void hoverLeaveEvent(QHoverEvent *event) override;
    void mousePressEvent(QMouseEvent *event) override;
    void mouseMoveEvent(QMouseEvent *event) override;
    void mouseReleaseEvent(QMouseEvent *event) override;
    void mouseDoubleClickEvent(QMouseEvent *event) override;
    void wheelEvent(QWheelEvent *event) override;

private slots:
    void syncFromBackend();
    void syncHighlightsFromBackend();
    void tickAnimation();

private:
    void startAnim();
    int pickNodeAt(const QPointF &pos, QPointF *outScreenCenter = nullptr) const;
    QMatrix4x4 buildViewProjMatrix() const;
    QVector3D cameraEye() const;
    void selectNodesInRect(const QRectF &rect, bool additive);

    Backend *m_backend = nullptr;
    QColor m_accentColor = QColor("#FFD60A");
    bool m_organizerMode = false;
    bool m_boxSelectMode = false;
    bool m_showClusterColors = false;

    std::vector<ViewportNode> m_nodes;
    std::vector<QImage> m_thumbnails;
    uint64_t m_thumbVersion = 0;

    // Smoothed per-node animation state
    std::vector<float> m_curSat;
    std::vector<float> m_curOpacity;
    std::vector<float> m_curScale;

    // Camera state (current + damped targets)
    float m_yaw = 0.55f;
    float m_pitch = 0.34f;
    float m_dist = 2.85f;
    QVector3D m_target{0.0f, 0.0f, 0.0f};

    float m_targetYaw = 0.55f;
    float m_targetPitch = 0.34f;
    float m_targetDist = 2.85f;
    QVector3D m_targetFocus{0.0f, 0.0f, 0.0f};

    // Hover state
    int m_hoveredIndex = -1;
    int m_prevHoveredIndex = -1;
    float m_hoverAnim = 0.0f;
    float m_prevHoverAnim = 0.0f;
    QPointF m_hoverScreenPos;
    QPointF m_lastMousePos;
    QPointF m_pressPos;
    Qt::MouseButton m_dragButton = Qt::NoButton;
    bool m_dragged = false;
    bool m_boxSelecting = false;
    QRectF m_selectionBox;

    QTimer m_animTimer;
};
