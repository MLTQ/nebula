#pragma once

#include <QColor>
#include <QImage>
#include <QPointF>
#include <QQuickFramebufferObject>
#include <QRectF>
#include <QTimer>
#include <QVariantList>
#include <QVector3D>
#include <cstdint>
#include <vector>

#include "backend.h"

struct ViewportNode {
    int64_t mediaId = 0;
    QVector3D pos;
    QVector3D targetPos;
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

struct SnakeSectionNode {
    int sectionIndex = 0;
    QVector3D pos;
    float aspect = 16.0f / 9.0f;
    float timeNorm = 0.0f; // 0.0 (start) -> 1.0 (end)
    int texLayer = -1;
};

struct AmbientSnakePath {
    int clusterId = -1;
    std::vector<QVector3D> points;
};

struct ClusterBubble {
    int clusterId = 0;
    QString label;
    int memberCount = 0;
    QVector3D center;
    QVector3D targetCenter;
    float radius = 0.25f;
    float targetRadius = 0.25f;
};

// Hardware-accelerated OpenGL 3.3 Core 3D UMAP thumbnail nebula.
// Supports 4D Snake video blow-up (time-gradient 3D trajectory + frame-section thumbnails),
// optional All-Snakes trails, clickable GMM+AIC cluster bubbles + projected 2D folder pills,
// real-time search desaturation, smooth hover enlargement, and Organizer box selection.
class NebulaViewport : public QQuickFramebufferObject {
    Q_OBJECT
    Q_PROPERTY(Backend *mediaBackend READ backend WRITE setBackend NOTIFY backendChanged)
    Q_PROPERTY(QString accentColor READ accentColor WRITE setAccentColor NOTIFY accentColorChanged)
    Q_PROPERTY(bool organizerMode READ organizerMode WRITE setOrganizerMode NOTIFY organizerModeChanged)
    Q_PROPERTY(bool boxSelectMode READ boxSelectMode WRITE setBoxSelectMode NOTIFY boxSelectModeChanged)
    Q_PROPERTY(bool showClusterColors READ showClusterColors WRITE setShowClusterColors NOTIFY showClusterColorsChanged)
    Q_PROPERTY(bool showClusterBubbles READ showClusterBubbles WRITE setShowClusterBubbles NOTIFY showClusterBubblesChanged)
    Q_PROPERTY(bool showAllSnakes READ showAllSnakes WRITE setShowAllSnakes NOTIFY showAllSnakesChanged)
    Q_PROPERTY(int hoveredIndex READ hoveredIndex NOTIFY hoveredChanged)
    Q_PROPERTY(int hoveredSectionIndex READ hoveredSectionIndex NOTIFY hoveredChanged)
    Q_PROPERTY(qreal hoverScreenX READ hoverScreenX NOTIFY hoveredChanged)
    Q_PROPERTY(qreal hoverScreenY READ hoverScreenY NOTIFY hoveredChanged)
    Q_PROPERTY(bool boxSelecting READ boxSelecting NOTIFY selectionBoxChanged)
    Q_PROPERTY(QRectF selectionBox READ selectionBox NOTIFY selectionBoxChanged)
    Q_PROPERTY(QVariantList clusterBadges READ clusterBadges NOTIFY clusterBadgesChanged)
    Q_PROPERTY(QVariantList axisLabels READ axisLabels NOTIFY axisLabelsChanged)
    Q_PROPERTY(int highlightedClusterId READ highlightedClusterId WRITE setHighlightedClusterId NOTIFY highlightedClusterIdChanged)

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

    bool showClusterBubbles() const { return m_showClusterBubbles; }
    void setShowClusterBubbles(bool v);

    bool showAllSnakes() const { return m_showAllSnakes; }
    void setShowAllSnakes(bool v);

    int hoveredIndex() const { return m_hoveredIndex; }
    int hoveredSectionIndex() const { return m_hoveredSectionIndex; }
    qreal hoverScreenX() const { return m_hoverScreenPos.x(); }
    qreal hoverScreenY() const { return m_hoverScreenPos.y(); }

    bool boxSelecting() const { return m_boxSelecting; }
    QRectF selectionBox() const { return m_selectionBox; }
    QVariantList clusterBadges() const { return m_clusterBadges; }
    QVariantList axisLabels() const { return m_axisLabels; }
    bool customAxesActive() const { return m_backend && m_backend->projectionMode() == "axes"; }
    int highlightedClusterId() const { return m_highlightedClusterId; }
    void setHighlightedClusterId(int id);

    Q_INVOKABLE void resetCamera();
    Q_INVOKABLE void focusMatches();
    Q_INVOKABLE void focusNode(int index);
    Q_INVOKABLE void focusSnake();
    Q_INVOKABLE void zoomStep(qreal delta);
    Q_INVOKABLE void orbitStep(qreal dYaw, qreal dPitch);

    // Accessed by OpenGL Renderer inside synchronize()
    const std::vector<ViewportNode> &nodes() const { return m_nodes; }
    const std::vector<QImage> &pendingThumbnails() const { return m_thumbnails; }
    uint64_t thumbnailVersion() const { return m_thumbVersion; }

    const std::vector<SnakeSectionNode> &snakeNodes() const { return m_snakeNodes; }
    const std::vector<QImage> &pendingSnakeThumbnails() const { return m_snakeThumbnails; }
    uint64_t snakeThumbVersion() const { return m_snakeThumbVersion; }
    const std::vector<AmbientSnakePath> &ambientSnakes() const { return m_ambientSnakes; }
    const std::vector<ClusterBubble> &clusterBubbles() const { return m_clusterBubbles; }

    QColor accentQColor() const { return m_accentColor; }
    float cameraYaw() const { return m_yaw; }
    float cameraPitch() const { return m_pitch; }
    float cameraDist() const { return m_dist; }
    QVector3D cameraTarget() const { return m_target; }
    float hoverAnim() const { return m_hoverAnim; }
    int prevHoveredIndex() const { return m_prevHoveredIndex; }
    float prevHoverAnim() const { return m_prevHoverAnim; }
    float snakeUnfurlAnim() const { return m_snakeUnfurl; }
    const std::vector<QImage> &pendingHoverFlipFrames() const { return m_hoverFlipFrames; }
    uint64_t hoverFlipVersion() const { return m_hoverFlipVersion; }
    int hoverFlipFrameIndex() const { return m_hoverFlipFrameIdx; }
    float hoverScrubPos() const { return m_hoverScrubPos; }
    const std::vector<float> &curSat() const { return m_curSat; }
    const std::vector<float> &curOpacity() const { return m_curOpacity; }
    const std::vector<float> &curScale() const { return m_curScale; }

signals:
    void backendChanged();
    void accentColorChanged();
    void organizerModeChanged();
    void boxSelectModeChanged();
    void showClusterColorsChanged();
    void showClusterBubblesChanged();
    void showAllSnakesChanged();
    void hoveredChanged();
    void selectionBoxChanged();
    void clusterBadgesChanged();
    void axisLabelsChanged();
    void highlightedClusterIdChanged();
    void nodeClicked(int index);
    void nodeDoubleClicked(int index);
    void nodeRightClicked(int index, qreal screenX, qreal screenY);

protected:
    void geometryChange(const QRectF &newGeometry, const QRectF &oldGeometry) override;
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
    void syncSnakeFromBackend();
    void syncClustersFromBackend();
    void tickAnimation();

private:
    void startAnim();
    int pickNodeAt(const QPointF &pos, QPointF *outScreenCenter = nullptr, QRectF *outScreenRect = nullptr) const;
    int pickSnakeSectionAt(const QPointF &pos, QPointF *outScreenCenter = nullptr) const;
    void loadHoverFlipbookForNode(int index);
    void updateClusterBadges();
    void updateAxisLabels();
    QMatrix4x4 buildViewProjMatrix() const;
    QVector3D cameraEye() const;
    void selectNodesInRect(const QRectF &rect, bool additive);

    Backend *m_backend = nullptr;
    QColor m_accentColor = QColor("#FFD60A");
    bool m_organizerMode = false;
    bool m_boxSelectMode = false;
    bool m_showClusterColors = true;
    bool m_showClusterBubbles = true;
    bool m_showAllSnakes = false;

    std::vector<ViewportNode> m_nodes;
    std::vector<QImage> m_thumbnails;
    uint64_t m_thumbVersion = 0;

    std::vector<SnakeSectionNode> m_snakeNodes;
    std::vector<QImage> m_snakeThumbnails;
    uint64_t m_snakeThumbVersion = 0;
    float m_snakeUnfurl = 1.0f;
    QVector3D m_snakeOrigin{0.0f, 0.0f, 0.0f};

    std::vector<AmbientSnakePath> m_ambientSnakes;
    std::vector<ClusterBubble> m_clusterBubbles;
    QVariantList m_clusterBadges;
    QVariantList m_axisLabels;

    std::vector<float> m_curSat;
    std::vector<float> m_curOpacity;
    std::vector<float> m_curScale;

    float m_yaw = 0.55f;
    float m_pitch = 0.34f;
    float m_dist = 2.85f;
    QVector3D m_target{0.0f, 0.0f, 0.0f};

    float m_targetYaw = 0.55f;
    float m_targetPitch = 0.34f;
    float m_targetDist = 2.85f;
    QVector3D m_targetFocus{0.0f, 0.0f, 0.0f};

    int m_hoveredIndex = -1;
    int m_hoveredSectionIndex = -1;
    int m_prevHoveredIndex = -1;
    int m_highlightedClusterId = -1;
    float m_hoverAnim = 0.0f;
    float m_prevHoverAnim = 0.0f;
    std::vector<QImage> m_hoverFlipFrames;
    uint64_t m_hoverFlipVersion = 0;
    int m_hoverFlipFrameCount = 0;
    int m_hoverFlipFrameIdx = -1;
    float m_hoverFlipPhase = 0.0f;
    float m_hoverScrubPos = -1.0f;
    bool m_hoverManualScrub = false;
    QRectF m_hoverCardRect;
    QPointF m_hoverScreenPos;
    QPointF m_lastMousePos;
    QPointF m_pressPos;
    Qt::MouseButton m_dragButton = Qt::NoButton;
    bool m_dragged = false;
    bool m_boxSelecting = false;
    QRectF m_selectionBox;

    QTimer m_animTimer;
};
