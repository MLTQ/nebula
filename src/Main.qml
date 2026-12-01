import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Nebula 1.0

ApplicationWindow {
    id: win
    width: 1280
    height: 820
    minimumWidth: 840
    minimumHeight: 540
    visible: true
    title: qsTr("Nebula")
    color: "#0b0c10"

    Material.theme: Material.Dark
    Material.accent: theme.accent
    Material.roundedScale: theme.radius

    property bool organizerMode: false
    property bool helpVisible: false
    property bool textInputFocused: searchField.activeFocus || organizerPanel.hasTextFocus || labelerPopover.hasTextFocus || axesPopover.hasTextFocus || clusterFolderView.hasTextFocus

    // Keyboard-first shortcuts
    Shortcut {
        sequence: "/"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: {
            searchField.forceActiveFocus()
            searchField.selectAll()
        }
    }
    Shortcut {
        sequence: "Escape"
        context: Qt.ApplicationShortcut
        onActivated: {
            if (win.helpVisible) {
                win.helpVisible = false
            } else if (libraryPopover.open) {
                libraryPopover.open = false
            } else if (labelerPopover.open) {
                labelerPopover.open = false
            } else if (axesPopover.open) {
                axesPopover.open = false
            } else if (backend.activeClusterId >= 0) {
                backend.closeClusterFolder()
            } else if (backend.inspectedIndex >= 0) {
                backend.closeSnakeInspection()
                viewport.resetCamera()
            } else if (searchField.activeFocus) {
                searchField.focus = false
                if (backend.searchQuery.length > 0)
                    backend.clearSearch()
            } else if (backend.searchQuery.length > 0) {
                backend.clearSearch()
            } else if (backend.selectedCount > 0) {
                backend.clearSelection()
            }
        }
    }
    Shortcut {
        sequence: "Tab"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: win.organizerMode = !win.organizerMode
    }
    Shortcut {
        sequence: "S"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: viewport.showAllSnakes = !viewport.showAllSnakes
    }
    Shortcut {
        sequence: "C"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: viewport.showClusterBubbles = !viewport.showClusterBubbles
    }
    Shortcut {
        sequence: "O"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: backend.pickAndIndexFolder()
    }
    Shortcut {
        sequence: "R"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: viewport.resetCamera()
    }
    Shortcut {
        sequence: "L"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: backend.recomputeLayoutNow()
    }
    Shortcut {
        sequence: "F"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: viewport.focusMatches()
    }
    Shortcut {
        sequence: "Space"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: {
            if (viewport.hoveredSectionIndex >= 0)
                backend.openSnakeSection(viewport.hoveredSectionIndex)
            else if (viewport.hoveredIndex >= 0)
                backend.openMedia(viewport.hoveredIndex)
            else if (backend.inspectedIndex >= 0)
                backend.openMedia(backend.inspectedIndex)
            else
                viewport.focusMatches()
        }
    }
    Shortcut {
        sequences: [StandardKey.Undo]
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused && backend.canUndo
        onActivated: backend.undoMove()
    }
    Shortcut {
        sequences: [StandardKey.Redo]
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused && backend.canRedo
        onActivated: backend.redoMove()
    }
    Shortcut {
        sequence: "?"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: win.helpVisible = !win.helpVisible
    }
    Shortcut {
        sequence: "Q"
        context: Qt.ApplicationShortcut
        enabled: !win.textInputFocused
        onActivated: Qt.quit()
    }

    Item {
        id: root
        anchors.fill: parent
        LayoutMirroring.enabled: Qt.application.layoutDirection === Qt.RightToLeft
        LayoutMirroring.childrenInherit: true

        // Full-bleed OpenGL 3D UMAP Thumbnail Nebula + 4D Snakes + GMM Cluster Envelopes
        NebulaViewport {
            id: viewport
            anchors.fill: parent
            mediaBackend: backend
            accentColor: theme.accent
            organizerMode: win.organizerMode
            boxSelectMode: organizerPanel.boxSelectActive
            showClusterColors: true

            onNodeRightClicked: (idx, sx, sy) => {
                nodeMenu.targetIndex = idx
                nodeMenu.popup(sx, sy)
            }
        }

        Menu {
            id: nodeMenu
            property int targetIndex: -1
            MenuItem {
                text: qsTr("Play Video")
                onTriggered: backend.openMedia(nodeMenu.targetIndex)
            }
            MenuItem {
                text: qsTr("Blow Up 4D Snake")
                onTriggered: backend.inspectVideoSnake(nodeMenu.targetIndex)
            }
            MenuItem {
                text: qsTr("Find Similar Videos")
                onTriggered: backend.findSimilarToMedia(nodeMenu.targetIndex)
            }
            MenuSeparator {}
            MenuItem {
                text: qsTr("Toggle Select")
                onTriggered: backend.toggleSelection(nodeMenu.targetIndex)
            }
        }

        // Clickable 3D-Projected GMM+AIC Cluster Folder Pills floating right over each cluster!
        Repeater {
            model: (backend.activeClusterId < 0 && backend.inspectedIndex < 0 && backend.searchQuery.length === 0)
                   ? viewport.clusterBadges : []

            Rectangle {
                id: badgePill
                x: Math.max(14, Math.min((win.organizerMode ? organizerPanel.x : root.width) - width - 14, modelData.x - width * 0.5))
                y: Math.max(76, Math.min(root.height - 108, modelData.y - height * 0.5))
                height: 26
                width: badgeRow.implicitWidth + 18
                radius: Math.min(13, Math.max(4, theme.radius))
                color: badgeHover.hovered ? Qt.rgba(0.11, 0.125, 0.165, 0.96) : Qt.rgba(0.068, 0.076, 0.102, 0.86)
                border.color: badgeHover.hovered ? theme.accent : Qt.alpha(modelData.color, 0.72)
                border.width: 1
                z: 10

                HoverHandler {
                    id: badgeHover
                    onHoveredChanged: {
                        if (hovered)
                            viewport.highlightedClusterId = modelData.clusterId
                        else if (viewport.highlightedClusterId === modelData.clusterId)
                            viewport.highlightedClusterId = -1
                    }
                }

                Row {
                    id: badgeRow
                    anchors.centerIn: parent
                    spacing: 6

                    Rectangle {
                        width: 8
                        height: 8
                        radius: 4
                        anchors.verticalCenter: parent.verticalCenter
                        color: modelData.color
                    }
                    Text {
                        text: modelData.label + " (" + modelData.memberCount + ")"
                        color: "#f1f5f9"
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }

                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.openClusterFolder(modelData.clusterId)
                }
            }
        }

        // Projected 3D Custom Axes Endpoint Labels (when in Custom X/Y/Z Axes mode)
        Repeater {
            model: (backend.projectionMode === "axes" && backend.activeClusterId < 0)
                   ? viewport.axisLabels : []

            Rectangle {
                x: Math.max(12, Math.min((win.organizerMode ? organizerPanel.x : root.width) - width - 12, modelData.x - width * 0.5))
                y: Math.max(74, Math.min(root.height - 96, modelData.y - height * 0.5))
                height: modelData.isPositive ? 24 : 20
                width: axTxt.implicitWidth + 14
                radius: Math.min(5, theme.radius)
                color: modelData.isPositive ? Qt.rgba(0.06, 0.07, 0.095, 0.90) : Qt.rgba(0.06, 0.07, 0.095, 0.72)
                border.color: modelData.isPositive ? modelData.color : Qt.alpha(modelData.color, 0.40)
                border.width: 1
                z: 9

                Text {
                    id: axTxt
                    anchors.centerIn: parent
                    text: modelData.text
                    color: modelData.isPositive ? modelData.color : "#94a3b8"
                    font.pixelSize: modelData.isPositive ? 11 : 10
                    font.weight: modelData.isPositive ? Font.DemiBold : Font.Normal
                }
            }
        }

        // Translucent 3D box-selection overlay (Organizer mode)
        Rectangle {
            visible: viewport.boxSelecting
            x: viewport.selectionBox.x
            y: viewport.selectionBox.y
            width: viewport.selectionBox.width
            height: viewport.selectionBox.height
            color: Qt.alpha(theme.accent, 0.16)
            border.color: theme.accent
            border.width: 1.5
            radius: Math.min(4, theme.radius)
        }

        // Empty-state onboarding card when no media is indexed yet
        Rectangle {
            visible: backend.itemCount === 0 && !backend.indexing
            anchors.centerIn: parent
            width: Math.min(480, parent.width - 48)
            implicitHeight: emptyCol.implicitHeight + 48
            radius: theme.radius
            color: Qt.rgba(0.08, 0.09, 0.12, 0.92)
            border.color: Qt.rgba(1, 1, 1, 0.10)
            border.width: 1

            ColumnLayout {
                id: emptyCol
                anchors.fill: parent
                anchors.margins: 24
                spacing: 14

                Text {
                    text: qsTr("Nebula 3D Media Space")
                    color: "#f4f6fb"
                    font.pixelSize: 22
                    font.weight: Font.DemiBold
                }
                Text {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: "#9aa4b8"
                    font.pixelSize: 13
                    text: qsTr("Embed videos & podcasts on CUDA with Clipstral 1.24B + Whisper transcripts, blow up any video into its 4D trajectory snake, browse GMM+AIC cluster folders, and organize files on disk with full undo.")
                }
                RowLayout {
                    spacing: 10
                    Rectangle {
                        height: 36
                        width: openBtnLbl.implicitWidth + 28
                        radius: Math.min(6, theme.radius)
                        color: theme.accent
                        Text {
                            id: openBtnLbl
                            anchors.centerIn: parent
                            text: qsTr("Open Media Folder")
                            color: theme.accentForeground
                            font.pixelSize: 13
                            font.weight: Font.DemiBold
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: backend.pickAndIndexFolder()
                        }
                    }
                    CheckBox {
                        text: qsTr("Transcribe speech (Whisper)")
                        checked: backend.transcribeSpeech
                        enabled: backend.whisperAvailable
                        onToggled: backend.transcribeSpeech = checked
                    }
                }
                Text {
                    text: backend.modelStatus
                    color: "#7a8599"
                    font.pixelSize: 11
                }
            }
        }

        // Floating Top Toolbar
        Rectangle {
            id: topBar
            anchors.top: parent.top
            anchors.left: parent.left
            anchors.right: win.organizerMode ? organizerPanel.left : parent.right
            anchors.margins: 14
            height: 54
            radius: theme.radius
            color: Qt.rgba(0.075, 0.082, 0.105, 0.90)
            border.color: Qt.rgba(1, 1, 1, 0.10)
            border.width: 1
            z: 15

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 8

                // Mode Switch: Explorer vs Organizer
                Rectangle {
                    Layout.preferredHeight: 34
                    Layout.preferredWidth: modeRow.implicitWidth + 6
                    radius: Math.min(6, theme.radius)
                    color: Qt.rgba(1, 1, 1, 0.05)
                    border.color: Qt.rgba(1, 1, 1, 0.08)
                    border.width: 1

                    Row {
                        id: modeRow
                        anchors.centerIn: parent
                        spacing: 2

                        Rectangle {
                            width: explorerLbl.implicitWidth + 20
                            height: 28
                            radius: Math.min(4, theme.radius)
                            color: !win.organizerMode ? theme.accent : "transparent"
                            Text {
                                id: explorerLbl
                                anchors.centerIn: parent
                                text: qsTr("Explorer")
                                font.pixelSize: 12
                                font.weight: Font.DemiBold
                                color: !win.organizerMode ? theme.accentForeground : "#cbd5e1"
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: win.organizerMode = false
                            }
                        }

                        Rectangle {
                            width: organizerLbl.implicitWidth + 20
                            height: 28
                            radius: Math.min(4, theme.radius)
                            color: win.organizerMode ? theme.accent : "transparent"
                            Text {
                                id: organizerLbl
                                anchors.centerIn: parent
                                text: qsTr("Organizer")
                                font.pixelSize: 12
                                font.weight: Font.DemiBold
                                color: win.organizerMode ? theme.accentForeground : "#cbd5e1"
                            }
                            MouseArea {
                                anchors.fill: parent
                                cursorShape: Qt.PointingHandCursor
                                onClicked: win.organizerMode = true
                            }
                        }
                    }
                }

                // Multi-Library Workspace Switcher button
                Rectangle {
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: libBtnLbl.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: libraryPopover.open ? Qt.alpha(theme.accent, 0.22) : Qt.rgba(1, 1, 1, 0.06)
                    border.color: libraryPopover.open ? theme.accent : Qt.rgba(1, 1, 1, 0.12)
                    border.width: 1

                    Text {
                        id: libBtnLbl
                        anchors.centerIn: parent
                        text: backend.libraries.length > 1
                            ? qsTr("Libraries (%1)").arg(backend.libraries.length)
                            : qsTr("Libraries")
                        color: libraryPopover.open ? theme.accent : "#e2e8f0"
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            axesPopover.open = false
                            labelerPopover.open = false
                            libraryPopover.open = !libraryPopover.open
                        }
                    }
                    HoverHandler { id: libBtnHover }
                    ToolTip.visible: libBtnHover.hovered
                    ToolTip.text: qsTr("Switch between indexed folder libraries, open a new folder (O), or manage cache")
                }

                // Clear Current Library Cache button (two-click arming to prevent accidental wipes)
                Rectangle {
                    id: clearCacheBtn
                    property bool armed: false
                    visible: backend.itemCount > 0 && !backend.indexing
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: clearCacheLbl.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: armed ? Qt.rgba(0.86, 0.18, 0.22, 0.90)
                                 : (clearCacheHover.hovered ? Qt.rgba(0.86, 0.18, 0.22, 0.22) : Qt.rgba(1, 1, 1, 0.06))
                    border.color: armed ? "#f87171"
                                        : (clearCacheHover.hovered ? Qt.rgba(0.95, 0.40, 0.42, 0.65) : Qt.rgba(1, 1, 1, 0.12))
                    border.width: 1

                    HoverHandler { id: clearCacheHover }

                    Text {
                        id: clearCacheLbl
                        anchors.centerIn: parent
                        text: clearCacheBtn.armed ? qsTr("Confirm Clear?") : qsTr("Clear Cache")
                        color: clearCacheBtn.armed ? "#ffffff" : "#cbd5e1"
                        font.pixelSize: 11
                        font.weight: clearCacheBtn.armed ? Font.Bold : Font.Medium
                    }

                    Timer {
                        id: clearArmTimer
                        interval: 4000
                        onTriggered: clearCacheBtn.armed = false
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            if (clearCacheBtn.armed) {
                                clearArmTimer.stop()
                                clearCacheBtn.armed = false
                                backend.clearCurrentLibrary()
                                viewport.resetCamera()
                            } else {
                                clearCacheBtn.armed = true
                                clearArmTimer.restart()
                            }
                        }
                    }

                    ToolTip.visible: clearCacheHover.hovered
                    ToolTip.text: clearCacheBtn.armed
                        ? qsTr("Click again to delete all cached embeddings & thumbnails (media files on disk are untouched)")
                        : qsTr("Delete cached library index to rebuild on a different folder")
                }

                // Semantic Search Bar
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 36
                    radius: Math.min(6, theme.radius)
                    color: Qt.rgba(1, 1, 1, 0.06)
                    border.color: searchField.activeFocus ? theme.accent : Qt.rgba(1, 1, 1, 0.10)
                    border.width: 1

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 10
                        anchors.rightMargin: 8
                        spacing: 6

                        Item {
                            Layout.fillWidth: true
                            Layout.fillHeight: true

                            Text {
                                anchors.fill: parent
                                verticalAlignment: Text.AlignVCenter
                                visible: searchField.text.length === 0
                                text: qsTr("Search topics (e.g. bigfoot -podcast)...  /")
                                color: "#78839a"
                                font.pixelSize: 13
                                elide: Text.ElideRight
                            }

                            TextInput {
                                id: searchField
                                anchors.fill: parent
                                verticalAlignment: TextInput.AlignVCenter
                                font.pixelSize: 13
                                color: "#f8fafc"
                                selectionColor: theme.accent
                                selectedTextColor: theme.accentForeground
                                clip: true
                                text: backend.searchQuery
                                onTextEdited: searchDebounce.restart()
                                Keys.onReturnPressed: {
                                    searchDebounce.stop()
                                    backend.setSearchQuery(text)
                                    viewport.focusMatches()
                                }
                            }
                        }

                        Timer {
                            id: searchDebounce
                            interval: 60
                            onTriggered: backend.setSearchQuery(searchField.text)
                        }

                        Rectangle {
                            visible: backend.searchQuery.length > 0
                            implicitWidth: matchTxt.implicitWidth + 14
                            height: 22
                            radius: Math.min(4, theme.radius)
                            color: backend.matchingCount > 0 ? Qt.alpha(theme.accent, 0.22) : Qt.rgba(1, 1, 1, 0.08)
                            Text {
                                id: matchTxt
                                anchors.centerIn: parent
                                font.pixelSize: 11
                                font.weight: Font.DemiBold
                                color: backend.matchingCount > 0 ? theme.accent : "#94a3b8"
                                text: {
                                    void translator.language
                                    var ms = backend.lastQueryMs > 0
                                        ? " · " + backend.lastQueryMs.toLocaleString(Qt.locale(), 'f', 1) + " ms"
                                        : ""
                                    return qsTr("%1 / %2").arg(backend.matchingCount).arg(backend.itemCount) + ms
                                }
                            }
                        }

                        ToolButton {
                            visible: searchField.text.length > 0
                            implicitWidth: 24
                            implicitHeight: 24
                            text: "×"
                            font.pixelSize: 15
                            onClicked: {
                                searchField.text = ""
                                backend.clearSearch()
                            }
                        }
                    }
                }

                // Match threshold slider (visible when searching)
                RowLayout {
                    visible: backend.searchQuery.length > 0
                    spacing: 4
                    Text { text: qsTr("Cutoff"); color: "#94a3b8"; font.pixelSize: 11 }
                    Slider {
                        Layout.preferredWidth: 80
                        from: 0.10
                        to: 0.55
                        stepSize: 0.01
                        value: backend.searchThreshold
                        onMoved: backend.setSearchThreshold(value)
                    }
                    Text {
                        color: "#cbd5e1"
                        font.pixelSize: 11
                        text: Math.round(backend.searchThreshold * 100) + "%"
                    }
                }

                // All 4D Snakes toggle pill
                Rectangle {
                    visible: backend.itemCount > 0
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: snakesLbl.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: viewport.showAllSnakes ? Qt.alpha(theme.accent, 0.18) : Qt.rgba(1, 1, 1, 0.07)
                    border.color: viewport.showAllSnakes ? Qt.alpha(theme.accent, 0.6) : Qt.rgba(1, 1, 1, 0.12)
                    border.width: 1
                    Text {
                        id: snakesLbl
                        anchors.centerIn: parent
                        text: qsTr("4D Snakes")
                        color: viewport.showAllSnakes ? theme.accent : "#cbd5e1"
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: viewport.showAllSnakes = !viewport.showAllSnakes
                    }
                }

                // GMM Clusters toggle pill
                Rectangle {
                    visible: backend.gmmClusters.length > 0
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: clsLbl.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: viewport.showClusterBubbles ? Qt.alpha(theme.accent, 0.18) : Qt.rgba(1, 1, 1, 0.07)
                    border.color: viewport.showClusterBubbles ? Qt.alpha(theme.accent, 0.6) : Qt.rgba(1, 1, 1, 0.12)
                    border.width: 1
                    Text {
                        id: clsLbl
                        anchors.centerIn: parent
                        text: qsTr("GMM (%1)").arg(backend.gmmClusters.length)
                        color: viewport.showClusterBubbles ? theme.accent : "#cbd5e1"
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: viewport.showClusterBubbles = !viewport.showClusterBubbles
                    }
                }

                // Embedding projection space selector
                ComboBox {
                    Layout.preferredWidth: 112
                    Layout.preferredHeight: 34
                    font.pixelSize: 12
                    Material.roundedScale: theme.radius
                    model: [
                        { key: "combined", label: qsTr("Combined") },
                        { key: "visual", label: qsTr("Visual") },
                        { key: "transcript", label: qsTr("Spoken") }
                    ]
                    textRole: "label"
                    currentIndex: backend.embeddingMode === "visual" ? 1 : (backend.embeddingMode === "transcript" ? 2 : 0)
                    onActivated: (idx) => backend.setEmbeddingMode(model[idx].key)
                }

                // FP8 / BF16 precision toggle pill
                Rectangle {
                    visible: backend.fp8Supported
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: precLbl.implicitWidth + 14
                    radius: Math.min(4, theme.radius)
                    color: backend.fp8Enabled ? Qt.alpha(theme.accent, 0.18) : Qt.rgba(1, 1, 1, 0.07)
                    border.color: backend.fp8Enabled ? Qt.alpha(theme.accent, 0.6) : Qt.rgba(1, 1, 1, 0.12)
                    border.width: 1
                    Text {
                        id: precLbl
                        anchors.centerIn: parent
                        text: backend.fp8Enabled ? "FP8" : "BF16"
                        color: backend.fp8Enabled ? theme.accent : "#cbd5e1"
                        font.pixelSize: 11
                        font.weight: Font.Bold
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.fp8Enabled = !backend.fp8Enabled
                    }
                }

                // Custom 3D Axes popover button (Purposeful X/Y/Z Projection vs Auto UMAP)
                Rectangle {
                    visible: backend.itemCount > 0
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: axesBtnLbl.implicitWidth + 16
                    radius: Math.min(4, theme.radius)
                    color: (axesPopover.open || backend.projectionMode === "axes")
                        ? Qt.alpha(theme.accent, 0.22) : Qt.rgba(1, 1, 1, 0.07)
                    border.color: (axesPopover.open || backend.projectionMode === "axes")
                        ? theme.accent : Qt.rgba(1, 1, 1, 0.12)
                    border.width: 1

                    Text {
                        id: axesBtnLbl
                        anchors.centerIn: parent
                        text: backend.projectionMode === "axes" ? qsTr("3D Axes")
                            : (backend.projectionMode === "guided" ? qsTr("Guided") : qsTr("Axes"))
                        color: (axesPopover.open || backend.projectionMode !== "umap") ? theme.accent : "#e2e8f0"
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            libraryPopover.open = false
                            labelerPopover.open = false
                            axesPopover.open = !axesPopover.open
                        }
                    }

                    ToolTip.visible: axesBtnHover.hovered
                    ToolTip.text: qsTr("Project videos onto custom semantic or metadata 3D axes (e.g. Length, comedic, calm)")
                    HoverHandler { id: axesBtnHover }
                }

                // AI Labels popover button (3-tier c-TF-IDF + 220 Taxonomy + Local LLM/VLM)
                Rectangle {
                    Layout.preferredHeight: 28
                    Layout.preferredWidth: aiLblRow.implicitWidth + 14
                    radius: Math.min(4, theme.radius)
                    color: (labelerPopover.open || backend.relabeling)
                        ? Qt.alpha(theme.accent, 0.22)
                        : (backend.llmEnabled ? Qt.rgba(0.15, 0.72, 0.50, 0.16) : Qt.rgba(1, 1, 1, 0.07))
                    border.color: labelerPopover.open
                        ? theme.accent
                        : (backend.llmEnabled ? Qt.rgba(0.20, 0.83, 0.60, 0.65) : Qt.rgba(1, 1, 1, 0.12))
                    border.width: 1

                    Row {
                        id: aiLblRow
                        anchors.centerIn: parent
                        spacing: 5
                        Rectangle {
                            width: 6; height: 6; radius: 3
                            anchors.verticalCenter: parent.verticalCenter
                            color: backend.relabeling ? theme.accent
                                 : (backend.llmEnabled ? (backend.llmConnected ? "#34d399" : "#fbbf24") : "#64748b")
                        }
                        Text {
                            text: backend.relabeling ? qsTr("Labeling...") : qsTr("AI Labels")
                            color: (labelerPopover.open || backend.relabeling) ? theme.accent : "#e2e8f0"
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                            anchors.verticalCenter: parent.verticalCenter
                        }
                    }

                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            libraryPopover.open = false
                            axesPopover.open = false
                            labelerPopover.open = !labelerPopover.open
                        }
                    }
                }

                ToolButton {
                    text: "?"
                    font.pixelSize: 13
                    font.weight: Font.Bold
                    onClicked: win.helpVisible = !win.helpVisible
                }
            }
        }

        // Floating Multi-Library Switcher Popover
        LibraryPopover {
            id: libraryPopover
            anchors.top: topBar.bottom
            anchors.left: topBar.left
            anchors.topMargin: 8
        }

        // Collapsible Timestamped Search & Find-Similar Match List Drawer
        MatchListPanel {
            id: matchListPanel
            anchors.top: topBar.bottom
            anchors.left: parent.left
            anchors.bottom: clusterStrip.visible ? clusterStrip.top : bottomPill.top
            anchors.topMargin: 10
            anchors.leftMargin: 14
            anchors.bottomMargin: 10
            onLocateNode: (idx) => viewport.focusNode(idx)
        }

        // Floating 3D Axes Popover
        AxesPopover {
            id: axesPopover
            anchors.top: topBar.bottom
            anchors.right: topBar.right
            anchors.topMargin: 8
        }

        // Floating AI Labeling Settings Popover (anchored under top-right of toolbar)
        LabelerPopover {
            id: labelerPopover
            anchors.top: topBar.bottom
            anchors.right: topBar.right
            anchors.topMargin: 8
        }

        // Hovered Thumbnail / 4D Snake Section Info Card
        HoverCard {
            id: hoverCard
            info: backend.hoveredInfo
            anchorX: viewport.hoverScreenX
            anchorY: viewport.hoverScreenY
            boundsWidth: win.organizerMode ? (root.width - organizerPanel.width) : root.width
            boundsHeight: root.height
            organizerMode: win.organizerMode
        }

        // Blown-up 4D Snake Section Timeline HUD
        SnakeHud {
            id: snakeHud
            anchors.left: parent.left
            anchors.right: win.organizerMode ? organizerPanel.left : parent.right
            anchors.bottom: bottomPill.top
            anchors.leftMargin: 14
            anchors.rightMargin: 14
            anchors.bottomMargin: 10
            hoveredSection: viewport.hoveredSectionIndex
        }

        // Quick-access GMM+AIC Cluster Folder Strip (bottom-center above status pill when not in snake mode)
        Rectangle {
            id: clusterStrip
            visible: backend.gmmClusters.length > 0 && backend.inspectedIndex < 0 && backend.activeClusterId < 0
            anchors.left: parent.left
            anchors.bottom: bottomPill.top
            anchors.leftMargin: 14
            anchors.bottomMargin: 8
            height: 34
            width: Math.min(clusterStripRow.implicitWidth + 20, (win.organizerMode ? organizerPanel.x : root.width) - 28)
            radius: theme.radius
            color: Qt.rgba(0.075, 0.082, 0.105, 0.88)
            border.color: Qt.rgba(1, 1, 1, 0.09)
            border.width: 1
            clip: true
            z: 12

            Row {
                id: clusterStripRow
                anchors.verticalCenter: parent.verticalCenter
                anchors.left: parent.left
                anchors.leftMargin: 10
                spacing: 6

                Text {
                    text: qsTr("GMM Folders:")
                    color: "#7e8aa0"
                    font.pixelSize: 11
                    anchors.verticalCenter: parent.verticalCenter
                }

                Repeater {
                    model: backend.gmmClusters
                    Rectangle {
                        height: 24
                        width: chipRow.implicitWidth + 14
                        radius: Math.min(4, theme.radius)
                        color: chipHover.hovered ? Qt.rgba(1, 1, 1, 0.12) : Qt.rgba(1, 1, 1, 0.05)
                        border.color: chipHover.hovered ? theme.accent : Qt.alpha(modelData.color, 0.55)
                        border.width: 1
                        anchors.verticalCenter: parent.verticalCenter

                        HoverHandler {
                            id: chipHover
                            onHoveredChanged: {
                                if (hovered)
                                    viewport.highlightedClusterId = modelData.clusterId
                                else if (viewport.highlightedClusterId === modelData.clusterId)
                                    viewport.highlightedClusterId = -1
                            }
                        }

                        Row {
                            id: chipRow
                            anchors.centerIn: parent
                            spacing: 5
                            Rectangle {
                                width: 7; height: 7; radius: 3.5
                                color: modelData.color
                                anchors.verticalCenter: parent.verticalCenter
                            }
                            Text {
                                text: modelData.label + " (" + modelData.memberCount + ")"
                                color: "#e2e8f0"
                                font.pixelSize: 11
                                anchors.verticalCenter: parent.verticalCenter
                            }
                        }

                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: backend.openClusterFolder(modelData.clusterId)
                        }
                    }
                }
            }
        }

        // Slide-out Organizer Side Panel
        OrganizerPanel {
            id: organizerPanel
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            anchors.right: parent.right
            width: win.organizerMode ? 348 : 0
            visible: width > 1
            onLocateNode: (idx) => viewport.focusNode(idx)
            Behavior on width { NumberAnimation { duration: 160; easing.type: Easing.OutCubic } }
        }

        // Bottom Status & Indexing Progress Bar
        Rectangle {
            id: bottomPill
            anchors.bottom: parent.bottom
            anchors.left: parent.left
            anchors.margins: 14
            implicitWidth: Math.min(bottomRow.implicitWidth + 24, (win.organizerMode ? organizerPanel.x : root.width) - 28)
            height: 36
            radius: theme.radius
            color: backend.statusIsError ? Qt.rgba(0.32, 0.08, 0.10, 0.94) : Qt.rgba(0.075, 0.082, 0.105, 0.88)
            border.color: backend.statusIsError ? "#ef4444" : Qt.rgba(1, 1, 1, 0.09)
            border.width: 1
            z: 15

            RowLayout {
                id: bottomRow
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 10

                Rectangle {
                    width: 8; height: 8; radius: 4
                    color: backend.indexing ? theme.accent : (backend.modelReady ? "#34d399" : "#f59e0b")
                }

                Text {
                    visible: !backend.indexing && backend.statusBanner.length === 0
                    color: "#cbd5e1"
                    font.pixelSize: 12
                    text: {
                        void translator.language
                        var countStr = qsTr("%n items", "", backend.itemCount)
                        var whisperStr = backend.transcribeSpeech ? " · Whisper ON" : ""
                        return backend.modelStatus + whisperStr + (backend.itemCount > 0 ? "  ·  " + countStr : "")
                    }
                }

                RowLayout {
                    visible: backend.indexing
                    spacing: 8
                    ProgressBar {
                        Layout.preferredWidth: 120
                        from: 0
                        to: Math.max(1, backend.indexTotal)
                        value: backend.indexCurrent
                    }
                    Text {
                        color: "#e2e8f0"
                        font.pixelSize: 12
                        text: qsTr("%1 (%2/%3) %4")
                            .arg(backend.indexStage)
                            .arg(backend.indexCurrent)
                            .arg(backend.indexTotal)
                            .arg(backend.indexFile)
                        elide: Text.ElideMiddle
                        Layout.maximumWidth: 320
                    }
                    ToolButton {
                        text: qsTr("Cancel")
                        font.pixelSize: 11
                        onClicked: backend.cancelIndexing()
                    }
                }

                Text {
                    visible: !backend.indexing && backend.statusBanner.length > 0
                    color: backend.statusIsError ? "#fecaca" : "#f1f5f9"
                    font.pixelSize: 12
                    text: backend.statusBanner
                    elide: Text.ElideRight
                    Layout.maximumWidth: 480
                }

                ToolButton {
                    visible: !backend.indexing && backend.statusBanner.length > 0
                    text: "×"
                    font.pixelSize: 13
                    onClicked: backend.dismissBanner()
                }
            }
        }

        // Subtle camera hint in bottom-right
        Rectangle {
            visible: !win.organizerMode && backend.itemCount > 0 && backend.inspectedIndex < 0
            anchors.bottom: parent.bottom
            anchors.right: parent.right
            anchors.margins: 14
            height: 30
            implicitWidth: hintTxt.implicitWidth + 20
            radius: theme.radius
            color: Qt.rgba(0.075, 0.082, 0.105, 0.78)
            border.color: Qt.rgba(1, 1, 1, 0.08)
            border.width: 1
            Text {
                id: hintTxt
                anchors.centerIn: parent
                color: "#8892a6"
                font.pixelSize: 11
                text: qsTr("Click video: 4D snake · Double-click: play · Click cluster pill: folder · ?: shortcuts")
            }
        }

        // Familiar Folder-Looking UI for Clicked GMM+AIC Cluster
        ClusterFolderView {
            id: clusterFolderView
            anchors.fill: parent
            onRequestOrganizeCluster: () => { win.organizerMode = true }
        }

        // Keyboard shortcuts help overlay (?)
        HelpOverlay {
            anchors.fill: parent
            visible: win.helpVisible
            onClosed: win.helpVisible = false
        }
    }
}
