import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts
import Nebula 1.0

ApplicationWindow {
    id: win
    width: 1280
    height: 820
    minimumWidth: 820
    minimumHeight: 540
    visible: true
    title: qsTr("Nebula")
    color: "#0b0c10"

    Material.theme: Material.Dark
    Material.accent: theme.accent
    Material.roundedScale: theme.radius

    property bool organizerMode: false
    property bool helpVisible: false
    property bool textInputFocused: searchField.activeFocus || organizerPanel.hasTextFocus

    // Keyboard-first shortcuts (guarded so typing inside text fields works naturally)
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
            if (viewport.hoveredIndex >= 0)
                backend.openMedia(viewport.hoveredIndex)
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

        // Full-bleed OpenGL 3D UMAP Thumbnail Nebula
        NebulaViewport {
            id: viewport
            anchors.fill: parent
            mediaBackend: backend
            accentColor: theme.accent
            organizerMode: win.organizerMode
            boxSelectMode: organizerPanel.boxSelectActive
            showClusterColors: win.organizerMode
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
            width: Math.min(460, parent.width - 48)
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
                    text: qsTr("Embed your videos and podcasts locally on CUDA with Clipstral 1.24B, fly through them in 3D UMAP space, search spoken or visual concepts, and organize files on disk with full undo.")
                }
                RowLayout {
                    spacing: 10
                    Button {
                        text: qsTr("Open Media Folder")
                        highlighted: true
                        Material.roundedScale: theme.radius
                        onClicked: backend.pickAndIndexFolder()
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

        // Floating Top Toolbar (Mode Switch + Live Search + Threshold + Controls)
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

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 10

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
                            width: explorerLbl.implicitWidth + 22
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
                            width: organizerLbl.implicitWidth + 22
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

                // Open folder button
                ToolButton {
                    text: qsTr("Folder")
                    font.pixelSize: 12
                    onClicked: backend.pickAndIndexFolder()
                    ToolTip.visible: hovered
                    ToolTip.text: qsTr("Open and index a folder (O)")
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
                                text: qsTr("Search visual or spoken topics (e.g. bigfoot)...  /")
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

                        // Match count pill + latency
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
                    Text {
                        text: qsTr("Cutoff")
                        color: "#94a3b8"
                        font.pixelSize: 11
                    }
                    Slider {
                        id: threshSlider
                        Layout.preferredWidth: 88
                        from: 0.10
                        to: 0.55
                        stepSize: 0.01
                        value: backend.searchThreshold
                        onMoved: backend.setSearchThreshold(value)
                    }
                    Text {
                        color: "#cbd5e1"
                        font.pixelSize: 11
                        text: {
                            void translator.language
                            return Math.round(backend.searchThreshold * 100) + "%"
                        }
                    }
                }

                // Embedding projection space selector
                ComboBox {
                    id: spaceCombo
                    Layout.preferredWidth: 118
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
                    Layout.preferredWidth: precLbl.implicitWidth + 16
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

                ToolButton {
                    text: "?"
                    font.pixelSize: 13
                    font.weight: Font.Bold
                    onClicked: win.helpVisible = !win.helpVisible
                }
            }
        }

        // Hovered Thumbnail Enlarged Info & Transcript Quote Card
        HoverCard {
            id: hoverCard
            info: backend.hoveredInfo
            anchorX: viewport.hoverScreenX
            anchorY: viewport.hoverScreenY
            boundsWidth: win.organizerMode ? (root.width - organizerPanel.width) : root.width
            boundsHeight: root.height
            organizerMode: win.organizerMode
        }

        // Slide-out Organizer Side Panel
        OrganizerPanel {
            id: organizerPanel
            anchors.top: parent.top
            anchors.bottom: parent.bottom
            anchors.right: parent.right
            width: win.organizerMode ? 348 : 0
            visible: width > 1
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

            RowLayout {
                id: bottomRow
                anchors.fill: parent
                anchors.leftMargin: 12
                anchors.rightMargin: 12
                spacing: 10

                // Live status dot
                Rectangle {
                    width: 8
                    height: 8
                    radius: 4
                    color: backend.indexing ? theme.accent : (backend.modelReady ? "#34d399" : "#f59e0b")
                }

                Text {
                    visible: !backend.indexing && backend.statusBanner.length === 0
                    color: "#cbd5e1"
                    font.pixelSize: 12
                    text: {
                        void translator.language
                        var countStr = qsTr("%n items", "", backend.itemCount)
                        return backend.modelStatus + (backend.itemCount > 0 ? "  ·  " + countStr : "")
                    }
                }

                // Indexing progress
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

                // Status / error toast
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

        // Subtle camera hint in bottom-right (Explorer mode)
        Rectangle {
            visible: !win.organizerMode && backend.itemCount > 0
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
                text: qsTr("Drag: orbit · Shift+Drag: pan · Wheel: zoom · Click: play · ?: shortcuts")
            }
        }

        // Keyboard shortcuts help overlay (?)
        HelpOverlay {
            anchors.fill: parent
            visible: win.helpVisible
            onClosed: win.helpVisible = false
        }
    }
}
