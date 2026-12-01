import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Side panel for Organizer mode: Auto-Clusters, Prompt Buckets, 3D Selection,
// dry-run file move preview, Apply, and persistent Undo/Redo.
Rectangle {
    id: panel
    signal locateNode(int index)
    property bool boxSelectActive: modeTabs.currentIndex === 2
    property bool hasTextFocus: promptArea.activeFocus || manualFolderField.activeFocus

    color: Qt.rgba(0.068, 0.075, 0.098, 0.96)
    border.color: Qt.rgba(1, 1, 1, 0.10)
    border.width: 1
    clip: true

    Material.theme: Material.Dark
    Material.accent: theme.accent
    Material.roundedScale: theme.radius

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 14
        spacing: 12

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: qsTr("Disk Organizer")
                color: "#f8fafc"
                font.pixelSize: 16
                font.weight: Font.DemiBold
                Layout.fillWidth: true
            }
            ToolButton {
                text: qsTr("Undo")
                font.pixelSize: 11
                enabled: backend.canUndo
                onClicked: backend.undoMove()
            }
            ToolButton {
                text: qsTr("Redo")
                font.pixelSize: 11
                enabled: backend.canRedo
                onClicked: backend.redoMove()
            }
        }

        // Indexing options strip
        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            CheckBox {
                id: whisperBox
                text: qsTr("Whisper STT")
                font.pixelSize: 11
                checked: backend.transcribeSpeech
                enabled: backend.whisperAvailable && !backend.indexing
                onToggled: backend.transcribeSpeech = checked
            }
            Item { Layout.fillWidth: true }
            Button {
                text: qsTr("Re-index")
                flat: true
                font.pixelSize: 11
                enabled: !backend.indexing && backend.rootDir.length > 0
                onClicked: backend.startIndexing(false)
            }
        }

        // Strategy selector tabs
        TabBar {
            id: modeTabs
            Layout.fillWidth: true
            background: Rectangle { color: "transparent" }
            TabButton { text: qsTr("Clusters"); font.pixelSize: 11 }
            TabButton { text: qsTr("Prompts"); font.pixelSize: 11 }
            TabButton { text: qsTr("3D Pick"); font.pixelSize: 11 }
            TabButton { text: qsTr("Dupes"); font.pixelSize: 11 }
        }

        StackLayout {
            id: strategyStack
            Layout.fillWidth: true
            Layout.fillHeight: false
            Layout.preferredHeight: currentIndex === 0 ? 128 : (currentIndex === 1 ? 210 : (currentIndex === 2 ? 196 : 122))
            currentIndex: modeTabs.currentIndex

            // Tab 0: Auto-Cluster Suggestions
            ColumnLayout {
                spacing: 8
                Text {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: "#9aa4b8"
                    font.pixelSize: 12
                    text: qsTr("Group videos by embedding similarity and suggest topic subfolders automatically.")
                }
                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        text: clusterSlider.value === 0 ? qsTr("Folders: Auto") : qsTr("Folders: %1").arg(Math.round(clusterSlider.value))
                        color: "#cbd5e1"
                        font.pixelSize: 12
                    }
                    Slider {
                        id: clusterSlider
                        Layout.fillWidth: true
                        from: 0
                        to: 10
                        stepSize: 1
                        value: 0
                    }
                }
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 36
                    radius: Math.min(6, theme.radius)
                    color: theme.accent
                    Text {
                        anchors.centerIn: parent
                        text: qsTr("Preview Auto-Clusters")
                        color: theme.accentForeground
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.previewAutoClusters(Math.round(clusterSlider.value))
                    }
                }
            }

            // Tab 1: Prompt-Based Folder Buckets
            ColumnLayout {
                spacing: 8
                Text {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: "#9aa4b8"
                    font.pixelSize: 12
                    text: qsTr("Enter folder prompts (comma or newline separated). Each video moves to its best matching folder.")
                }
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 78
                    radius: Math.min(4, theme.radius)
                    color: Qt.rgba(1, 1, 1, 0.05)
                    border.color: promptArea.activeFocus ? theme.accent : Qt.rgba(1, 1, 1, 0.12)
                    border.width: 1
                    ScrollView {
                        anchors.fill: parent
                        anchors.margins: 4
                        TextArea {
                            id: promptArea
                            background: Item {}
                            placeholderText: qsTr("Bigfoot Podcasts\nNature & Wildlife\nCooking\nCoding")
                            wrapMode: TextEdit.Wrap
                            font.pixelSize: 12
                            color: "#f8fafc"
                        }
                    }
                }
                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        text: qsTr("Min match: %1%").arg(Math.round(bucketThresh.value * 100))
                        color: "#cbd5e1"
                        font.pixelSize: 11
                    }
                    Slider {
                        id: bucketThresh
                        Layout.fillWidth: true
                        from: 0.12
                        to: 0.55
                        stepSize: 0.01
                        value: 0.28
                    }
                }
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 36
                    radius: Math.min(6, theme.radius)
                    color: theme.accent
                    Text {
                        anchors.centerIn: parent
                        text: qsTr("Preview Prompt Buckets")
                        color: theme.accentForeground
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.previewPromptBuckets(promptArea.text, bucketThresh.value)
                    }
                }
            }

            // Tab 2: Manual 3D Selection
            ColumnLayout {
                spacing: 8
                Text {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: "#9aa4b8"
                    font.pixelSize: 12
                    text: qsTr("Click or drag a box in the 3D space to select thumbnails, then move them into a folder.")
                }
                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        text: {
                            void translator.language
                            return qsTr("%n selected", "", backend.selectedCount)
                        }
                        color: theme.accent
                        font.pixelSize: 12
                        font.weight: Font.Bold
                        Layout.fillWidth: true
                    }
                    Button {
                        text: qsTr("Pick Matches")
                        flat: true
                        font.pixelSize: 11
                        enabled: backend.matchingCount > 0
                        onClicked: backend.selectMatching()
                    }
                    Button {
                        text: qsTr("Clear")
                        flat: true
                        font.pixelSize: 11
                        enabled: backend.selectedCount > 0
                        onClicked: backend.clearSelection()
                    }
                }
                TextField {
                    id: manualFolderField
                    Layout.fillWidth: true
                    placeholderText: qsTr("Target subfolder name (e.g. Bigfoot Episodes)")
                    font.pixelSize: 12
                }
                RowLayout {
                    Layout.fillWidth: true
                    spacing: 6
                    Rectangle {
                        Layout.fillWidth: true
                        Layout.preferredHeight: 34
                        radius: Math.min(6, theme.radius)
                        color: (backend.selectedCount > 0 && manualFolderField.text.trim().length > 0) ? theme.accent : Qt.rgba(1, 1, 1, 0.10)
                        Text {
                            anchors.centerIn: parent
                            text: qsTr("Preview Move")
                            color: (backend.selectedCount > 0 && manualFolderField.text.trim().length > 0) ? theme.accentForeground : "#6b778d"
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                        }
                        MouseArea {
                            anchors.fill: parent
                            enabled: backend.selectedCount > 0 && manualFolderField.text.trim().length > 0
                            cursorShape: Qt.PointingHandCursor
                            onClicked: backend.previewMoveSelection(manualFolderField.text)
                        }
                    }
                    Rectangle {
                        Layout.preferredWidth: symSelTxt.implicitWidth + 16
                        Layout.preferredHeight: 34
                        radius: Math.min(6, theme.radius)
                        color: (backend.selectedCount > 0 && manualFolderField.text.trim().length > 0) ? Qt.rgba(1, 1, 1, 0.11) : Qt.rgba(1, 1, 1, 0.05)
                        border.color: Qt.rgba(1, 1, 1, 0.14)
                        border.width: 1
                        Text {
                            id: symSelTxt
                            anchors.centerIn: parent
                            text: qsTr("Symlinks")
                            color: (backend.selectedCount > 0 && manualFolderField.text.trim().length > 0) ? "#e2e8f0" : "#6b778d"
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                        }
                        MouseArea {
                            anchors.fill: parent
                            enabled: backend.selectedCount > 0 && manualFolderField.text.trim().length > 0
                            cursorShape: Qt.PointingHandCursor
                            onClicked: backend.exportSelectionSymlinks(manualFolderField.text)
                        }
                    }
                }
            }

            // Tab 3: Near-Duplicate Detector
            ColumnLayout {
                spacing: 8
                Text {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    color: "#9aa4b8"
                    font.pixelSize: 11
                    text: qsTr("Find near-duplicate downloads, re-encodes, or identical clips by embedding cosine similarity.")
                }
                RowLayout {
                    Layout.fillWidth: true
                    Text {
                        text: qsTr("Min sim: %1%").arg(Math.round(dupeThresh.value * 100))
                        color: "#cbd5e1"
                        font.pixelSize: 11
                    }
                    Slider {
                        id: dupeThresh
                        Layout.fillWidth: true
                        from: 0.85
                        to: 0.99
                        stepSize: 0.01
                        value: 0.94
                    }
                }
                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 34
                    radius: Math.min(6, theme.radius)
                    color: theme.accent
                    Text {
                        anchors.centerIn: parent
                        text: qsTr("Scan Near-Duplicates")
                        color: theme.accentForeground
                        font.pixelSize: 12
                        font.weight: Font.DemiBold
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.scanDuplicates(dupeThresh.value)
                    }
                }
            }
        }

        // Divider
        Rectangle {
            Layout.fillWidth: true
            height: 1
            color: Qt.rgba(1, 1, 1, 0.09)
        }

        // Dry-Run Move Preview List (or Near-Duplicates List when on Dupes tab)
        RowLayout {
            Layout.fillWidth: true
            Text {
                text: modeTabs.currentIndex === 3
                    ? (backend.duplicatePairs.length > 0
                        ? qsTr("%1 near-duplicate pair(s)").arg(backend.duplicatePairs.length)
                        : qsTr("No duplicates scanned yet"))
                    : (backend.planSummary.length > 0 ? backend.planSummary : qsTr("Move Preview (no changes yet)"))
                color: (modeTabs.currentIndex === 3 ? backend.duplicatePairs.length > 0 : backend.planSummary.length > 0) ? "#f8fafc" : "#6b778d"
                font.pixelSize: 12
                font.weight: Font.DemiBold
                elide: Text.ElideRight
                Layout.fillWidth: true
            }
        }

        ListView {
            id: dupesList
            visible: modeTabs.currentIndex === 3
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 6
            model: backend.duplicatePairs

            delegate: Rectangle {
                width: dupesList.width
                implicitHeight: dupeCol.implicitHeight + 12
                radius: Math.min(4, theme.radius)
                color: Qt.rgba(1, 1, 1, 0.04)
                border.color: Qt.alpha(theme.accent, 0.35)
                border.width: 1

                ColumnLayout {
                    id: dupeCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 6
                    spacing: 4

                    RowLayout {
                        Layout.fillWidth: true
                        Text {
                            text: Math.round((modelData.similarity || 0) * 100) + "% match"
                            color: theme.accent
                            font.pixelSize: 10
                            font.weight: Font.Bold
                        }
                        Item { Layout.fillWidth: true }
                        ToolButton {
                            implicitHeight: 20
                            text: qsTr("Play A")
                            font.pixelSize: 10
                            onClicked: backend.openMedia(modelData.indexA)
                        }
                        ToolButton {
                            implicitHeight: 20
                            text: qsTr("Play B")
                            font.pixelSize: 10
                            onClicked: backend.openMedia(modelData.indexB)
                        }
                        ToolButton {
                            implicitHeight: 20
                            text: qsTr("3D")
                            font.pixelSize: 10
                            onClicked: panel.locateNode(modelData.indexA)
                        }
                    }
                    Text {
                        Layout.fillWidth: true
                        text: "A: " + modelData.filenameA + " (" + modelData.durationA + ")"
                        color: "#e2e8f0"
                        font.pixelSize: 11
                        elide: Text.ElideMiddle
                    }
                    Text {
                        Layout.fillWidth: true
                        text: "B: " + modelData.filenameB + " (" + modelData.durationB + ")"
                        color: "#94a3b8"
                        font.pixelSize: 11
                        elide: Text.ElideMiddle
                    }
                }
            }
        }

        ListView {
            id: planList
            visible: modeTabs.currentIndex !== 3
            Layout.fillWidth: true
            Layout.fillHeight: true
            clip: true
            spacing: 4
            model: backend.plannedMoves

            delegate: Rectangle {
                width: planList.width
                height: 44
                radius: Math.min(4, theme.radius)
                color: Qt.rgba(1, 1, 1, 0.04)
                border.color: Qt.rgba(1, 1, 1, 0.06)
                border.width: 1

                ColumnLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 8
                    anchors.rightMargin: 8
                    anchors.topMargin: 4
                    anchors.bottomMargin: 4
                    spacing: 1

                    Text {
                        Layout.fillWidth: true
                        text: modelData.filename
                        color: "#e2e8f0"
                        font.pixelSize: 12
                        elide: Text.ElideMiddle
                    }
                    Text {
                        Layout.fillWidth: true
                        text: "→ " + modelData.bucket + "/" + (modelData.collisionRenamed ? " (renamed)" : "")
                        color: theme.accent
                        font.pixelSize: 11
                        elide: Text.ElideRight
                    }
                }
            }
        }

        // Apply / Discard buttons
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 38
                radius: Math.min(6, theme.radius)
                color: backend.plannedMoves.length > 0 ? theme.accent : Qt.rgba(1, 1, 1, 0.08)
                Text {
                    anchors.centerIn: parent
                    text: qsTr("Apply Moves on Disk")
                    color: backend.plannedMoves.length > 0 ? theme.accentForeground : "#6b778d"
                    font.pixelSize: 12
                    font.weight: Font.DemiBold
                }
                MouseArea {
                    anchors.fill: parent
                    enabled: backend.plannedMoves.length > 0
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.applyPlan()
                }
            }
            Button {
                text: qsTr("Discard")
                flat: true
                enabled: backend.plannedMoves.length > 0
                onClicked: backend.clearPlan()
            }
        }
    }
}
