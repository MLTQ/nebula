import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Floating popover for Nebula's 3-Tier Fine-Grained Semantic Labeler:
//   Tier 1: c-TF-IDF transcript & filename keyphrases + Clipstral centroid reranking
//   Tier 2: ~220-concept fine-grained visual taxonomy (SQLite-cached)
//   Tier 3: Optional local OpenAI-compatible LLM / VLM (/v1/chat/completions)
Rectangle {
    id: pop
    property bool open: false
    property bool hasTextFocus: endpointField.activeFocus || modelField.activeFocus || apiKeyField.activeFocus

    visible: open
    width: 390
    implicitHeight: col.implicitHeight + 28
    radius: theme.radius
    color: Qt.rgba(0.068, 0.076, 0.102, 0.97)
    border.color: Qt.rgba(1, 1, 1, 0.14)
    border.width: 1
    z: 35

    ColumnLayout {
        id: col
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.top: parent.top
        anchors.margins: 14
        spacing: 10

        RowLayout {
            Layout.fillWidth: true
            Text {
                text: qsTr("Fine-Grained AI Labeling")
                color: "#f8fafc"
                font.pixelSize: 14
                font.weight: Font.DemiBold
                Layout.fillWidth: true
            }
            ToolButton {
                implicitWidth: 26
                implicitHeight: 26
                text: "×"
                font.pixelSize: 15
                onClicked: pop.open = false
            }
        }

        Text {
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            color: "#94a3b8"
            font.pixelSize: 11
            text: qsTr("Offline tiers combine transcript c-TF-IDF + Clipstral reranking with a ~220-concept visual taxonomy. Enable a local OpenAI-compatible LLM/VLM below for free-form human titles.")
        }

        // Offline Tier 1 + Tier 2 quick button
        Rectangle {
            Layout.fillWidth: true
            height: 32
            radius: Math.min(5, theme.radius)
            color: offlineHover.hovered ? Qt.rgba(1, 1, 1, 0.12) : Qt.rgba(1, 1, 1, 0.06)
            border.color: Qt.rgba(1, 1, 1, 0.12)
            border.width: 1
            opacity: (backend.itemCount > 0 && !backend.relabeling && !backend.indexing) ? 1.0 : 0.45

            HoverHandler { id: offlineHover }
            Text {
                anchors.centerIn: parent
                text: backend.relabeling
                    ? qsTr("Relabeling in progress...")
                    : qsTr("Relabel Offline (c-TF-IDF + 220 Visual Concepts)")
                color: "#e2e8f0"
                font.pixelSize: 11
                font.weight: Font.DemiBold
            }
            MouseArea {
                anchors.fill: parent
                enabled: backend.itemCount > 0 && !backend.relabeling && !backend.indexing
                cursorShape: Qt.PointingHandCursor
                onClicked: backend.relabelClustersAsync(false)
            }
        }

        Rectangle {
            Layout.fillWidth: true
            height: 1
            color: Qt.rgba(1, 1, 1, 0.09)
        }

        // Tier 3 Local LLM / VLM Toggle
        RowLayout {
            Layout.fillWidth: true
            CheckBox {
                id: llmEnableBox
                text: qsTr("Use Local OpenAI-Compatible LLM / VLM")
                checked: backend.llmEnabled
                font.pixelSize: 12
                onToggled: backend.llmEnabled = checked
            }
        }

        // Endpoint URL + Quick Port Presets
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 4
            opacity: backend.llmEnabled ? 1.0 : 0.55

            RowLayout {
                Layout.fillWidth: true
                Text {
                    text: qsTr("Endpoint (/v1)")
                    color: "#cbd5e1"
                    font.pixelSize: 11
                    Layout.fillWidth: true
                }
                Repeater {
                    model: [
                        { lbl: ":8080", url: "http://127.0.0.1:8080/v1" },
                        { lbl: "Ollama", url: "http://127.0.0.1:11434/v1" },
                        { lbl: ":8000", url: "http://127.0.0.1:8000/v1" }
                    ]
                    Rectangle {
                        height: 20
                        width: preLbl.implicitWidth + 10
                        radius: 4
                        color: backend.llmEndpoint === modelData.url ? Qt.alpha(theme.accent, 0.25) : Qt.rgba(1, 1, 1, 0.06)
                        border.color: backend.llmEndpoint === modelData.url ? theme.accent : Qt.rgba(1, 1, 1, 0.10)
                        border.width: 1
                        Text {
                            id: preLbl
                            anchors.centerIn: parent
                            text: modelData.lbl
                            color: "#cbd5e1"
                            font.pixelSize: 10
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                endpointField.text = modelData.url
                                backend.llmEndpoint = modelData.url
                            }
                        }
                    }
                }
            }

            TextField {
                id: endpointField
                Layout.fillWidth: true
                Layout.preferredHeight: 34
                font.pixelSize: 12
                placeholderText: "http://127.0.0.1:8080/v1"
                text: backend.llmEndpoint
                onEditingFinished: backend.llmEndpoint = text
                onTextEdited: backend.llmEndpoint = text
            }

            Text {
                text: qsTr("Model (blank = auto-detect via /models)")
                color: "#cbd5e1"
                font.pixelSize: 11
            }

            TextField {
                id: modelField
                Layout.fillWidth: true
                Layout.preferredHeight: 34
                font.pixelSize: 12
                placeholderText: qsTr("Auto-detect first served model")
                text: backend.llmModel
                onEditingFinished: backend.llmModel = text
                onTextEdited: backend.llmModel = text
            }

            // Detected models quick-pick chips
            Flow {
                Layout.fillWidth: true
                spacing: 4
                visible: backend.llmAvailableModels.length > 0
                Repeater {
                    model: backend.llmAvailableModels.slice(0, 6)
                    Rectangle {
                        height: 22
                        width: Math.min(modTxt.implicitWidth + 12, 220)
                        radius: 4
                        color: backend.llmModel === modelData ? Qt.alpha(theme.accent, 0.25) : Qt.rgba(1, 1, 1, 0.07)
                        border.color: backend.llmModel === modelData ? theme.accent : Qt.rgba(1, 1, 1, 0.12)
                        border.width: 1
                        Text {
                            id: modTxt
                            anchors.centerIn: parent
                            width: parent.width - 10
                            elide: Text.ElideMiddle
                            text: modelData
                            color: "#e2e8f0"
                            font.pixelSize: 10
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                modelField.text = modelData
                                backend.llmModel = modelData
                            }
                        }
                    }
                }
            }

            RowLayout {
                Layout.fillWidth: true
                spacing: 8
                CheckBox {
                    text: qsTr("Send thumbnails (VLM)")
                    checked: backend.llmUseVision
                    font.pixelSize: 11
                    onToggled: backend.llmUseVision = checked
                    ToolTip.visible: hovered
                    ToolTip.text: qsTr("Attach 2-3 representative video thumbnails per cluster; auto-falls back to text-only if server isn't multimodal")
                }
            }

            Text {
                text: qsTr("API Key (optional, leave blank for local servers)")
                color: "#94a3b8"
                font.pixelSize: 10
            }

            TextField {
                id: apiKeyField
                Layout.fillWidth: true
                Layout.preferredHeight: 32
                font.pixelSize: 11
                echoMode: TextInput.Password
                placeholderText: qsTr("Optional Bearer token")
                text: backend.llmApiKey
                onEditingFinished: backend.llmApiKey = text
                onTextEdited: backend.llmApiKey = text
            }
        }

        // Status readout from Test Connection / Relabel
        Text {
            visible: backend.llmStatus.length > 0
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            font.pixelSize: 11
            color: backend.llmConnected ? "#34d399" : "#fca5a5"
            text: backend.llmStatus
        }

        // Action row: Test Connection + Relabel with LLM (or Cancel)
        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            Rectangle {
                height: 32
                Layout.preferredWidth: testLbl.implicitWidth + 20
                radius: Math.min(5, theme.radius)
                color: testHover.hovered ? Qt.rgba(1, 1, 1, 0.13) : Qt.rgba(1, 1, 1, 0.07)
                border.color: Qt.rgba(1, 1, 1, 0.14)
                border.width: 1
                opacity: !backend.relabeling ? 1.0 : 0.45

                HoverHandler { id: testHover }
                Text {
                    id: testLbl
                    anchors.centerIn: parent
                    text: qsTr("Test & Detect")
                    color: "#e2e8f0"
                    font.pixelSize: 11
                    font.weight: Font.DemiBold
                }
                MouseArea {
                    anchors.fill: parent
                    enabled: !backend.relabeling
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.testLlmConnection()
                }
            }

            Rectangle {
                visible: !backend.relabeling
                height: 32
                Layout.fillWidth: true
                radius: Math.min(5, theme.radius)
                color: theme.accent
                opacity: (backend.llmEnabled && backend.itemCount > 0 && !backend.indexing) ? 1.0 : 0.4

                Text {
                    anchors.centerIn: parent
                    text: qsTr("Relabel Clusters with AI")
                    color: theme.accentForeground
                    font.pixelSize: 12
                    font.weight: Font.DemiBold
                }
                MouseArea {
                    anchors.fill: parent
                    enabled: backend.llmEnabled && backend.itemCount > 0 && !backend.indexing
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.relabelClustersAsync(true)
                }
            }

            Rectangle {
                visible: backend.relabeling
                height: 32
                Layout.fillWidth: true
                radius: Math.min(5, theme.radius)
                color: Qt.rgba(0.86, 0.18, 0.22, 0.85)

                Text {
                    anchors.centerIn: parent
                    text: qsTr("Cancel Relabeling")
                    color: "#ffffff"
                    font.pixelSize: 12
                    font.weight: Font.DemiBold
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.cancelRelabeling()
                }
            }
        }
    }
}
