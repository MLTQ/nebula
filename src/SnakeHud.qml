import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Bottom timeline & section-label HUD displayed when a video is blown up into its 4D Snake.
// Shows every temporal section's frame, timestamp, and zero-shot Clipstral semantic label.
Rectangle {
    id: hud
    property var videoInfo: backend.inspectedVideoInfo
    property var sections: backend.inspectedSections
    property int hoveredSection: -1
    signal sectionHovered(int sectionIdx)

    visible: backend.inspectedIndex >= 0 && videoInfo && videoInfo.valid === true
    height: 152
    radius: theme.radius
    color: Qt.rgba(0.065, 0.072, 0.098, 0.94)
    border.color: Qt.alpha(theme.accent, 0.45)
    border.width: 1
    z: 25

    function timeColor(idx, total) {
        var t = total > 1 ? idx / (total - 1) : 0
        if (t < 0.5) {
            var u = t * 2.0
            return Qt.rgba(0.22 + (1.0 - 0.22) * u, 0.74 + (0.84 - 0.74) * u, 0.97 + (0.04 - 0.97) * u, 1.0)
        }
        var v = (t - 0.5) * 2.0
        return Qt.rgba(1.0 + (0.96 - 1.0) * v, 0.84 + (0.45 - 0.84) * v, 0.04 + (0.71 - 0.04) * v, 1.0)
    }

    ColumnLayout {
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        // Header row
        RowLayout {
            Layout.fillWidth: true
            spacing: 10

            // Time-gradient mini bar
            Rectangle {
                width: 44
                height: 6
                radius: 3
                gradient: Gradient {
                    orientation: Gradient.Horizontal
                    GradientStop { position: 0.0; color: "#38bdf8" }
                    GradientStop { position: 0.5; color: "#ffd60a" }
                    GradientStop { position: 1.0; color: "#f472b6" }
                }
            }

            Text {
                text: qsTr("4D Snake · %1").arg((hud.videoInfo && hud.videoInfo.filename) || "")
                color: "#f8fafc"
                font.pixelSize: 13
                font.weight: Font.DemiBold
                elide: Text.ElideMiddle
                Layout.fillWidth: true
            }

            Text {
                text: qsTr("Click any section to jump to timestamp")
                color: "#8f9bb3"
                font.pixelSize: 11
            }

            Rectangle {
                visible: backend.llmEnabled
                height: 26
                width: aiSecTxt.implicitWidth + 16
                radius: Math.min(4, theme.radius)
                color: Qt.rgba(0.15, 0.72, 0.50, 0.20)
                border.color: Qt.rgba(0.20, 0.83, 0.60, 0.65)
                border.width: 1
                opacity: !backend.relabeling ? 1.0 : 0.5
                Text {
                    id: aiSecTxt
                    anchors.centerIn: parent
                    text: backend.relabeling ? qsTr("AI Labeling...") : qsTr("AI Label Sections")
                    color: "#6ee7b7"
                    font.pixelSize: 11
                    font.weight: Font.DemiBold
                }
                MouseArea {
                    anchors.fill: parent
                    enabled: !backend.relabeling
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.relabelInspectedSnakeWithLlm()
                }
            }

            Rectangle {
                height: 26
                width: playAllTxt.implicitWidth + 18
                radius: Math.min(4, theme.radius)
                color: theme.accent
                Text {
                    id: playAllTxt
                    anchors.centerIn: parent
                    text: qsTr("Play Video")
                    color: theme.accentForeground
                    font.pixelSize: 11
                    font.weight: Font.DemiBold
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.openMedia(backend.inspectedIndex)
                }
            }

            Rectangle {
                height: 26
                width: closeTxt.implicitWidth + 18
                radius: Math.min(4, theme.radius)
                color: Qt.rgba(1, 1, 1, 0.09)
                Text {
                    id: closeTxt
                    anchors.centerIn: parent
                    text: qsTr("Back to Nebula (Esc)")
                    color: "#e2e8f0"
                    font.pixelSize: 11
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.closeSnakeInspection()
                }
            }
        }

        // Scrollable horizontal strip of time-ordered frame sections
        ListView {
            id: secList
            Layout.fillWidth: true
            Layout.fillHeight: true
            orientation: ListView.Horizontal
            spacing: 8
            clip: true
            model: hud.sections

            delegate: Rectangle {
                id: secCard
                width: 176
                height: secList.height
                radius: Math.min(5, theme.radius)
                property bool isHot: (hud.hoveredSection === modelData.sectionIndex) || cardHover.hovered
                color: isHot ? Qt.rgba(1, 1, 1, 0.10) : Qt.rgba(1, 1, 1, 0.04)
                border.color: isHot ? theme.accent : hud.timeColor(modelData.sectionIndex, hud.sections.length)
                border.width: isHot ? 1.8 : 1.1
                clip: true

                HoverHandler {
                    id: cardHover
                    onHoveredChanged: {
                        if (hovered)
                            backend.setHoveredSectionIndex(modelData.sectionIndex)
                        else if (hud.hoveredSection === modelData.sectionIndex)
                            backend.setHoveredSectionIndex(-1)
                    }
                }

                RowLayout {
                    anchors.fill: parent
                    anchors.margins: 6
                    spacing: 8

                    Image {
                        Layout.preferredWidth: 74
                        Layout.fillHeight: true
                        source: "image://nebula/section/" + modelData.sectionId
                        fillMode: Image.PreserveAspectCrop
                        asynchronous: false
                        cache: false
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        spacing: 2

                        Text {
                            text: modelData.timeRange
                            color: hud.timeColor(modelData.sectionIndex, hud.sections.length)
                            font.pixelSize: 10
                            font.weight: Font.Bold
                        }

                        Text {
                            Layout.fillWidth: true
                            text: modelData.label || qsTr("Section")
                            color: "#f1f5f9"
                            font.pixelSize: 11
                            font.weight: Font.DemiBold
                            wrapMode: Text.WordWrap
                            maximumLineCount: 2
                            elide: Text.ElideRight
                        }

                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 4
                            Text {
                                text: Math.round((modelData.score || 0) * 100) + "%"
                                color: "#8f9bb3"
                                font.pixelSize: 10
                            }
                            Item { Layout.fillWidth: true }
                            Rectangle {
                                height: 17
                                width: secSimTxt.implicitWidth + 8
                                radius: 3
                                color: Qt.rgba(1, 1, 1, 0.08)
                                Text {
                                    id: secSimTxt
                                    anchors.centerIn: parent
                                    text: qsTr("Similar")
                                    color: "#cbd5e1"
                                    font.pixelSize: 9
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: backend.findSimilarToSection(backend.inspectedIndex, modelData.sectionIndex)
                                }
                            }
                        }
                    }
                }

                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.openSnakeSection(modelData.sectionIndex)
                }
            }
        }
    }
}
