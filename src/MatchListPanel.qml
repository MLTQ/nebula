import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Compact collapsible floating left-side drawer displaying ranked semantic search
// or "Find Similar" matches with clickable spoken-quote timestamps & camera fly-to.
Rectangle {
    id: panel
    signal locateNode(int index)

    property bool collapsed: false
    property bool hasResults: backend.searchMatches.length > 0

    visible: hasResults && backend.activeClusterId < 0 && backend.inspectedIndex < 0
    width: collapsed ? 44 : 316
    radius: theme.radius
    color: Qt.rgba(0.068, 0.076, 0.102, 0.92)
    border.color: Qt.rgba(1, 1, 1, 0.12)
    border.width: 1
    clip: true
    z: 14

    Behavior on width { NumberAnimation { duration: 150; easing.type: Easing.OutCubic } }

    // Collapsed vertical toggle chip
    MouseArea {
        visible: panel.collapsed
        anchors.fill: parent
        cursorShape: Qt.PointingHandCursor
        onClicked: panel.collapsed = false
        Column {
            anchors.centerIn: parent
            spacing: 6
            Text {
                text: "»"
                color: theme.accent
                font.pixelSize: 16
                font.weight: Font.Bold
                anchors.horizontalCenter: parent.horizontalCenter
            }
            Text {
                text: backend.searchMatches.length
                color: "#e2e8f0"
                font.pixelSize: 11
                font.weight: Font.DemiBold
                anchors.horizontalCenter: parent.horizontalCenter
            }
        }
    }

    ColumnLayout {
        visible: !panel.collapsed
        anchors.fill: parent
        anchors.margins: 10
        spacing: 8

        // Header
        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            Text {
                Layout.fillWidth: true
                elide: Text.ElideRight
                color: "#f8fafc"
                font.pixelSize: 12
                font.weight: Font.DemiBold
                text: backend.similarSourceLabel.length > 0
                    ? backend.similarSourceLabel
                    : qsTr("Matches (%1)").arg(backend.searchMatches.length)
            }
            Rectangle {
                height: 22
                width: playM3uTxt.implicitWidth + 12
                radius: 4
                color: Qt.alpha(theme.accent, 0.22)
                border.color: Qt.alpha(theme.accent, 0.55)
                border.width: 1
                Text {
                    id: playM3uTxt
                    anchors.centerIn: parent
                    text: qsTr("Play .m3u")
                    color: theme.accent
                    font.pixelSize: 10
                    font.weight: Font.DemiBold
                }
                MouseArea {
                    anchors.fill: parent
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.exportSearchPlaylist(true)
                }
            }
            ToolButton {
                implicitWidth: 24
                implicitHeight: 24
                text: "«"
                font.pixelSize: 13
                onClicked: panel.collapsed = true
            }
        }

        ListView {
            id: matchList
            Layout.fillWidth: true
            Layout.fillHeight: true
            spacing: 6
            clip: true
            model: backend.searchMatches

            delegate: Rectangle {
                width: matchList.width
                implicitHeight: rowCol.implicitHeight + 12
                radius: Math.min(5, theme.radius)
                color: rowHover.hovered ? Qt.rgba(1, 1, 1, 0.09) : Qt.rgba(1, 1, 1, 0.04)
                border.color: modelData.isSource ? theme.accent : Qt.rgba(1, 1, 1, 0.08)
                border.width: 1

                HoverHandler { id: rowHover }

                ColumnLayout {
                    id: rowCol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 6
                    spacing: 4

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 6

                        Image {
                            Layout.preferredWidth: 54
                            Layout.preferredHeight: 32
                            source: "image://nebula/media/" + modelData.mediaId
                            fillMode: Image.PreserveAspectCrop
                            cache: false
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 1
                            Text {
                                Layout.fillWidth: true
                                text: modelData.filename
                                color: "#f1f5f9"
                                font.pixelSize: 11
                                font.weight: Font.DemiBold
                                elide: Text.ElideMiddle
                            }
                            RowLayout {
                                spacing: 5
                                Rectangle {
                                    width: 6; height: 6; radius: 3
                                    color: modelData.clusterColor || theme.accent
                                }
                                Text {
                                    text: Math.round((modelData.score || 0) * 100) + "%"
                                    color: theme.accent
                                    font.pixelSize: 10
                                    font.weight: Font.Bold
                                }
                                Text {
                                    visible: (modelData.timestamp || "").length > 0
                                    text: "@ " + modelData.timestamp
                                    color: "#38bdf8"
                                    font.pixelSize: 10
                                    font.weight: Font.DemiBold
                                }
                                Item { Layout.fillWidth: true }
                                Rectangle {
                                    height: 18
                                    width: locTxt.implicitWidth + 8
                                    radius: 3
                                    color: Qt.rgba(1, 1, 1, 0.08)
                                    Text {
                                        id: locTxt
                                        anchors.centerIn: parent
                                        text: qsTr("3D")
                                        color: "#cbd5e1"
                                        font.pixelSize: 9
                                    }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: panel.locateNode(modelData.index)
                                    }
                                }
                            }
                        }
                    }

                    Text {
                        visible: (modelData.snippet || "").length > 0
                        Layout.fillWidth: true
                        text: "“" + modelData.snippet + "”"
                        color: "#94a3b8"
                        font.pixelSize: 10
                        font.italic: true
                        wrapMode: Text.WordWrap
                        maximumLineCount: 2
                        elide: Text.ElideRight
                    }
                }

                MouseArea {
                    anchors.fill: parent
                    z: -1
                    cursorShape: Qt.PointingHandCursor
                    onClicked: backend.openMedia(modelData.index, modelData.timestampSec)
                }
            }
        }
    }
}
