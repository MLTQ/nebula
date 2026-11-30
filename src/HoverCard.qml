import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Floating info & transcript quote card anchored cleanly beside the hovered 3D thumbnail.
Rectangle {
    id: card
    property var info: ({})
    property real anchorX: 0
    property real anchorY: 0
    property real boundsWidth: 1000
    property real boundsHeight: 700
    property bool organizerMode: false

    visible: info && info.valid === true
    width: Math.min(340, Math.max(220, contentCol.implicitWidth + 24))
    height: contentCol.implicitHeight + 20

    // Keep card cleanly beside the enlarged thumbnail without clipping past edges
    x: {
        var preferRight = anchorX + 125
        if (preferRight + width + 16 < boundsWidth)
            return preferRight
        return Math.max(16, anchorX - width - 125)
    }
    y: Math.max(76, Math.min(boundsHeight - height - 56, anchorY - height * 0.5))

    radius: theme.radius
    color: Qt.rgba(0.065, 0.072, 0.095, 0.94)
    border.color: (info && (info.isMatch || info.selected)) ? theme.accent : Qt.rgba(1, 1, 1, 0.14)
    border.width: 1
    z: 20

    Behavior on opacity { NumberAnimation { duration: 100 } }

    ColumnLayout {
        id: contentCol
        anchors.fill: parent
        anchors.margins: 10
        spacing: 5

        RowLayout {
            Layout.fillWidth: true
            spacing: 8

            Text {
                Layout.fillWidth: true
                text: card.info.filename || ""
                color: "#f8fafc"
                font.pixelSize: 13
                font.weight: Font.DemiBold
                elide: Text.ElideMiddle
            }

            Rectangle {
                visible: card.info.hasScore === true
                implicitWidth: scTxt.implicitWidth + 10
                height: 20
                radius: Math.min(4, theme.radius)
                color: card.info.isMatch ? theme.accent : Qt.rgba(1, 1, 1, 0.10)
                Text {
                    id: scTxt
                    anchors.centerIn: parent
                    font.pixelSize: 11
                    font.weight: Font.Bold
                    color: card.info.isMatch ? theme.accentForeground : "#cbd5e1"
                    text: Math.round((card.info.score || 0) * 100) + "%"
                }
            }
        }

        Text {
            Layout.fillWidth: true
            color: "#8e99ae"
            font.pixelSize: 11
            elide: Text.ElideRight
            text: {
                var parts = []
                if (card.info.folder) parts.push(card.info.folder)
                if (card.info.duration) parts.push(card.info.duration)
                if (card.info.resolution) parts.push(card.info.resolution)
                return parts.join("  ·  ")
            }
        }

        // Matched transcript quote & timestamp (shines for Bigfoot podcasts!)
        Rectangle {
            visible: (card.info.snippet || "").length > 0
            Layout.fillWidth: true
            implicitHeight: snipCol.implicitHeight + 12
            radius: Math.min(4, theme.radius)
            color: Qt.rgba(1, 1, 1, 0.05)

            ColumnLayout {
                id: snipCol
                anchors.fill: parent
                anchors.margins: 6
                spacing: 2

                Text {
                    visible: (card.info.timestamp || "").length > 0
                    text: qsTr("Transcript @ %1").arg(card.info.timestamp || "")
                    color: theme.accent
                    font.pixelSize: 10
                    font.weight: Font.Bold
                }
                Text {
                    Layout.fillWidth: true
                    wrapMode: Text.WordWrap
                    maximumLineCount: 3
                    elide: Text.ElideRight
                    color: "#dbe2ef"
                    font.pixelSize: 11
                    font.italic: true
                    text: "“" + (card.info.snippet || "") + "”"
                }
            }
        }

        Text {
            color: "#6b778d"
            font.pixelSize: 10
            text: card.organizerMode
                ? qsTr("Click: toggle selection · Double-click: open in video player")
                : qsTr("Click to open in default video player")
        }
    }
}
