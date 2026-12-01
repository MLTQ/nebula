import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Floating info, semantic label, and transcript quote card anchored beside the hovered 3D thumbnail.
Rectangle {
    id: card
    property var info: ({})
    property real anchorX: 0
    property real anchorY: 0
    property real boundsWidth: 1000
    property real boundsHeight: 700
    property bool organizerMode: false

    visible: info && info.valid === true
    width: Math.min(350, Math.max(230, contentCol.implicitWidth + 24))
    height: contentCol.implicitHeight + 20

    x: {
        var preferRight = anchorX + 125
        if (preferRight + width + 16 < boundsWidth)
            return preferRight
        return Math.max(16, anchorX - width - 125)
    }
    y: Math.max(76, Math.min(boundsHeight - height - 170, anchorY - height * 0.5))

    radius: theme.radius
    color: Qt.rgba(0.065, 0.072, 0.095, 0.94)
    border.color: (info && (info.isMatch || info.selected || info.isSection)) ? theme.accent : Qt.rgba(1, 1, 1, 0.14)
    border.width: 1
    z: 20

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
            color: card.info.isSection ? theme.accent : "#8e99ae"
            font.pixelSize: 11
            font.weight: card.info.isSection ? Font.DemiBold : Font.Normal
            elide: Text.ElideRight
            text: {
                var parts = []
                if (card.info.folder) parts.push(card.info.folder)
                if (card.info.duration) parts.push(card.info.duration)
                if (!card.info.isSection && card.info.resolution) parts.push(card.info.resolution)
                return parts.join("  ·  ")
            }
        }

        // Matched transcript quote & timestamp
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
            text: card.info.isSection
                ? qsTr("Click section to play from %1").arg(card.info.timestamp || "0:00")
                : (card.organizerMode
                    ? qsTr("Click: toggle selection · Double-click: play video")
                    : qsTr("Click: blow up 4D snake · Double-click / Space: play video"))
        }
    }
}
