import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

Rectangle {
    id: overlay
    signal closed()

    color: Qt.rgba(0.02, 0.025, 0.035, 0.78)
    z: 50

    MouseArea {
        anchors.fill: parent
        onClicked: overlay.closed()
    }

    Rectangle {
        anchors.centerIn: parent
        width: Math.min(460, parent.width - 48)
        implicitHeight: col.implicitHeight + 40
        radius: theme.radius
        color: "#14161d"
        border.color: Qt.rgba(1, 1, 1, 0.14)
        border.width: 1

        MouseArea { anchors.fill: parent }

        ColumnLayout {
            id: col
            anchors.fill: parent
            anchors.margins: 20
            spacing: 9

            RowLayout {
                Layout.fillWidth: true
                Text {
                    text: qsTr("Keyboard Shortcuts")
                    color: "#f8fafc"
                    font.pixelSize: 16
                    font.weight: Font.DemiBold
                    Layout.fillWidth: true
                }
                ToolButton {
                    text: "×"
                    onClicked: overlay.closed()
                }
            }

            Repeater {
                model: [
                    { key: "/", desc: qsTr("Focus semantic search bar") },
                    { key: "Esc", desc: qsTr("Close folder / collapse 4D snake / clear search") },
                    { key: "Tab", desc: qsTr("Switch Explorer and Organizer modes") },
                    { key: "Click", desc: qsTr("Blow up video into 4D snake (or open cluster pill)") },
                    { key: "Double-click", desc: qsTr("Open video directly in default video player") },
                    { key: "S", desc: qsTr("Toggle all 4D video snake trails") },
                    { key: "C", desc: qsTr("Toggle GMM+AIC cluster envelopes & folder pills") },
                    { key: "O", desc: qsTr("Open and index a media folder") },
                    { key: "Space", desc: qsTr("Play hovered video or focus matches") },
                    { key: "F", desc: qsTr("Fly 3D camera to matching videos") },
                    { key: "R", desc: qsTr("Reset 3D camera view") },
                    { key: "Ctrl+Z", desc: qsTr("Undo last file organization move") },
                    { key: "Ctrl+Shift+Z", desc: qsTr("Redo undone file move") },
                    { key: "?", desc: qsTr("Show or hide this help overlay") },
                    { key: "Q", desc: qsTr("Quit Nebula") }
                ]

                RowLayout {
                    Layout.fillWidth: true
                    spacing: 12
                    Rectangle {
                        Layout.preferredWidth: 108
                        height: 23
                        radius: Math.min(4, theme.radius)
                        color: Qt.rgba(1, 1, 1, 0.08)
                        Text {
                            anchors.centerIn: parent
                            text: modelData.key
                            color: theme.accent
                            font.pixelSize: 11
                            font.weight: Font.Bold
                        }
                    }
                    Text {
                        Layout.fillWidth: true
                        text: modelData.desc
                        color: "#d1d9e6"
                        font.pixelSize: 12
                    }
                }
            }
        }
    }
}
