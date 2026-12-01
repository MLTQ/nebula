import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Floating multi-library workspace switcher & cache manager popover.
// Switch between separately indexed folders instantaneously without wiping cache.
Rectangle {
    id: pop
    property bool open: false
    property bool armClearAll: false

    visible: open
    width: 360
    implicitHeight: col.implicitHeight + 28
    radius: theme.radius
    color: Qt.rgba(0.068, 0.076, 0.102, 0.97)
    border.color: Qt.rgba(1, 1, 1, 0.14)
    border.width: 1
    z: 35

    Timer {
        id: clearAllTimer
        interval: 4000
        onTriggered: pop.armClearAll = false
    }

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
                text: qsTr("Media Libraries")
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
            text: qsTr("Keep separate indexed folders side by side and switch instantaneously.")
        }

        // Indexed libraries list
        ColumnLayout {
            Layout.fillWidth: true
            spacing: 5
            Repeater {
                model: backend.libraries
                Rectangle {
                    Layout.fillWidth: true
                    height: 44
                    radius: Math.min(5, theme.radius)
                    color: modelData.active ? Qt.alpha(theme.accent, 0.16)
                                            : (libHover.hovered ? Qt.rgba(1, 1, 1, 0.09) : Qt.rgba(1, 1, 1, 0.04))
                    border.color: modelData.active ? theme.accent : Qt.rgba(1, 1, 1, 0.09)
                    border.width: 1

                    HoverHandler { id: libHover }

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 10
                        anchors.rightMargin: 6
                        spacing: 8

                        Rectangle {
                            width: 8; height: 8; radius: 4
                            color: modelData.active ? theme.accent : "#475569"
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 1
                            Text {
                                Layout.fillWidth: true
                                text: modelData.name + "  (" + modelData.itemCount + ")"
                                color: "#f1f5f9"
                                font.pixelSize: 12
                                font.weight: modelData.active ? Font.DemiBold : Font.Normal
                                elide: Text.ElideRight
                            }
                            Text {
                                Layout.fillWidth: true
                                text: modelData.rootDir
                                color: "#7e8aa0"
                                font.pixelSize: 10
                                elide: Text.ElideMiddle
                            }
                        }

                        ToolButton {
                            implicitWidth: 24
                            implicitHeight: 24
                            text: "×"
                            font.pixelSize: 13
                            enabled: !backend.indexing
                            ToolTip.visible: hovered
                            ToolTip.text: qsTr("Remove this folder's cached index")
                            onClicked: backend.removeLibrary(modelData.rootDir)
                        }
                    }

                    MouseArea {
                        anchors.fill: parent
                        anchors.rightMargin: 32
                        cursorShape: Qt.PointingHandCursor
                        onClicked: {
                            backend.switchLibrary(modelData.rootDir)
                            pop.open = false
                        }
                    }
                }
            }
        }

        // Open / Add new folder button
        Rectangle {
            Layout.fillWidth: true
            height: 34
            radius: Math.min(5, theme.radius)
            color: theme.accent
            Text {
                anchors.centerIn: parent
                text: qsTr("+ Open / Index New Folder (O)")
                color: theme.accentForeground
                font.pixelSize: 12
                font.weight: Font.DemiBold
            }
            MouseArea {
                anchors.fill: parent
                cursorShape: Qt.PointingHandCursor
                onClicked: {
                    pop.open = false
                    backend.pickAndIndexFolder()
                }
            }
        }

        // Auto-watch folder toggle
        CheckBox {
            text: qsTr("Auto-watch active folder for new videos")
            checked: backend.autoWatchEnabled
            font.pixelSize: 11
            onToggled: backend.autoWatchEnabled = checked
        }

        // Bottom cache reset row
        RowLayout {
            Layout.fillWidth: true
            spacing: 6
            visible: backend.libraries.length > 0 || backend.itemCount > 0

            Rectangle {
                Layout.fillWidth: true
                height: 28
                radius: Math.min(4, theme.radius)
                color: pop.armClearAll ? Qt.rgba(0.86, 0.18, 0.22, 0.88) : Qt.rgba(1, 1, 1, 0.06)
                border.color: pop.armClearAll ? "#f87171" : Qt.rgba(1, 1, 1, 0.11)
                border.width: 1
                Text {
                    anchors.centerIn: parent
                    text: pop.armClearAll ? qsTr("Confirm Wipe All Caches?") : qsTr("Wipe All Caches")
                    color: pop.armClearAll ? "#ffffff" : "#cbd5e1"
                    font.pixelSize: 11
                    font.weight: pop.armClearAll ? Font.Bold : Font.Normal
                }
                MouseArea {
                    anchors.fill: parent
                    enabled: !backend.indexing
                    cursorShape: Qt.PointingHandCursor
                    onClicked: {
                        if (pop.armClearAll) {
                            clearAllTimer.stop()
                            pop.armClearAll = false
                            backend.clearCache()
                            pop.open = false
                        } else {
                            pop.armClearAll = true
                            clearAllTimer.restart()
                        }
                    }
                }
            }
        }
    }
}
