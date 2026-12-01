import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Floating popover for Purposeful 3D Projection:
// Switch between automatic 3D UMAP and Custom Semantic + Metadata Axes (X / Y / Z).
// Supports metadata ("Length", "Talkiness", "Date", "Size", "Resolution"),
// single concepts ("comedic", "calm", "cinematic"), and bipolar contrasts ("serious vs comedic").
Rectangle {
    id: pop
    property bool open: false
    property bool hasTextFocus: xField.activeFocus || yField.activeFocus || zField.activeFocus

    visible: open
    width: 390
    implicitHeight: col.implicitHeight + 28
    radius: theme.radius
    color: Qt.rgba(0.068, 0.076, 0.102, 0.97)
    border.color: Qt.rgba(1, 1, 1, 0.14)
    border.width: 1
    z: 35

    function applyNow() {
        backend.applyCustomAxes(xField.text, yField.text, zField.text)
    }

    function applyPreset(x, y, z) {
        xField.text = x
        yField.text = y
        zField.text = z
        backend.applyCustomAxes(x, y, z)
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
                text: qsTr("3D Projection & Custom Axes")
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

        // Segmented switch: Auto UMAP vs Custom Axes
        Rectangle {
            Layout.fillWidth: true
            height: 32
            radius: Math.min(6, theme.radius)
            color: Qt.rgba(1, 1, 1, 0.05)
            border.color: Qt.rgba(1, 1, 1, 0.09)
            border.width: 1

            RowLayout {
                anchors.fill: parent
                anchors.margins: 2
                spacing: 3

                Rectangle {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    radius: Math.min(4, theme.radius)
                    color: backend.projectionMode === "umap" ? theme.accent : "transparent"
                    Text {
                        anchors.centerIn: parent
                        text: qsTr("Auto 3D UMAP")
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                        color: backend.projectionMode === "umap" ? theme.accentForeground : "#cbd5e1"
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: backend.useUmapProjection()
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    radius: Math.min(4, theme.radius)
                    color: backend.projectionMode === "axes" ? theme.accent : "transparent"
                    Text {
                        anchors.centerIn: parent
                        text: qsTr("Custom X · Y · Z Axes")
                        font.pixelSize: 11
                        font.weight: Font.DemiBold
                        color: backend.projectionMode === "axes" ? theme.accentForeground : "#cbd5e1"
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: pop.applyNow()
                    }
                }
            }
        }

        Text {
            Layout.fillWidth: true
            wrapMode: Text.WordWrap
            color: "#94a3b8"
            font.pixelSize: 11
            text: qsTr("Type any concept (\"comedic\", \"calm\"), bipolar contrast (\"serious vs comedic\"), or metadata (Length, Talkiness, Date, Size, Resolution).")
        }

        // X Axis (Amber)
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Rectangle {
                width: 24; height: 24; radius: 4
                color: Qt.rgba(0.98, 0.57, 0.24, 0.22)
                border.color: "#fb923c"
                border.width: 1
                Text {
                    anchors.centerIn: parent
                    text: "X"
                    color: "#fb923c"
                    font.pixelSize: 11
                    font.weight: Font.Bold
                }
            }
            TextField {
                id: xField
                Layout.fillWidth: true
                Layout.preferredHeight: 34
                font.pixelSize: 12
                placeholderText: qsTr("e.g. Length, Date, or serious vs comedic")
                text: backend.axisXExpr
                Keys.onReturnPressed: pop.applyNow()
            }
        }

        // Y Axis (Emerald)
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Rectangle {
                width: 24; height: 24; radius: 4
                color: Qt.rgba(0.20, 0.83, 0.60, 0.22)
                border.color: "#34d399"
                border.width: 1
                Text {
                    anchors.centerIn: parent
                    text: "Y"
                    color: "#34d399"
                    font.pixelSize: 11
                    font.weight: Font.Bold
                }
            }
            TextField {
                id: yField
                Layout.fillWidth: true
                Layout.preferredHeight: 34
                font.pixelSize: 12
                placeholderText: qsTr("e.g. comedic, technical, cinematic")
                text: backend.axisYExpr
                Keys.onReturnPressed: pop.applyNow()
            }
        }

        // Z Axis (Sky)
        RowLayout {
            Layout.fillWidth: true
            spacing: 8
            Rectangle {
                width: 24; height: 24; radius: 4
                color: Qt.rgba(0.22, 0.74, 0.97, 0.22)
                border.color: "#38bdf8"
                border.width: 1
                Text {
                    anchors.centerIn: parent
                    text: "Z"
                    color: "#38bdf8"
                    font.pixelSize: 11
                    font.weight: Font.Bold
                }
            }
            TextField {
                id: zField
                Layout.fillWidth: true
                Layout.preferredHeight: 34
                font.pixelSize: 12
                placeholderText: qsTr("e.g. calm, chaotic vs calm, outdoors")
                text: backend.axisZExpr
                Keys.onReturnPressed: pop.applyNow()
            }
        }

        // One-click presets
        Text {
            text: qsTr("Quick Axis Presets")
            color: "#94a3b8"
            font.pixelSize: 10
            font.weight: Font.DemiBold
        }

        Flow {
            Layout.fillWidth: true
            spacing: 5
            Repeater {
                model: [
                    { lbl: "Length · Comedic · Calm", x: "Length", y: "comedic", z: "calm" },
                    { lbl: "Length · Serious vs Funny · Chaotic vs Calm", x: "Length", y: "serious vs funny", z: "chaotic vs calm" },
                    { lbl: "Talkiness · Technical · Cinematic", x: "Talkiness", y: "technical", z: "cinematic" },
                    { lbl: "Date · Indoors vs Outdoors · Energetic", x: "Date", y: "indoors vs outdoors", z: "energetic" }
                ]
                Rectangle {
                    height: 24
                    width: preTxt.implicitWidth + 14
                    radius: Math.min(4, theme.radius)
                    color: preHover.hovered ? Qt.rgba(1, 1, 1, 0.14) : Qt.rgba(1, 1, 1, 0.06)
                    border.color: preHover.hovered ? theme.accent : Qt.rgba(1, 1, 1, 0.11)
                    border.width: 1
                    HoverHandler { id: preHover }
                    Text {
                        id: preTxt
                        anchors.centerIn: parent
                        text: modelData.lbl
                        color: "#cbd5e1"
                        font.pixelSize: 10
                    }
                    MouseArea {
                        anchors.fill: parent
                        cursorShape: Qt.PointingHandCursor
                        onClicked: pop.applyPreset(modelData.x, modelData.y, modelData.z)
                    }
                }
            }
        }

        // Apply button
        Rectangle {
            Layout.fillWidth: true
            height: 34
            radius: Math.min(5, theme.radius)
            color: theme.accent
            opacity: backend.itemCount > 0 ? 1.0 : 0.45

            Text {
                anchors.centerIn: parent
                text: qsTr("Project onto 3D Axes")
                color: theme.accentForeground
                font.pixelSize: 12
                font.weight: Font.DemiBold
            }
            MouseArea {
                anchors.fill: parent
                enabled: backend.itemCount > 0
                cursorShape: Qt.PointingHandCursor
                onClicked: pop.applyNow()
            }
        }
    }
}
