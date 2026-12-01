import QtQuick
import QtQuick.Controls
import QtQuick.Controls.Material
import QtQuick.Layouts

// Familiar folder-style file browser overlay showing only the member videos
// of a clicked GMM + AIC cluster, with Grid/List view, Play, 4D Snake inspect,
// and one-click Move Cluster to Disk.
Rectangle {
    id: folderOverlay
    signal requestOrganizeCluster(int clusterId)

    visible: backend.activeClusterId >= 0
    color: Qt.rgba(0.03, 0.035, 0.048, 0.84)
    z: 35

    property bool gridView: true
    property bool renaming: false
    property bool hasTextFocus: renameField.activeFocus
    property var clusterInfo: backend.activeClusterInfo
    property var members: backend.activeClusterMembers

    onVisibleChanged: {
        if (!visible)
            renaming = false
    }

    Material.theme: Material.Dark
    Material.accent: theme.accent
    Material.roundedScale: theme.radius

    MouseArea {
        anchors.fill: parent
        onClicked: backend.closeClusterFolder()
    }

    Rectangle {
        anchors.centerIn: parent
        width: Math.min(1040, parent.width - 64)
        height: Math.min(680, parent.height - 96)
        radius: theme.radius
        color: "#11131a"
        border.color: (folderOverlay.clusterInfo && folderOverlay.clusterInfo.color)
            ? Qt.alpha(folderOverlay.clusterInfo.color, 0.55)
            : Qt.rgba(1, 1, 1, 0.14)
        border.width: 1
        clip: true

        // Swallow clicks inside the folder window
        MouseArea { anchors.fill: parent }

        ColumnLayout {
            anchors.fill: parent
            spacing: 0

            // Folder Header Bar
            Rectangle {
                Layout.fillWidth: true
                height: 58
                color: Qt.rgba(1, 1, 1, 0.035)

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 18
                    anchors.rightMargin: 14
                    spacing: 12

                    // Folder color swatch
                    Rectangle {
                        width: 14
                        height: 14
                        radius: 4
                        color: (folderOverlay.clusterInfo && folderOverlay.clusterInfo.color) || theme.accent
                    }

                    ColumnLayout {
                        Layout.fillWidth: true
                        spacing: 1
                        RowLayout {
                            Layout.fillWidth: true
                            spacing: 6
                            Text {
                                visible: !folderOverlay.renaming
                                text: ((folderOverlay.clusterInfo && folderOverlay.clusterInfo.label) || qsTr("Cluster Folder"))
                                      + ((folderOverlay.clusterInfo && folderOverlay.clusterInfo.locked) ? " 🔒" : "")
                                color: "#f8fafc"
                                font.pixelSize: 16
                                font.weight: Font.DemiBold
                                elide: Text.ElideRight
                                Layout.maximumWidth: 320
                            }
                            TextField {
                                id: renameField
                                visible: folderOverlay.renaming
                                Layout.preferredWidth: 220
                                Layout.preferredHeight: 30
                                font.pixelSize: 13
                                text: (folderOverlay.clusterInfo && folderOverlay.clusterInfo.label) || ""
                                Keys.onReturnPressed: {
                                    if (text.trim().length > 0)
                                        backend.renameCluster(backend.activeClusterId, text)
                                    folderOverlay.renaming = false
                                }
                                Keys.onEscapePressed: folderOverlay.renaming = false
                            }
                            Rectangle {
                                height: 22
                                width: renLbl.implicitWidth + 10
                                radius: 4
                                color: Qt.rgba(1, 1, 1, 0.08)
                                Text {
                                    id: renLbl
                                    anchors.centerIn: parent
                                    text: folderOverlay.renaming ? qsTr("Save") : qsTr("Rename")
                                    color: "#cbd5e1"
                                    font.pixelSize: 10
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: {
                                        if (folderOverlay.renaming) {
                                            if (renameField.text.trim().length > 0)
                                                backend.renameCluster(backend.activeClusterId, renameField.text)
                                            folderOverlay.renaming = false
                                        } else {
                                            renameField.text = (folderOverlay.clusterInfo && folderOverlay.clusterInfo.label) || ""
                                            folderOverlay.renaming = true
                                            renameField.forceActiveFocus()
                                            renameField.selectAll()
                                        }
                                    }
                                }
                            }
                        }
                        Text {
                            color: "#8f9bb3"
                            font.pixelSize: 11
                            text: {
                                void translator.language
                                var cnt = folderOverlay.members ? folderOverlay.members.length : 0
                                var k = (folderOverlay.clusterInfo && folderOverlay.clusterInfo.totalClusters) || 0
                                var aic = (folderOverlay.clusterInfo && folderOverlay.clusterInfo.aicScore !== undefined)
                                    ? folderOverlay.clusterInfo.aicScore.toLocaleString(Qt.locale(), 'f', 1)
                                    : ""
                                return qsTr("%n videos", "", cnt) + "  ·  " + qsTr("GMM + AIC (K=%1, AIC=%2)").arg(k).arg(aic)
                            }
                        }
                    }

                    // Export .m3u playlist & launch in mpv
                    Rectangle {
                        height: 30
                        width: m3uBtnTxt.implicitWidth + 14
                        radius: Math.min(4, theme.radius)
                        color: Qt.rgba(1, 1, 1, 0.08)
                        border.color: Qt.rgba(1, 1, 1, 0.14)
                        border.width: 1
                        Text {
                            id: m3uBtnTxt
                            anchors.centerIn: parent
                            text: qsTr("Play .m3u")
                            color: "#e2e8f0"
                            font.pixelSize: 11
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: backend.exportClusterPlaylist(backend.activeClusterId, true)
                        }
                    }

                    // Export zero-copy symlink folder
                    Rectangle {
                        height: 30
                        width: symBtnTxt.implicitWidth + 14
                        radius: Math.min(4, theme.radius)
                        color: Qt.rgba(1, 1, 1, 0.08)
                        border.color: Qt.rgba(1, 1, 1, 0.14)
                        border.width: 1
                        Text {
                            id: symBtnTxt
                            anchors.centerIn: parent
                            text: qsTr("Symlinks")
                            color: "#e2e8f0"
                            font.pixelSize: 11
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: backend.exportClusterSymlinks(backend.activeClusterId)
                        }
                    }

                    // Grid / List toggle
                    Rectangle {
                        height: 30
                        width: viewToggleRow.implicitWidth + 6
                        radius: Math.min(4, theme.radius)
                        color: Qt.rgba(1, 1, 1, 0.06)
                        Row {
                            id: viewToggleRow
                            anchors.centerIn: parent
                            spacing: 2
                            Rectangle {
                                width: gridTxt.implicitWidth + 16
                                height: 24
                                radius: Math.min(3, theme.radius)
                                color: folderOverlay.gridView ? theme.accent : "transparent"
                                Text {
                                    id: gridTxt
                                    anchors.centerIn: parent
                                    text: qsTr("Grid")
                                    font.pixelSize: 11
                                    font.weight: Font.DemiBold
                                    color: folderOverlay.gridView ? theme.accentForeground : "#cbd5e1"
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: folderOverlay.gridView = true
                                }
                            }
                            Rectangle {
                                width: listTxt.implicitWidth + 16
                                height: 24
                                radius: Math.min(3, theme.radius)
                                color: !folderOverlay.gridView ? theme.accent : "transparent"
                                Text {
                                    id: listTxt
                                    anchors.centerIn: parent
                                    text: qsTr("List")
                                    font.pixelSize: 11
                                    font.weight: Font.DemiBold
                                    color: !folderOverlay.gridView ? theme.accentForeground : "#cbd5e1"
                                }
                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: folderOverlay.gridView = false
                                }
                            }
                        }
                    }

                    // Move this cluster to a real disk folder
                    Rectangle {
                        height: 32
                        width: orgBtnTxt.implicitWidth + 22
                        radius: Math.min(4, theme.radius)
                        color: theme.accent
                        Text {
                            id: orgBtnTxt
                            anchors.centerIn: parent
                            text: qsTr("Organize Folder on Disk")
                            color: theme.accentForeground
                            font.pixelSize: 12
                            font.weight: Font.DemiBold
                        }
                        MouseArea {
                            anchors.fill: parent
                            cursorShape: Qt.PointingHandCursor
                            onClicked: {
                                var cid = backend.activeClusterId
                                backend.previewMoveClusterToDisk(cid)
                                backend.closeClusterFolder()
                                folderOverlay.requestOrganizeCluster(cid)
                            }
                        }
                    }

                    ToolButton {
                        text: "×"
                        font.pixelSize: 18
                        onClicked: backend.closeClusterFolder()
                    }
                }
            }

            Rectangle { Layout.fillWidth: true; height: 1; color: Qt.rgba(1, 1, 1, 0.08) }

            // Folder Contents: Grid View (familiar thumbnail folder)
            GridView {
                id: grid
                visible: folderOverlay.gridView
                Layout.fillWidth: true
                Layout.fillHeight: true
                anchors.margins: 16
                leftMargin: 18
                rightMargin: 18
                topMargin: 16
                bottomMargin: 16
                clip: true
                cellWidth: Math.max(220, Math.floor((width - 36) / Math.max(1, Math.floor((width - 36) / 240))))
                cellHeight: 224
                model: folderOverlay.members

                delegate: Item {
                    width: grid.cellWidth
                    height: grid.cellHeight

                    Rectangle {
                        id: tile
                        anchors.fill: parent
                        anchors.margins: 7
                        radius: Math.min(6, theme.radius)
                        color: tileHover.hovered ? Qt.rgba(1, 1, 1, 0.08) : Qt.rgba(1, 1, 1, 0.04)
                        border.color: tileHover.hovered ? theme.accent : Qt.rgba(1, 1, 1, 0.08)
                        border.width: 1
                        clip: true

                        HoverHandler { id: tileHover }

                        ColumnLayout {
                            anchors.fill: parent
                            spacing: 0

                            // Thumbnail area (click to open in video player)
                            Item {
                                Layout.fillWidth: true
                                Layout.preferredHeight: 124

                                Image {
                                    anchors.fill: parent
                                    source: "image://nebula/media/" + modelData.mediaId
                                    fillMode: Image.PreserveAspectCrop
                                    asynchronous: false
                                    cache: false
                                }

                                // Duration badge
                                Rectangle {
                                    visible: (modelData.duration || "").length > 0
                                    anchors.right: parent.right
                                    anchors.bottom: parent.bottom
                                    anchors.margins: 6
                                    height: 18
                                    width: durTxt.implicitWidth + 10
                                    radius: 3
                                    color: Qt.rgba(0, 0, 0, 0.78)
                                    Text {
                                        id: durTxt
                                        anchors.centerIn: parent
                                        text: modelData.duration || ""
                                        color: "#f8fafc"
                                        font.pixelSize: 10
                                        font.weight: Font.DemiBold
                                    }
                                }

                                // GMM membership probability badge
                                Rectangle {
                                    anchors.left: parent.left
                                    anchors.top: parent.top
                                    anchors.margins: 6
                                    height: 18
                                    width: probTxt.implicitWidth + 10
                                    radius: 3
                                    color: Qt.rgba(0, 0, 0, 0.72)
                                    Text {
                                        id: probTxt
                                        anchors.centerIn: parent
                                        text: Math.round((modelData.clusterProb || 1.0) * 100) + "% GMM"
                                        color: "#cbd5e1"
                                        font.pixelSize: 10
                                    }
                                }

                                MouseArea {
                                    anchors.fill: parent
                                    cursorShape: Qt.PointingHandCursor
                                    onClicked: backend.openMediaById(modelData.mediaId)
                                }
                            }

                            // File name, section tags, and Play / 4D Snake actions
                            ColumnLayout {
                                Layout.fillWidth: true
                                Layout.fillHeight: true
                                Layout.margins: 8
                                spacing: 4

                                Text {
                                    Layout.fillWidth: true
                                    text: modelData.filename
                                    color: "#f1f5f9"
                                    font.pixelSize: 12
                                    font.weight: Font.DemiBold
                                    elide: Text.ElideMiddle
                                }

                                Text {
                                    Layout.fillWidth: true
                                    text: modelData.sectionTags || modelData.resolution || ""
                                    color: "#8f9bb3"
                                    font.pixelSize: 10
                                    elide: Text.ElideRight
                                }

                                Item { Layout.fillHeight: true }

                                RowLayout {
                                    Layout.fillWidth: true
                                    spacing: 6

                                    Rectangle {
                                        height: 22
                                        width: playLbl.implicitWidth + 14
                                        radius: Math.min(3, theme.radius)
                                        color: Qt.rgba(1, 1, 1, 0.10)
                                        Text {
                                            id: playLbl
                                            anchors.centerIn: parent
                                            text: qsTr("Play")
                                            color: "#f8fafc"
                                            font.pixelSize: 10
                                            font.weight: Font.DemiBold
                                        }
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: backend.openMediaById(modelData.mediaId)
                                        }
                                    }

                                    Rectangle {
                                        visible: (modelData.sectionCount || 0) > 0
                                        height: 22
                                        width: snakeLbl.implicitWidth + 14
                                        radius: Math.min(3, theme.radius)
                                        color: Qt.alpha(theme.accent, 0.18)
                                        border.color: Qt.alpha(theme.accent, 0.55)
                                        border.width: 1
                                        Text {
                                            id: snakeLbl
                                            anchors.centerIn: parent
                                            text: qsTr("4D Snake (%1)").arg(modelData.sectionCount || 0)
                                            color: theme.accent
                                            font.pixelSize: 10
                                            font.weight: Font.DemiBold
                                        }
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: backend.inspectVideoSnakeById(modelData.mediaId)
                                        }
                                    }

                                    Rectangle {
                                        height: 22
                                        width: simLbl.implicitWidth + 12
                                        radius: Math.min(3, theme.radius)
                                        color: Qt.rgba(1, 1, 1, 0.07)
                                        Text {
                                            id: simLbl
                                            anchors.centerIn: parent
                                            text: qsTr("Similar")
                                            color: "#cbd5e1"
                                            font.pixelSize: 10
                                        }
                                        MouseArea {
                                            anchors.fill: parent
                                            cursorShape: Qt.PointingHandCursor
                                            onClicked: {
                                                backend.closeClusterFolder()
                                                backend.findSimilarToMedia(modelData.index)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Folder Contents: List View (classic file-manager rows)
            ListView {
                id: list
                visible: !folderOverlay.gridView
                Layout.fillWidth: true
                Layout.fillHeight: true
                topMargin: 10
                bottomMargin: 10
                leftMargin: 16
                rightMargin: 16
                spacing: 6
                clip: true
                model: folderOverlay.members

                delegate: Rectangle {
                    width: list.width - 32
                    height: 62
                    radius: Math.min(4, theme.radius)
                    color: rowHover.hovered ? Qt.rgba(1, 1, 1, 0.08) : Qt.rgba(1, 1, 1, 0.035)
                    border.color: rowHover.hovered ? theme.accent : Qt.rgba(1, 1, 1, 0.06)
                    border.width: 1

                    HoverHandler { id: rowHover }

                    RowLayout {
                        anchors.fill: parent
                        anchors.margins: 6
                        spacing: 12

                        Image {
                            Layout.preferredWidth: 88
                            Layout.preferredHeight: 50
                            source: "image://nebula/media/" + modelData.mediaId
                            fillMode: Image.PreserveAspectCrop
                            asynchronous: false
                            cache: false
                        }

                        ColumnLayout {
                            Layout.fillWidth: true
                            spacing: 2
                            Text {
                                Layout.fillWidth: true
                                text: modelData.filename
                                color: "#f8fafc"
                                font.pixelSize: 13
                                font.weight: Font.DemiBold
                                elide: Text.ElideMiddle
                            }
                            Text {
                                Layout.fillWidth: true
                                text: [modelData.duration, modelData.resolution, modelData.sectionTags].filter(function(x){ return x && x.length > 0 }).join("  ·  ")
                                color: "#8f9bb3"
                                font.pixelSize: 11
                                elide: Text.ElideRight
                            }
                        }

                        Text {
                            text: Math.round((modelData.clusterProb || 1.0) * 100) + "% GMM"
                            color: "#94a3b8"
                            font.pixelSize: 11
                        }

                        Button {
                            text: qsTr("4D Snake")
                            flat: true
                            font.pixelSize: 11
                            visible: (modelData.sectionCount || 0) > 0
                            onClicked: backend.inspectVideoSnakeById(modelData.mediaId)
                        }

                        Button {
                            text: qsTr("Play")
                            flat: true
                            font.pixelSize: 11
                            onClicked: backend.openMediaById(modelData.mediaId)
                        }
                    }
                }
            }
        }
    }
}
