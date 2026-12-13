import QtCore
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

import "components"

ApplicationWindow {
    id: root
    width: 1600
    height: 960
    visible: true
    title: "AISmart Gallery Desktop"
    color: "#09111c"

    property var sortOptions: [
        { label: "文件名", value: "filename" },
        { label: "修改时间", value: "modified_time" },
        { label: "创建时间", value: "created_time" },
        { label: "大小", value: "size" },
        { label: "分辨率", value: "resolution" }
    ]
    property var typeOptions: [
        { label: "全部", value: "" },
        { label: "图片", value: "image" },
        { label: "视频", value: "video" }
    ]

    Shortcut {
        sequence: "F11"
        onActivated: root.visibility = root.visibility === Window.FullScreen ? Window.Windowed : Window.FullScreen
    }

    Rectangle {
        anchors.fill: parent
        gradient: Gradient {
            GradientStop { position: 0.0; color: "#0d1625" }
            GradientStop { position: 1.0; color: "#060b13" }
        }
    }

    ColumnLayout {
        anchors.fill: parent
        spacing: 0

        Rectangle {
            Layout.fillWidth: true
            Layout.preferredHeight: 54
            color: "#0f1827"
            border.color: "#1d2a3d"

            RowLayout {
                anchors.fill: parent
                anchors.leftMargin: 18
                anchors.rightMargin: 18
                spacing: 14

                Label {
                    text: "AISmart Gallery Desktop"
                    color: "#e8f0ff"
                    font.pixelSize: 19
                    font.bold: true
                }

                Rectangle {
                    Layout.fillWidth: true
                    height: 36
                    radius: 18
                    color: "#121e31"
                    border.color: "#24334a"

                    RowLayout {
                        anchors.fill: parent
                        anchors.leftMargin: 14
                        anchors.rightMargin: 14

                        Label {
                            text: desktopController.currentFolder === "" ? "根目录" : desktopController.currentFolder
                            color: "#96a7c2"
                            elide: Text.ElideLeft
                            Layout.fillWidth: true
                        }

                        Label {
                            text: desktopController.statusMessage
                            color: "#5dd6b5"
                        }
                    }
                }
            }
        }

        Loader {
            Layout.fillWidth: true
            Layout.fillHeight: true
            active: true
            sourceComponent: desktopController.serviceAvailable ? browserView : unavailableView
        }
    }

    Component {
        id: unavailableView

        Item {
            Rectangle {
                anchors.centerIn: parent
                width: 520
                height: 280
                radius: 24
                color: "#10192a"
                border.color: "#20304a"

                Column {
                    anchors.centerIn: parent
                    spacing: 18

                    Label {
                        text: "无法连接本地服务"
                        font.pixelSize: 28
                        font.bold: true
                        color: "#f4f7ff"
                        horizontalAlignment: Text.AlignHCenter
                        width: 420
                    }

                    Label {
                        text: desktopController.errorMessage === "" ? "请先启动 FastAPI 服务，再打开桌面端。" : desktopController.errorMessage
                        wrapMode: Text.Wrap
                        color: "#93a5c0"
                        width: 420
                        horizontalAlignment: Text.AlignHCenter
                    }

                    Button {
                        text: "重新检测"
                        width: 140
                        anchors.horizontalCenter: parent.horizontalCenter
                        onClicked: desktopController.retryServiceCheck()
                    }

                    Label {
                        text: "默认服务地址: " + desktopController.serviceUrl
                        color: "#5dd6b5"
                        width: 420
                        horizontalAlignment: Text.AlignHCenter
                    }
                }
            }
        }
    }

    Component {
        id: browserView

        SplitView {
            orientation: Qt.Horizontal

            Rectangle {
                implicitWidth: 320
                color: "#0c1523"
                border.color: "#1b293d"

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 12
                    spacing: 10

                    Label {
                        text: "文件夹"
                        font.pixelSize: 18
                        color: "#f2f5ff"
                    }

                    ScrollView {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        clip: true

                        Column {
                            width: parent.width
                            spacing: 2

                            Repeater {
                                model: desktopController.folderTreeFlat

                                Rectangle {
                                    width: parent.width
                                    height: 36
                                    radius: 10
                                    color: desktopController.currentFolder === modelData.path ? "#163149" : folderMouse.containsMouse ? "#11253a" : "transparent"

                                    MouseArea {
                                        id: folderMouse
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        onClicked: desktopController.navigateFolder(modelData.path)
                                    }

                                    Row {
                                        anchors.fill: parent
                                        anchors.leftMargin: 8 + (modelData.depth * 18)
                                        anchors.rightMargin: 8
                                        spacing: 8

                                        Item {
                                            width: 18
                                            height: parent.height

                                            Label {
                                                anchors.centerIn: parent
                                                text: modelData.has_children ? (modelData.expanded ? "▼" : "▶") : "•"
                                                color: modelData.loading_children ? "#5dd6b5" : "#8ea3bf"
                                                font.pixelSize: 11
                                            }

                                            MouseArea {
                                                anchors.fill: parent
                                                z: 2
                                                enabled: modelData.has_children
                                                onClicked: desktopController.toggleFolder(modelData.path)
                                            }
                                        }

                                        Label {
                                            width: parent.width - 120
                                            anchors.verticalCenter: parent.verticalCenter
                                            text: modelData.name
                                            color: "#eef3ff"
                                            elide: Text.ElideMiddle
                                        }

                                        Label {
                                            anchors.verticalCenter: parent.verticalCenter
                                            text: "(" + modelData.count + ")"
                                            color: "#7b8ea9"
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            Rectangle {
                SplitView.fillWidth: true
                color: "#0a111d"

                ColumnLayout {
                    anchors.fill: parent
                    anchors.margins: 14
                    spacing: 14

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10

                        ComboBox {
                            id: sortBox
                            model: root.sortOptions
                            textRole: "label"
                            valueRole: "value"
                            onActivated: desktopController.setSortBy(currentValue)
                            Component.onCompleted: currentIndex = indexOfValue(desktopController.sortBy)
                        }

                        ComboBox {
                            id: orderBox
                            model: [
                                { label: "升序", value: "asc" },
                                { label: "降序", value: "desc" }
                            ]
                            textRole: "label"
                            valueRole: "value"
                            onActivated: desktopController.setSortOrder(currentValue)
                            Component.onCompleted: currentIndex = indexOfValue(desktopController.sortOrder)
                        }

                        ComboBox {
                            id: typeBox
                            model: root.typeOptions
                            textRole: "label"
                            valueRole: "value"
                            onActivated: desktopController.setFileType(currentValue)
                            Component.onCompleted: currentIndex = indexOfValue(desktopController.fileType)
                        }

                        Item { Layout.fillWidth: true }

                        Label {
                            text: "共 " + desktopController.total + " 项"
                            color: "#90a0b8"
                        }
                    }

                    Rectangle {
                        Layout.fillWidth: true
                        Layout.fillHeight: true
                        radius: 18
                        color: "#0f1826"
                        border.color: "#1d2b40"

                        GridView {
                            id: galleryView
                            anchors.fill: parent
                            anchors.margins: 12
                            model: desktopController.galleryItems
                            cellWidth: 196
                            cellHeight: 238
                            reuseItems: true
                            cacheBuffer: 2400
                            clip: true

                            delegate: Item {
                                width: galleryView.cellWidth
                                height: galleryView.cellHeight

                                Rectangle {
                                    anchors.fill: parent
                                    anchors.margins: 6
                                    radius: 16
                                    color: mouseArea.containsMouse ? "#162339" : "#101927"
                                    border.color: mouseArea.containsMouse ? "#4fd7bc" : "#1f3048"

                                    Column {
                                        anchors.fill: parent
                                        anchors.margins: 10
                                        spacing: 8

                                        Rectangle {
                                            width: parent.width
                                            height: 176
                                            radius: 12
                                            color: "#0b121d"
                                            border.color: "#1c2a3d"
                                            clip: true

                                            Image {
                                                anchors.fill: parent
                                                anchors.margins: 2
                                                source: modelData.thumb_url_full
                                                asynchronous: true
                                                cache: true
                                                fillMode: Image.PreserveAspectFit
                                                sourceSize.width: 360
                                                sourceSize.height: 360
                                            }

                                            Rectangle {
                                                anchors.right: parent.right
                                                anchors.bottom: parent.bottom
                                                anchors.margins: 8
                                                radius: 10
                                                color: "#12263f"
                                                visible: modelData.file_type === "video"
                                                width: 46
                                                height: 24

                                                Label {
                                                    anchors.centerIn: parent
                                                    text: "视频"
                                                    color: "#b5ddff"
                                                    font.pixelSize: 11
                                                }
                                            }
                                        }

                                        Label {
                                            width: parent.width
                                            text: modelData.filename
                                            color: "#eef3ff"
                                            elide: Text.ElideMiddle
                                        }

                                        Label {
                                            width: parent.width
                                            text: modelData.relative_path
                                            color: "#7f91ab"
                                            elide: Text.ElideLeft
                                            font.pixelSize: 11
                                        }
                                    }

                                    MouseArea {
                                        id: mouseArea
                                        anchors.fill: parent
                                        hoverEnabled: true
                                        onClicked: desktopController.openViewer(index)
                                    }
                                }
                            }

                            ScrollBar.vertical: ScrollBar {}
                        }

                        BusyIndicator {
                            anchors.centerIn: parent
                            running: desktopController.loadingGallery
                            visible: running
                        }
                    }

                    RowLayout {
                        Layout.fillWidth: true
                        spacing: 10

                        Button {
                            text: "上一页"
                            enabled: desktopController.currentPage > 1
                            onClicked: desktopController.goToPreviousPage()
                        }

                        Label {
                            text: desktopController.currentPage + " / " + desktopController.totalPages
                            color: "#eef3ff"
                        }

                        Button {
                            text: "下一页"
                            enabled: desktopController.currentPage < desktopController.totalPages
                            onClicked: desktopController.goToNextPage()
                        }

                        SpinBox {
                            id: pageBox
                            from: 1
                            to: Math.max(1, desktopController.totalPages)
                            editable: true
                            Component.onCompleted: value = desktopController.currentPage

                            Connections {
                                target: desktopController
                                function onCurrentPageChanged() {
                                    if (pageBox.value !== desktopController.currentPage) {
                                        pageBox.value = desktopController.currentPage
                                    }
                                }
                                function onTotalPagesChanged() {
                                    const maxPage = Math.max(1, desktopController.totalPages)
                                    if (pageBox.value > maxPage) {
                                        pageBox.value = maxPage
                                    }
                                }
                            }
                        }

                        Button {
                            text: "跳转"
                            onClicked: desktopController.goToPage(pageBox.value)
                        }

                        Item { Layout.fillWidth: true }
                    }
                }
            }
        }
    }

    ViewerOverlay {
        id: viewerOverlay
        controller: desktopController
        hostWindow: root
    }

    Column {
        visible: false
        Repeater {
            model: desktopController.thumbnailCache.prefetchUrls
            Image {
                width: 1
                height: 1
                visible: false
                asynchronous: true
                cache: true
                sourceSize: Qt.size(360, 360)
                source: modelData
            }
        }
    }
}

