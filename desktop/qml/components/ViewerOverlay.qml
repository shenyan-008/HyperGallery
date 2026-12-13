import QtMultimedia
import QtQuick
import QtQuick.Controls
import QtQuick.Layouts

Popup {
    id: root
    property var controller
    property var hostWindow
    property real imageScale: 1.0
    property real rotationAngle: 0.0
    property real panX: 0.0
    property real panY: 0.0

    anchors.centerIn: Overlay.overlay
    width: parent ? parent.width : 1280
    height: parent ? parent.height : 720
    modal: true
    focus: true
    closePolicy: Popup.NoAutoClose
    visible: controller && controller.viewerVisible
    padding: 0
    background: Rectangle { color: "#08101bcc" }

    function resetViewTransform() {
        imageScale = 1.0
        rotationAngle = 0.0
        panX = 0.0
        panY = 0.0
    }

    onVisibleChanged: {
        if (visible) {
            resetViewTransform()
            forceActiveFocus()
        } else {
            videoPlayer.stop()
        }
    }

    Connections {
        target: root.controller
        function onCurrentViewerFileChanged() {
            root.resetViewTransform()
            if (!root.controller || !root.controller.currentViewerFile || root.controller.currentViewerFile.file_type !== "video") {
                videoPlayer.stop()
            }
        }
    }

    Timer {
        interval: controller ? controller.viewerSlideshowIntervalMs : 3000
        repeat: true
        running: root.visible && controller && controller.viewerSlideshowEnabled
        onTriggered: controller.nextViewer()
    }

    AudioOutput {
        id: audioOutput
    }

    MediaPlayer {
        id: videoPlayer
        audioOutput: audioOutput
        source: (root.visible && root.controller && root.controller.currentViewerFile && root.controller.currentViewerFile.file_type === "video")
            ? (root.controller.currentViewerFile.video_url_full || "")
            : ""
        autoPlay: root.visible && root.controller && root.controller.currentViewerFile && root.controller.currentViewerFile.file_type === "video"
        videoOutput: videoOutput
    }

    Keys.onPressed: function(event) {
        if (!controller) {
            return
        }
        if (event.key === Qt.Key_Escape) {
            if (hostWindow && hostWindow.visibility === Window.FullScreen) {
                hostWindow.visibility = Window.Windowed
            } else {
                controller.closeViewer()
            }
            event.accepted = true
        } else if (event.key === Qt.Key_Right) {
            controller.nextViewer()
            event.accepted = true
        } else if (event.key === Qt.Key_Left) {
            controller.previousViewer()
            event.accepted = true
        } else if (event.key === Qt.Key_Space) {
            controller.toggleViewerSlideshow()
            event.accepted = true
        } else if (event.key === Qt.Key_F) {
            if (hostWindow) {
                hostWindow.visibility = hostWindow.visibility === Window.FullScreen ? Window.Windowed : Window.FullScreen
            }
            event.accepted = true
        } else if (event.key === Qt.Key_R) {
            rotationAngle += 90
            event.accepted = true
        } else if (event.key === Qt.Key_0) {
            resetViewTransform()
            event.accepted = true
        }
    }

    Rectangle {
        anchors.fill: parent
        color: "transparent"

        ColumnLayout {
            anchors.fill: parent
            spacing: 0

            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 56
                color: "#0d1727"
                border.color: "#22324a"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 16
                    anchors.rightMargin: 16
                    spacing: 12

                    Label {
                        text: controller && controller.currentViewerFile ? controller.currentViewerFile.filename : ""
                        color: "#f4f7ff"
                        font.pixelSize: 18
                        Layout.fillWidth: true
                        elide: Text.ElideMiddle
                    }

                    Button {
                        text: controller && controller.viewerSlideshowEnabled ? "暂停" : "播放"
                        onClicked: controller.toggleViewerSlideshow()
                    }

                    TextField {
                        id: slideshowField
                        text: controller ? (controller.viewerSlideshowIntervalMs / 1000).toString() : "3"
                        validator: DoubleValidator { bottom: 0.5; top: 600; decimals: 1 }
                        Layout.preferredWidth: 78
                        onEditingFinished: controller.setViewerSlideshowIntervalSeconds(parseFloat(text || "3"))
                    }

                    Label {
                        text: "s"
                        color: "#a3b3ca"
                    }

                    Button {
                        text: hostWindow && hostWindow.visibility === Window.FullScreen ? "退出全屏" : "全屏"
                        enabled: !!hostWindow
                        onClicked: {
                            if (hostWindow) {
                                hostWindow.visibility = hostWindow.visibility === Window.FullScreen ? Window.Windowed : Window.FullScreen
                            }
                        }
                    }

                    Button {
                        text: "关闭"
                        onClicked: controller.closeViewer()
                    }
                }
            }

            Rectangle {
                Layout.fillWidth: true
                Layout.fillHeight: true
                color: "#050912"

                Item {
                    anchors.fill: parent

                    Rectangle {
                        anchors.left: parent.left
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.leftMargin: 18
                        width: 44
                        height: 80
                        radius: 22
                        color: "#142033cc"
                        visible: controller && controller.viewerIndex > 0

                        Label {
                            anchors.centerIn: parent
                            text: "‹"
                            color: "#eff5ff"
                            font.pixelSize: 30
                        }

                        MouseArea {
                            anchors.fill: parent
                            onClicked: controller.previousViewer()
                        }
                    }

                    Rectangle {
                        anchors.right: parent.right
                        anchors.verticalCenter: parent.verticalCenter
                        anchors.rightMargin: 18
                        width: 44
                        height: 80
                        radius: 22
                        color: "#142033cc"
                        visible: controller && controller.viewerIndex < controller.galleryItems.length - 1

                        Label {
                            anchors.centerIn: parent
                            text: "›"
                            color: "#eff5ff"
                            font.pixelSize: 30
                        }

                        MouseArea {
                            anchors.fill: parent
                            onClicked: controller.nextViewer()
                        }
                    }

                    Item {
                        anchors.fill: parent
                        anchors.margins: 60

                        VideoOutput {
                            id: videoOutput
                            anchors.fill: parent
                            visible: controller && controller.currentViewerFile && controller.currentViewerFile.file_type === "video"
                            fillMode: VideoOutput.PreserveAspectFit
                        }

                        Item {
                            anchors.fill: parent
                            visible: controller && controller.currentViewerFile && controller.currentViewerFile.file_type !== "video"
                            clip: true

                            Image {
                                id: stillImage
                                anchors.centerIn: parent
                                width: parent.width
                                height: parent.height
                                source: (controller && controller.currentViewerFile && controller.currentViewerFile.file_type !== "video")
                                    ? (controller.currentViewerFile.file_url_full || "")
                                    : ""
                                asynchronous: true
                                cache: true
                                fillMode: Image.PreserveAspectFit
                                sourceSize.width: 2560
                                sourceSize.height: 2560
                                transform: [
                                    Translate { x: root.panX; y: root.panY },
                                    Scale { xScale: root.imageScale; yScale: root.imageScale; origin.x: stillImage.width / 2; origin.y: stillImage.height / 2 },
                                    Rotation { angle: root.rotationAngle; origin.x: stillImage.width / 2; origin.y: stillImage.height / 2 }
                                ]
                            }

                            MouseArea {
                                anchors.fill: parent
                                onWheel: function(wheel) {
                                    root.imageScale = Math.max(0.1, Math.min(8.0, root.imageScale + (wheel.angleDelta.y > 0 ? 0.1 : -0.1)))
                                }
                                property real startX: 0
                                property real startY: 0
                                onPressed: function(mouse) {
                                    startX = mouse.x
                                    startY = mouse.y
                                }
                                onPositionChanged: function(mouse) {
                                    if (!(mouse.buttons & Qt.LeftButton)) {
                                        return
                                    }
                                    root.panX += mouse.x - startX
                                    root.panY += mouse.y - startY
                                    startX = mouse.x
                                    startY = mouse.y
                                }
                            }
                        }
                    }
                }
            }

            Rectangle {
                Layout.fillWidth: true
                Layout.preferredHeight: 54
                color: "#0d1727"
                border.color: "#22324a"

                RowLayout {
                    anchors.fill: parent
                    anchors.leftMargin: 16
                    anchors.rightMargin: 16

                    Label {
                        text: controller && controller.currentViewerFile ? controller.currentViewerFile.relative_path : ""
                        color: "#94a6c0"
                        Layout.fillWidth: true
                        elide: Text.ElideLeft
                    }

                    Label {
                        text: controller && controller.currentViewerMeta && controller.currentViewerMeta.width ?
                              (controller.currentViewerMeta.width + " × " + controller.currentViewerMeta.height) : ""
                        color: "#c7d4e8"
                    }

                    Label {
                        text: controller ? ((controller.viewerIndex + 1) + " / " + controller.galleryItems.length) : ""
                        color: "#5dd6b5"
                    }
                }
            }
        }
    }
}
