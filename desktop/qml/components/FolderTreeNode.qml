import QtQuick
import QtQuick.Controls

Item {
    id: root
    property var node
    property int depth: 0
    property string selectedPath: ""
    signal folderSelected(string path)
    signal folderToggleRequested(string path)

    implicitWidth: 280
    implicitHeight: contentColumn.implicitHeight

    Column {
        id: contentColumn
        width: parent.width
        spacing: 2

        Rectangle {
            width: parent.width
            height: 36
            radius: 10
            color: root.selectedPath === root.node.path ? "#163149" : rowMouse.containsMouse ? "#11253a" : "transparent"

            MouseArea {
                id: rowMouse
                anchors.fill: parent
                hoverEnabled: true
                onClicked: root.folderSelected(root.node.path)
            }

            Row {
                anchors.fill: parent
                anchors.leftMargin: 8 + root.depth * 18
                anchors.rightMargin: 8
                spacing: 8

                Item {
                    width: 18
                    height: parent.height

                    Label {
                        anchors.centerIn: parent
                        text: root.node.has_children ? (root.node.expanded ? "▼" : "▶") : "•"
                        color: root.node.loading_children ? "#5dd6b5" : "#8ea3bf"
                        font.pixelSize: 11
                    }

                    MouseArea {
                        anchors.fill: parent
                        z: 2
                        enabled: root.node.has_children
                        onClicked: root.folderToggleRequested(root.node.path)
                    }
                }

                Label {
                    width: parent.width - 120
                    anchors.verticalCenter: parent.verticalCenter
                    text: root.node.name
                    color: "#eef3ff"
                    elide: Text.ElideMiddle
                }

                Label {
                    anchors.verticalCenter: parent.verticalCenter
                    text: "(" + root.node.count + ")"
                    color: "#7b8ea9"
                }
            }
        }

        Column {
            visible: root.node.expanded
            width: parent.width
            spacing: 2

            Repeater {
                model: root.node.children

                FolderTreeNode {
                    node: modelData
                    depth: root.depth + 1
                    selectedPath: root.selectedPath
                    width: parent.width
                    onFolderSelected: root.folderSelected(path)
                    onFolderToggleRequested: root.folderToggleRequested(path)
                }
            }
        }
    }
}
