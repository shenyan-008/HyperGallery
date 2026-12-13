# HyperGallery · Docker 傻瓜化一键部署手册

零命令行参数记忆，直接打开**中文数字交互菜单**即可完成环境自检、自动测速国内源、AI 模型一键断点续传下载与容器启动：

- **Windows**：直接双击仓库根目录的 **`start_docker.bat`**（自动检测并启动 Docker Desktop、支持鼠标弹窗选择照片文件夹）。
- **Linux / NAS SSH**：直接运行仓库根目录的 **`bash start_docker.sh`**（全新空 Ubuntu 服务器未装 Docker 时，会自动询问并一键安装 Docker + NVIDIA GPU 支持）。
- **群晖 DSM 纯图形界面（零命令行）**：在菜单按 **`9`** 一键生成 `dist/Gallery-App-NAS-<版本>/` 离线包 → Container Manager 导入 `gallery-app-amd64.tar` → 拖入覆盖配置 → 点「构建」即用。

---

## 交互菜单 9 大功能一览

运行 `start_docker.bat` 或 `bash start_docker.sh` 后输入数字即可：

1. **一键向导部署 / 启动服务**：
   - 自动检测显卡并推荐模式（`all-in-one` 单机一体自动配对 / `worker` 纯 1–10 卡算力机 / `nas` 零 PyTorch 极轻量控制端）；
   - 自动测速启用清华 TUNA + HF-Mirror 国内高速镜像；
   - 自动检测 5 套 AI 模型（8.9 GB）是否齐全，缺模型时可**一键国内镜像断点续传下载 + SHA-256 验签**（宿主机无需安装 Python，自动在容器内执行）；
   - 单机一体模式自动完成控制端与本地 GPU Worker 握手绑定；纯算力模式自动打印「节点名称 + 局域网地址 + 访问密钥」卡片。
2. **查看运行状态与显卡 / 11 项负载巡检**
3. **AI 模型权重体检 / 一键国内镜像断点续传下载（或从本地/移动硬盘秒拷）**
4. **查看 Worker 配对地址与密钥**（直接粘贴进群晖网页端「计算节点」）
5. **查看实时日志**
6. **重启服务**
7. **停止服务**（100% 保留数据库、缩略图与模型文件）
8. **一键切换「纯手动启动 (`no`)」↔「随开机自动恢复 (`unless-stopped`)」**（无需重建容器，实时生效）
9. **一键生成群晖 NAS 傻瓜覆盖离线包 (`dist/`)**

---

## 自动化命令行直达（适合远程脚本运维）

```bash
# 1. 全新空 Ubuntu GPU 服务器：一键装 Docker + 下载 8.9GB 模型 + 启动多卡 Worker（纯手动模式示例 --restart no）
sudo bash deploy/docker/install_ubuntu_docker_nvidia.sh --china-mirror
bash start_docker.sh up --mode worker --china-mirror --worker-id gpu-server --restart no --non-interactive
bash start_docker.sh pull-models --china-mirror

# 2. 单机一体全自动拉起并自动配对
bash start_docker.sh up --mode all-in-one --china-mirror --source /path/to/photos --non-interactive

# 3. 随时切换手动 / 开机自启
bash start_docker.sh toggle-autostart --restart no
bash start_docker.sh toggle-autostart --restart unless-stopped
```
