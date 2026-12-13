# 群晖 NAS + 外部 PC 远程算力节点部署指南（轻重全负载卸载）

针对 **低配群晖 / 威联通 / ARM / Celeron NAS**，AISmart Gallery 支持将 **全部耗 CPU / GPU 的轻重负载** 透明卸载到局域网内的 Windows / Linux PC 或独显服务器：

- **NAS 端职责**：仅保留只读照片目录访问、Web 展示界面、SQLite 元数据唯一写入者、轻量文件扫描与断点状态管理（**无需安装 PyTorch / CUDA / OpenCV，镜像极轻**）。
- **外部 PC / Worker 端职责**：无状态接收局域网字节流并返回计算结果（**绝不访问 NAS 文件路径、绝不写 SQLite、绝不留存原图**）。

## 1. 支持远程卸载的全负载清单

| 分类 | 任务 | Worker 端点 | 硬件利用 | 弱 NAS 离线保护 |
|---|---|---|---|---|
| **轻/中负载媒体** | 图片/GIF/PSD/视频封面缩略图 | `POST /v2/media/thumbnail` | PC 多核 CPU / pyvips / FFmpeg | `remote_only` 绝不烧 NAS CPU，断点保留 |
| **轻/中负载媒体** | 主色调提取（KMeans） | `POST /v2/media/color` | PC 多核 CPU | 同上 |
| **轻/中负载媒体** | 缩略图 + 主色调合并扇出 | `POST /v2/media/process` | 一次上传、双任务并发 | 省一半局域网带宽 |
| **轻/中负载媒体** | MKV/HEVC/AVI 视频实时转码 | `POST /v2/media/video-transcode` | NVENC 硬件编码（自动回退 x264） | `remote_only` 返回 503 不卡死 NAS |
| **重负载 AI** | 以图搜图建库 & **在线搜图查询** | `POST /v2/ai/infer` | GPU / CPU，与主库模型精确对齐（CLIP ViT-H-14 1024d / MobileNetV3） | NAS 无需装 PyTorch 也能以图搜图 |
| **重负载 AI** | 以图搜视频（整视频抽帧+编码） | `POST /v2/media/video-index` | Worker 全程解码抽帧 + GPU 编码 | NAS 零 4K 视频解码负担 |
| **重负载 AI** | WD14 / RAM++ / Places365 打标 | `POST /v2/ai/infer` | GPU / CPU | 支持断点续传 |
| **重负载 AI** | InsightFace 人脸检测 & 裁剪 | `POST /v2/ai/infer` | GPU / CPU | 支持断点续传 |
| **重负载 AI** | 人脸聚类（FAISS / CPU） | `POST /v1/jobs` | GPU / CPU | 支持断点续传 |

> **说明**：磁盘文件扫描与扩展名伪装检测本身是纯本地磁盘 I/O，留在 NAS 本地最快。

## 2. 三步极速上手（群晖 NAS ↔ Windows PC）

### 第一步：在你的 Windows PC 上一键启动算力节点
1. 双击项目根目录的 [`start_worker.bat`](../start_worker.bat)（默认自动检测本机 CPU + CUDA GPU，监听 `0.0.0.0:8790`，首次启动会在 `database/worker/worker_access.token` 自动生成 32 字节安全密钥）。
2. 如需纯 CPU 模式（无独显 PC），可运行：`start_worker.bat --role cpu-only`。
3. 运行 `start_worker.bat --print-token` 复制访问密钥，并记下控制台显示的 `LAN URL`（例如 `http://192.168.1.100:8790`）。

### 第二步：在群晖 Container Manager 部署轻量控制器
1. 将仓库目录（或构建好的镜像）放入群晖，修改 [`compose.nas.yaml`](../compose.nas.yaml) 中的 `GALLERY_SOURCE_DIR`（如 `/volume1/photos`）和 `GALLERY_DATA_DIR`。
2. 启动容器后访问 `http://<群晖IP>:37424/`（强烈建议同时点击右上角 **「登录保护」** 开启密码认证）。

### 第三步：在网页「计算节点（Compute Nodes）」一键纳管 PC
1. 打开网页顶部 **「计算节点」**。
2. 在左侧 **「算力执行策略」** 选择：
   - **仅远程算力（Remote Only）**：推荐给低配群晖！PC 关机时任务优雅暂停并保留断点，绝不把 NAS CPU 跑满；PC 开机后重新触发即从断点无缝续传。
   - **优先远程算力，离线降级本地（Remote Preferred）**：PC 开机时全力走 PC，PC 关机时小批任务自动降级 NAS 本地。
   - 如使用内网直连，勾选 **「允许局域网私有网段 HTTP 算力节点」**（仅允许 RFC1918 / Tailscale / 本机回环，严禁公网明文 HTTP）并点击 **「保存策略并生效」**。
3. 在右侧 **「添加局域网 / HTTPS 算力节点」** 填入节点名、PC 的 `LAN URL` 与复制的访问密钥，点击 **「测试连通并添加节点」** 即可实时看到 PC 的 CPU 核心数、GPU 型号/显存、网络延迟和全部支持的轻重负载。

## 3. 安全边界
- 访问密钥仅存放在控制器私有 `database/<profile>/compute/tokens/<node>.token`（POSIX `0600`），SQLite 与所有 GET 接口均不存不返明文。
- 内网明文 HTTP 严格限定私有局域网与 Tailscale 网段，拒绝公网 IP 及 `169.254.169.254` 云元数据地址；跨公网连接请使用 HTTPS / mTLS 配对包。
