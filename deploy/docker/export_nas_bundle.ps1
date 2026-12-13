# PURPOSE: One-click builder & verifier for overwrite-ready Synology NAS offline package (dist/Gallery-App-NAS-<sha>/).
# WHEN: Preparing a zero-PyTorch drag-and-drop Synology Container Manager release on Windows.
[CmdletBinding()]
param(
    [string]$NasPhotosPath = "/volume1/photo",
    [int]$Port = 37424,
    [int]$Puid = 1026,
    [int]$Pgid = 100,
    [string]$SupplementaryGids = "101",
    [switch]$ChinaMirror,
    [switch]$KeepDockerCache
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir "..\..")).Path
$Utf8NoBom = New-Object System.Text.UTF8Encoding($false)

Push-Location $RepoRoot
try {
    Write-Output "[nas-export] 1/5 检查并启动 Docker Desktop ..."
    cmd /c "docker info --format {{.ServerVersion}} >nul 2>nul"
    if ($LASTEXITCODE -ne 0) {
        cmd /c "docker desktop start"
        if ($LASTEXITCODE -ne 0) { throw "无法自动启动 Docker Desktop，请先手动打开 Docker Desktop。" }
    }

    $sha = "release"
    try {
        $gitSha = (git -c "safe.directory=$($RepoRoot -replace '\\','/')" rev-parse --short HEAD 2>$null).Trim()
        if ($gitSha) { $sha = $gitSha }
    } catch {}

    $img = "aismart-gallery-nas:$sha"
    $distRoot = Join-Path $RepoRoot "dist"
    $bundleDir = Join-Path $distRoot "Gallery-App-NAS-$sha"
    $tarPath = Join-Path $bundleDir "gallery-app-amd64.tar"

    Write-Output "[nas-export] 2/5 构建精简零 PyTorch Linux/AMD64 镜像 ($img) ..."
    $buildArgs = @("build", "--platform", "linux/amd64", "-f", "docker/nas-app.Dockerfile", "--build-arg", "GALLERY_APP_REVISION=$sha")
    if ($ChinaMirror) {
        $buildArgs += @("--build-arg", "APT_MIRROR=mirrors.tuna.tsinghua.edu.cn", "--build-arg", "PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple")
    }
    $buildArgs += @("-t", $img, ".")
    & docker @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "docker build 失败 ($LASTEXITCODE)" }

    Write-Output "[nas-export] 3/5 校验镜像纯净度（确认零 PyTorch/CUDA/ONNX/OpenCV）..."
    docker run --rm --platform linux/amd64 --entrypoint python $img -c "import importlib.util as u; bad=[m for m in ('torch','torchvision','onnxruntime','cv2','insightface','open_clip','timm','transformers') if u.find_spec(m)]; assert not bad, bad"
    if ($LASTEXITCODE -ne 0) { throw "精简镜像纯净度校验未通过" }

    Write-Output "[nas-export] 4/5 生成无 BOM 配置文件并导出 $tarPath ..."
    New-Item -ItemType Directory -Force -Path (Join-Path $bundleDir "data") | Out-Null

    $composeContent = @"
# AISmart Gallery 群晖 NAS 离线部署 Compose（仅加载已导入的本地镜像，不含 build）
# 默认以内核级只读（:ro）挂载群晖原生照片目录 $NasPhotosPath，严禁篡改原件。
services:
  gallery-nas:
    image: `${GALLERY_NAS_IMAGE:-$img}
    pull_policy: missing
    container_name: aismart-gallery-nas
    user: "0:0"
    restart: unless-stopped
    environment:
      TZ: `${TZ:-Asia/Shanghai}
      PUID: "`${PUID:-$Puid}"
      PGID: "`${PGID:-$Pgid}"
      SUPPLEMENTARY_GIDS: "`${SUPPLEMENTARY_GIDS:-$SupplementaryGids}"
      AISMART_APP_CPU_ONLY: "1"
      AISMART_DEFAULT_PROFILE: `${GALLERY_DATABASE_PROFILE:-nas}
      AISMART_LIBRARY_1_PROFILE: `${GALLERY_DATABASE_PROFILE:-nas}
      AISMART_LIBRARY_1_DATABASE_PROFILE: `${GALLERY_DATABASE_PROFILE:-nas}
      AISMART_LIBRARY_1_NAME: `${GALLERY_LIBRARY_NAME:-Synology Photos}
      AISMART_LIBRARY_1_SOURCE_DIR: /library
      AISMART_LIBRARY_1_DATABASE_DIR: /data
      AISMART_LIBRARY_1_PORT: "37424"
      AISMART_REMOTE_COMPUTE_MODE: `${GALLERY_REMOTE_COMPUTE_MODE:-remote_only}
      AISMART_ALLOW_LAN_HTTP_WORKERS: `${GALLERY_ALLOW_LAN_HTTP_WORKERS:-1}
      AISMART_LOCAL_SCENE_BACKEND: `${AISMART_LOCAL_SCENE_BACKEND:-onnx}
      ITOI_MODEL: `${ITOI_MODEL:-clip}
      CLIP_MODEL_NAME: `${CLIP_MODEL_NAME:-ViT-H-14}
      CLIP_PRETRAINED: `${CLIP_PRETRAINED:-laion2b_s32b_b79k}
    ports:
      - "`${GALLERY_NAS_PORT:-$Port}:37424"
    volumes:
      - `${GALLERY_SOURCE_DIR:-$NasPhotosPath}:/library:ro
      - `${GALLERY_DATA_DIR:-./data}:/data:rw
    tmpfs:
      - /run/gallery-secrets:uid=0,gid=0,mode=0700
      - /app/logs:uid=`${PUID:-$Puid},gid=`${PGID:-$Pgid},mode=0700
    security_opt:
      - no-new-privileges:true
"@ -replace "`r`n", "`n"

    $envContent = @"
GALLERY_NAS_IMAGE=$img
GALLERY_NAS_PORT=$Port
GALLERY_LIBRARY_NAME=Synology Photos
GALLERY_DATABASE_PROFILE=nas
GALLERY_SOURCE_DIR=$NasPhotosPath
GALLERY_DATA_DIR=./data
GALLERY_REMOTE_COMPUTE_MODE=remote_only
GALLERY_ALLOW_LAN_HTTP_WORKERS=1
PUID=$Puid
PGID=$Pgid
SUPPLEMENTARY_GIDS=$SupplementaryGids
TZ=Asia/Shanghai
"@ -replace "`r`n", "`n"

    $readmeContent = @"
AISmart Gallery 群晖 NAS 傻瓜覆盖离线包 ($img)
================================================================

3 步无脑安装 / 升级指南：
1. 打开群晖【Container Manager】→【映像】→【新增】→【从文件添加】，上传并导入本目录的 gallery-app-amd64.tar。
2. 首次安装：把整个文件夹上传到群晖（例如 /docker/gallery）；
   升级旧版：保留群晖原目录里的 data 文件夹不动，把本目录除 data 外的全部文件拖进去直接覆盖。
3. 打开【Container Manager】→【项目】→ 选中（或新增指向该目录的）项目 → 右上角【操作】→ 点【构建】。
   启动后浏览器打开 http://<群晖IP>:$Port/ 即可使用！

连接外部 GPU 算力节点（Windows 双击 start_worker.bat 或 Linux 双击/运行 bash start_docker.sh）：
- 在网页右上角点【计算节点】，填入节点地址（如 http://192.168.1.100:8790）与终端打印的密钥，点保存即刻生效。
"@ -replace "`r`n", "`n"

    [System.IO.File]::WriteAllText((Join-Path $bundleDir "docker-compose.yml"), $composeContent + "`n", $Utf8NoBom)
    [System.IO.File]::WriteAllText((Join-Path $bundleDir ".env"), $envContent + "`n", $Utf8NoBom)
    [System.IO.File]::WriteAllText((Join-Path $bundleDir "README-NAS.txt"), $readmeContent + "`n", $Utf8NoBom)

    if (Test-Path $tarPath) { Remove-Item -Force $tarPath }
    docker save -o $tarPath $img
    if ($LASTEXITCODE -ne 0) { throw "docker save 失败 ($LASTEXITCODE)" }

    $hash = (Get-FileHash -Algorithm SHA256 -Path $tarPath).Hash.ToLowerInvariant()
    [System.IO.File]::WriteAllText((Join-Path $bundleDir "SHA256SUMS.txt"), "$hash  gallery-app-amd64.tar`n", $Utf8NoBom)

    Write-Output "[nas-export] 5/5 回环验证 docker load 并清理旧离线包 ..."
    docker rmi -f $img | Out-Null
    docker load -i $tarPath
    if ($LASTEXITCODE -ne 0) { throw "docker load 回环校验失败" }

    Get-ChildItem -Directory $distRoot -Filter "Gallery-App-NAS-*" | Where-Object { $_.FullName -ne $bundleDir } | ForEach-Object {
        Write-Output "[nas-export] 清理旧版离线包: $($_.Name)"
        Remove-Item -Recurse -Force $_.FullName
    }

    if (-not $KeepDockerCache) {
        docker rmi -f $img | Out-Null
        docker system prune -a --volumes -f | Out-Null
        docker builder prune -a -f | Out-Null
    }

    $mb = [math]::Round((Get-Item $tarPath).Length / 1MB, 2)
    Write-Output ""
    Write-Output "=================================================================="
    Write-Output "  群晖 NAS 离线包生成完毕！"
    Write-Output "  输出目录 : $bundleDir"
    Write-Output "  镜像大小 : $mb MB"
    Write-Output "  SHA-256  : $hash"
    Write-Output "=================================================================="
} finally {
    Pop-Location
}
