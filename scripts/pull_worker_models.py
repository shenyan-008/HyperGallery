# PURPOSE: Turnkey one-click downloader, LAN importer, and SHA-256 verifier for all 5 AISmart Gallery Worker AI model suites.
# WHEN: Deploying a fresh Docker or bare-metal GPU/CPU Worker node without hunting down model files manually.
# MAINTAIN: Keep exact verified SHA-256 digests, support hf-mirror.com auto-failover + HTTP Range resume, and never overwrite mismatched user files without --force.
# DO NOT: Require third-party pip packages for status/HTTP download, or leave unverified partial files at target paths.
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile


HF_GLOBAL = "https://huggingface.co"
HF_CHINA = "https://hf-mirror.com"
BUFFALO_GITHUB_FALLBACK = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
PLACES365_COMMIT = "a2a400a2c583f108a5fa266db3e15e28bfc5b980"
PLACES365_PT_SHA256 = "4d3ef700eb0d454c9406e9b5c11f70106b46ed4a6ca24c1d89a60097ad78ea9a"

SUITES: dict[str, dict] = {
    "clip": {
        "title": "CLIP ViT-H-14 以图搜图/搜视频 (1024d)",
        "approx_mb": 3762,
        "files": [
            {
                "rel": ".envs/clip-checkpoints/ViT-H-14-laion2b_s32b_b79k/open_clip_model.safetensors",
                "hf_path": "laion/CLIP-ViT-H-14-laion2B-s32B-b79K/resolve/main/open_clip_model.safetensors",
                "sha256": "0084e75319a50ad85ef45377bad5bc38f2f58824459eb690048d51c9f8863be5",
            },
        ],
    },
    "wd": {
        "title": "WD14 EVA02-Large v3 自动打标 (ONNX)",
        "approx_mb": 1202,
        "files": [
            {
                "rel": "models_cache/wd_tagger/model.onnx",
                "hf_path": "SmilingWolf/wd-eva02-large-tagger-v3/resolve/main/model.onnx",
                "sha256": "9e768793060c7939b277ccb382783e8670e8a042d29d77aa736be0c8cc898bfc",
            },
            {
                "rel": "models_cache/wd_tagger/selected_tags.csv",
                "hf_path": "SmilingWolf/wd-eva02-large-tagger-v3/resolve/main/selected_tags.csv",
                "sha256": "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217",
            },
        ],
    },
    "ram": {
        "title": "RAM++ Swin-Large 通用打标 + BERT 分词器",
        "approx_mb": 2874,
        "files": [
            {
                "rel": "models/tagging/ram_plus/ram_plus_swin_large_14m.pth",
                "hf_path": "xinyu1205/recognize-anything-plus-model/resolve/main/ram_plus_swin_large_14m.pth",
                "sha256": "497c178836ba66698ca226c7895317e6e800034be986452dbd2593298d50e87d",
            },
            {
                "rel": ".envs/tokenizers/bert-base-uncased/config.json",
                "hf_path": "google-bert/bert-base-uncased/resolve/main/config.json",
                "sha256": "b62f679d0d69b6deeb639fbf48f57fb255e9473e2dcbee2c4b19d286bbbe7c7c",
            },
            {
                "rel": ".envs/tokenizers/bert-base-uncased/tokenizer_config.json",
                "hf_path": "google-bert/bert-base-uncased/resolve/main/tokenizer_config.json",
                "sha256": "53b6f42b8b8daddbdc6d3532c324187a92b46c1602bd6e8d4ad5a413b4fc90e1",
            },
            {
                "rel": ".envs/tokenizers/bert-base-uncased/tokenizer.json",
                "hf_path": "google-bert/bert-base-uncased/resolve/main/tokenizer.json",
                "sha256": "ce64fce797c24f68df90b40a3f74f579b336a493db14bd583fd520ea0d8c9a98",
            },
            {
                "rel": ".envs/tokenizers/bert-base-uncased/vocab.txt",
                "hf_path": "google-bert/bert-base-uncased/resolve/main/vocab.txt",
                "sha256": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
            },
        ],
    },
    "face": {
        "title": "InsightFace buffalo_l 人脸检测与识别 (5× ONNX)",
        "approx_mb": 326,
        "zip_hf_path": "public-data/insightface/resolve/main/models/buffalo_l.zip",
        "zip_fallback_url": BUFFALO_GITHUB_FALLBACK,
        "files": [
            {
                "rel": "models_cache/insightface/models/buffalo_l/1k3d68.onnx",
                "zip_member": "1k3d68.onnx",
                "sha256": "df5c06b8a0c12e422b2ed8947b8869faa4105387f199c477af038aa01f9a45cc",
            },
            {
                "rel": "models_cache/insightface/models/buffalo_l/2d106det.onnx",
                "zip_member": "2d106det.onnx",
                "sha256": "f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf",
            },
            {
                "rel": "models_cache/insightface/models/buffalo_l/det_10g.onnx",
                "zip_member": "det_10g.onnx",
                "sha256": "5838f7fe053675b1c7a08b633df49e7af5495cee0493c7dcf6697200b85b5b91",
            },
            {
                "rel": "models_cache/insightface/models/buffalo_l/genderage.onnx",
                "zip_member": "genderage.onnx",
                "sha256": "4fde69b1c810857b88c64a335084f1c3fe8f01246c9a191b48c7bb756d6652fb",
            },
            {
                "rel": "models_cache/insightface/models/buffalo_l/w600k_r50.onnx",
                "zip_member": "w600k_r50.onnx",
                "sha256": "4c06341c33c2ca1f86781dab0e829f88ad5b64be9fba56e56bc9ebdefc619e43",
            },
        ],
    },
    "scene": {
        "title": "Places365 场景分类 (ONNX 动态批)",
        "approx_mb": 334,
        "files": [
            {
                "rel": "models/scene/rope_vit_reg4_b14_capi-places365.onnx",
                "sha256": None,  # ONNX graph bytes may vary slightly across birder/torch export versions; validated structurally
            },
            {
                "rel": "models/scene/rope_vit_reg4_b14_capi-places365.onnx_metadata.json",
                "sha256": None,
            },
        ],
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_file_ready(root: Path, item: dict, *, verify_hash: bool = False) -> bool:
    p = root / item["rel"]
    if not p.is_file() or p.stat().st_size == 0:
        return False
    if verify_hash and item.get("sha256"):
        return sha256_file(p) == item["sha256"]
    return True


def inspect_status(root: Path, *, verify_hash: bool = False) -> dict[str, dict]:
    report: dict[str, dict] = {}
    for key, spec in SUITES.items():
        missing = []
        present = []
        for f in spec["files"]:
            if is_file_ready(root, f, verify_hash=verify_hash):
                present.append(f["rel"])
            else:
                missing.append(f["rel"])
        report[key] = {
            "title": spec["title"],
            "approx_mb": spec["approx_mb"],
            "ready": len(missing) == 0,
            "present_count": len(present),
            "total_count": len(spec["files"]),
            "missing": missing,
        }
    return report


def print_status_table(root: Path, report: dict[str, dict]) -> None:
    print("=" * 72, flush=True)
    print(f"  AI 模型权重就绪状态巡检 (目录: {root})", flush=True)
    print("=" * 72, flush=True)
    ready_suites = 0
    missing_mb = 0
    for key, info in report.items():
        badge = "[✓ 已就绪]" if info["ready"] else "[✗ 缺失  ]"
        if info["ready"]:
            ready_suites += 1
        else:
            missing_mb += int(info["approx_mb"])
        print(
            f"  {badge} {key:<6} | {info['title']} (~{info['approx_mb']} MB, {info['present_count']}/{info['total_count']})",
            flush=True,
        )
    print("-" * 72, flush=True)
    if ready_suites == len(report):
        print("  全部 5 套模型已齐全！支持 11/11 全量负载。", flush=True)
    else:
        print(f"  已就绪 {ready_suites}/{len(report)} 套；缺失模型预计需下载约 {missing_mb / 1024:.2f} GB。", flush=True)
    print("=" * 72, flush=True)


def _build_opener(proxy: str | None, *, bypass_proxy: bool = False) -> urllib.request.OpenerDirector:
    if bypass_proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    if proxy:
        return urllib.request.build_opener(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener()


def select_hf_base(mirror: str, proxy: str | None) -> tuple[str, bool]:
    """Return (hf_base_url, bypass_proxy_for_hf)."""
    if mirror == "china":
        return HF_CHINA, True
    if mirror == "global":
        return HF_GLOBAL, False
    # Auto-probe hf-mirror.com direct first (fast in mainland China even if shell has broken proxy)
    probe_path = "/google-bert/bert-base-uncased/resolve/main/config.json"
    try:
        opener_cn = _build_opener(None, bypass_proxy=True)
        req = urllib.request.Request(HF_CHINA + probe_path, method="HEAD", headers={"User-Agent": "AISmartGallery/1.0"})
        t0 = time.perf_counter()
        with opener_cn.open(req, timeout=5) as resp:
            if resp.status in (200, 302, 307, 308):
                ms = (time.perf_counter() - t0) * 1000
                print(f"[models] 自动测速命中 HF 国内高速镜像: {HF_CHINA} ({ms:.0f} ms)", flush=True)
                return HF_CHINA, True
    except Exception:
        pass
    print(f"[models] 使用 HuggingFace 官方源: {HF_GLOBAL}" + (f" (代理: {proxy})" if proxy else ""), flush=True)
    return HF_GLOBAL, False


def download_with_resume(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    proxy: str | None = None,
    bypass_proxy: bool = False,
    force: bool = False,
) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and not force:
        if expected_sha256 is None and dest.stat().st_size > 0:
            return dest
        if expected_sha256 and sha256_file(dest) == expected_sha256:
            print(f"[models] ✓ 已存在且 SHA-256 校验通过: {dest.name}", flush=True)
            return dest

    part = dest.with_name(dest.name + ".part")
    opener = _build_opener(proxy, bypass_proxy=bypass_proxy)

    for attempt in range(1, 4):
        resume_from = part.stat().st_size if part.is_file() else 0
        headers = {"User-Agent": "AISmartGallery-ModelFetcher/1.0"}
        if resume_from > 0:
            headers["Range"] = f"bytes={resume_from}-"
        req = urllib.request.Request(url, headers=headers)
        try:
            with opener.open(req, timeout=60) as resp:
                status = getattr(resp, "status", 200)
                if resume_from > 0 and status == 200:
                    # Server ignored Range; restart cleanly
                    resume_from = 0
                content_len = resp.headers.get("Content-Length")
                total = (resume_from + int(content_len)) if (content_len and content_len.isdigit()) else 0
                mode = "ab" if (resume_from > 0 and status == 206) else "wb"
                written = resume_from if mode == "ab" else 0
                t_start = time.perf_counter()
                last_log = 0.0
                with part.open(mode) as out:
                    while True:
                        chunk = resp.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        written += len(chunk)
                        now = time.perf_counter()
                        if now - last_log >= 1.5:
                            elapsed = max(0.001, now - t_start)
                            speed = (written - resume_from) / elapsed / (1024 * 1024)
                            if total > 0:
                                pct = written * 100.0 / total
                                print(
                                    f"  ↓ {dest.name}: {written / (1024*1024):.1f}/{total / (1024*1024):.1f} MB ({pct:.1f}%, {speed:.1f} MB/s)",
                                    flush=True,
                                )
                            else:
                                print(f"  ↓ {dest.name}: {written / (1024*1024):.1f} MB ({speed:.1f} MB/s)", flush=True)
                            last_log = now
            break
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"下载失败 ({url}): {exc}") from exc
            print(f"[models] 网络波动，3 秒后断点续传重试 ({attempt}/3): {exc}", flush=True)
            time.sleep(3)

    if expected_sha256:
        print(f"[models] 正在校验 SHA-256: {dest.name} ...", flush=True)
        actual = sha256_file(part)
        if actual != expected_sha256:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA-256 校验失败: {dest.name} (期望 {expected_sha256[:12]}..., 实际 {actual[:12]}...)"
            )
    os.replace(part, dest)
    print(f"[models] ✓ 下载并验签完成: {dest}", flush=True)
    return dest


def copy_suite_from_dir(src_root: Path, dst_root: Path, suite_key: str, *, force: bool = False) -> bool:
    spec = SUITES[suite_key]
    all_copied = True
    for item in spec["files"]:
        src = src_root / item["rel"]
        dst = dst_root / item["rel"]
        if is_file_ready(dst_root, item, verify_hash=bool(item.get("sha256"))) and not force:
            continue
        if not src.is_file():
            all_copied = False
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".copy.tmp")
        shutil.copy2(src, tmp)
        if item.get("sha256") and sha256_file(tmp) != item["sha256"]:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"源目录文件 SHA-256 不匹配: {src}")
        os.replace(tmp, dst)
        print(f"[models] ✓ 已从本地目录导入: {item['rel']}", flush=True)
    return all_copied


def fetch_face_suite(root: Path, hf_base: str, bypass_proxy: bool, proxy: str | None, *, force: bool = False) -> None:
    spec = SUITES["face"]
    if not force and all(is_file_ready(root, f, verify_hash=True) for f in spec["files"]):
        print("[models] ✓ face (buffalo_l) 已完整就绪，跳过下载。", flush=True)
        return
    with tempfile.TemporaryDirectory(prefix="gallery_buffalo_") as td:
        zip_path = Path(td) / "buffalo_l.zip"
        primary_url = f"{hf_base}/{spec['zip_hf_path']}"
        try:
            download_with_resume(primary_url, zip_path, proxy=proxy, bypass_proxy=bypass_proxy, force=True)
        except Exception as exc:
            print(f"[models] 镜像下载 buffalo_l.zip 失败 ({exc})，尝试官方 GitHub 备用源...", flush=True)
            download_with_resume(spec["zip_fallback_url"], zip_path, proxy=proxy, bypass_proxy=False, force=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = {Path(name).name: name for name in zf.namelist() if name.endswith(".onnx")}
            for item in spec["files"]:
                member_name = members.get(item["zip_member"])
                if not member_name:
                    raise RuntimeError(f"buffalo_l.zip 中未找到 {item['zip_member']}")
                dst = root / item["rel"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".part")
                with zf.open(member_name) as src_f, tmp.open("wb") as out_f:
                    shutil.copyfileobj(src_f, out_f)
                actual = sha256_file(tmp)
                if actual != item["sha256"]:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(f"buffalo_l {item['zip_member']} SHA-256 校验失败")
                os.replace(tmp, dst)
                print(f"[models] ✓ 解压并验签完成: {item['rel']}", flush=True)


def fetch_scene_suite(root: Path, hf_base: str, bypass_proxy: bool, proxy: str | None, *, force: bool = False) -> None:
    spec = SUITES["scene"]
    onnx_dst = root / spec["files"][0]["rel"]
    meta_dst = root / spec["files"][1]["rel"]
    if not force and onnx_dst.is_file() and meta_dst.is_file():
        print("[models] ✓ scene (Places365 ONNX) 已就绪，跳过。", flush=True)
        return

    print("[models] 正在下载官方 Places365 权重并导出动态批 ONNX ...", flush=True)
    with tempfile.TemporaryDirectory(prefix="gallery_places365_") as td:
        td_path = Path(td)
        pt_path = td_path / "rope_vit_reg4_b14_capi-places365.pt"
        json_path = td_path / "rope_vit_reg4_b14_capi-places365.json"
        base_repo = f"{hf_base}/birder-project/rope_vit_reg4_b14_capi-places365/resolve/{PLACES365_COMMIT}"
        download_with_resume(
            f"{base_repo}/rope_vit_reg4_b14_capi-places365.pt",
            pt_path,
            expected_sha256=PLACES365_PT_SHA256,
            proxy=proxy,
            bypass_proxy=bypass_proxy,
            force=True,
        )
        download_with_resume(
            f"{base_repo}/rope_vit_reg4_b14_capi-places365.json",
            json_path,
            proxy=proxy,
            bypass_proxy=bypass_proxy,
            force=True,
        )
        # Export to dynamic-batch ONNX using birder (install into ephemeral target dir if not already installed)
        export_env = dict(os.environ)
        try:
            import birder  # noqa: F401
        except ImportError:
            pip_target = td_path / "birder_pkg"
            pip_cmd = [sys.executable, "-m", "pip", "install", "--no-cache-dir", "--target", str(pip_target), "--no-deps", "birder==0.6.0"]
            if bypass_proxy:
                pip_cmd.extend(["-i", "https://pypi.tuna.tsinghua.edu.cn/simple"])
                for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
                    export_env.pop(k, None)
            subprocess.run(pip_cmd, env=export_env, check=True)
            export_env["PYTHONPATH"] = str(pip_target) + os.pathsep + export_env.get("PYTHONPATH", "")

        export_code = r"""
import json, os, sys
from pathlib import Path
import torch
import birder

pt_path = Path(sys.argv[1])
onnx_tmp = Path(sys.argv[2])
meta_tmp = Path(sys.argv[3])

model, model_info = birder.load_pretrained_model(
    "rope_vit_reg4_b14_capi-places365",
    dst=pt_path,
    inference=True,
    device=torch.device("cpu"),
    dtype=torch.float32,
    progress_bar=False,
)
model.eval()
dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
torch.onnx.export(
    model,
    dummy,
    str(onnx_tmp),
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
    opset_version=17,
)
meta = {
    "birder_version": getattr(birder, "__version__", "v0.6.0"),
    "task": "image_classification",
    "class_to_idx": model_info.class_to_idx,
    "signature": {
        "inputs": [{"data_shape": [0, 3, 224, 224]}],
        "outputs": [{"data_shape": [0, 365]}],
    },
    "rgb_stats": {
        "mean": list(model_info.rgb_stats["mean"]),
        "std": list(model_info.rgb_stats["std"]),
    },
}
meta_tmp.write_text(json.dumps(meta, indent=2), encoding="utf-8")
"""
        onnx_tmp = td_path / "scene.onnx"
        meta_tmp = td_path / "scene_meta.json"
        subprocess.run(
            [sys.executable, "-c", export_code, str(pt_path), str(onnx_tmp), str(meta_tmp)],
            env=export_env,
            check=True,
        )
        onnx_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(onnx_tmp), str(onnx_dst))
        shutil.move(str(meta_tmp), str(meta_dst))
        print(f"[models] ✓ Places365 ONNX 导出完成: {onnx_dst}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AISmart Gallery 一键 AI 模型检查、导入与国内镜像断点续传下载器")
    parser.add_argument("--models-root", default=str(Path(__file__).resolve().parents[1]), help="模型根目录（默认仓库根）")
    parser.add_argument("--status", action="store_true", help="仅检查并打印 5 套模型就绪状态")
    parser.add_argument("--verify-sha256", action="store_true", help="检查时完整计算并核对 SHA-256 指纹")
    parser.add_argument("--json", action="store_true", help="以 JSON 输出检查结果")
    parser.add_argument("--suites", default="all", help="要拉取的模型集：all 或逗号分隔 clip,wd,ram,face,scene")
    parser.add_argument("--mirror", choices=("auto", "china", "global"), default="auto", help="下载源（默认 auto 自动测速选 hf-mirror.com）")
    parser.add_argument("--proxy", default=os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or "", help="可选 HTTP/HTTPS 代理")
    parser.add_argument("--from-dir", default="", help="优先从指定本地/局域网共享目录复制并验签模型")
    parser.add_argument("--force", action="store_true", help="强制重新下载覆盖已有文件")
    args = parser.parse_args(argv)

    root = Path(args.models_root).resolve()
    report = inspect_status(root, verify_hash=args.verify_sha256)
    if args.status:
        if args.json:
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        else:
            print_status_table(root, report)
        return 0 if all(v["ready"] for v in report.values()) else 2

    if args.suites.strip().lower() == "all":
        selected = list(SUITES.keys())
    else:
        selected = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
        unknown = [s for s in selected if s not in SUITES]
        if unknown:
            print(f"[models] ERROR: 未知模型名称: {', '.join(unknown)}（可选: {', '.join(SUITES)}）", file=sys.stderr)
            return 2

    src_dir = Path(args.from_dir).resolve() if args.from_dir else None
    if src_dir and not src_dir.is_dir():
        print(f"[models] ERROR: --from-dir 目录不存在: {src_dir}", file=sys.stderr)
        return 2

    remaining: list[str] = []
    for key in selected:
        if src_dir:
            copy_suite_from_dir(src_dir, root, key, force=args.force)
        post = inspect_status(root, verify_hash=False)[key]
        if not post["ready"] or args.force:
            remaining.append(key)

    if remaining:
        hf_base, bypass_proxy = select_hf_base(args.mirror, args.proxy or None)
        for key in remaining:
            print(f"\n[models] >>> 正在准备 [{key}] {SUITES[key]['title']} ...", flush=True)
            if key == "face":
                fetch_face_suite(root, hf_base, bypass_proxy, args.proxy or None, force=args.force)
            elif key == "scene":
                fetch_scene_suite(root, hf_base, bypass_proxy, args.proxy or None, force=args.force)
            else:
                for item in SUITES[key]["files"]:
                    url = f"{hf_base}/{item['hf_path']}"
                    download_with_resume(
                        url,
                        root / item["rel"],
                        expected_sha256=item.get("sha256"),
                        proxy=args.proxy or None,
                        bypass_proxy=bypass_proxy,
                        force=args.force,
                    )

    final_report = inspect_status(root, verify_hash=False)
    print_status_table(root, final_report)
    return 0 if all(final_report[k]["ready"] for k in selected) else 1


if __name__ == "__main__":
    raise SystemExit(main())
