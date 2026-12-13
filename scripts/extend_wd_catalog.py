"""Extend WD catalog with two-level classification (group + subcategory).

Reads the reviewed semantic main-group file and subclass results, then adds
group_key/group_en/group_zh + subcategory_key/subcategory_en/subcategory_zh
to every WD catalog row whose category_key == 'general' (8106 rows).
Backs up the catalog first, then rewrites shards and refreshes the manifest
shard SHA-256 evidence so audit_tag_catalog.py still passes.

Usage: python scripts/extend_wd_catalog.py
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
CATALOG = ROOT / "config" / "tag_catalog"
BACKUP = ROOT / ".codex-runtime" / "backup-tag-catalog-v2-before-subclass"
RUNTIME = ROOT / ".codex-runtime" / "tag-subclassify"

GROUP_ZH = {
    "adult": "成人内容", "clothing": "服饰", "body": "身体与外貌",
    "pose": "姿势与表情", "character": "人物", "style": "画风与媒介",
    "scene": "场景与背景", "object": "物品道具", "symbol": "符号与格式",
    "other": "其他",
}
GROUP_EN = {
    "adult": "Adult Content", "clothing": "Clothing", "body": "Body & Appearance",
    "pose": "Pose & Expression", "character": "Character", "style": "Style & Medium",
    "scene": "Scene & Background", "object": "Object & Props",
    "symbol": "Symbol & Format", "other": "Other",
}
SUB_ZH = {
    "nudity": "裸露", "sex_act": "性行为", "genitals": "性器官",
    "underwear_swim": "内衣与泳装", "bondage_fetish": "恋物与捆绑",
    "sexual_suggest": "性暗示与挑逗", "tops": "上衣", "bottoms": "下装",
    "dresses": "连衣裙", "uniforms": "制服", "footwear": "鞋袜",
    "headwear": "头饰帽子", "accessories": "配饰", "armor": "盔甲",
    "traditional": "传统民族服饰", "detail": "服装细节", "hair": "发型",
    "eyes": "眼睛", "face": "面部", "body_parts": "身体部位",
    "physique": "体型肌肉", "skin_mark": "皮肤与标记", "appearance": "外貌特征",
    "posture": "身体姿态", "arm_pose": "手臂姿势", "actions": "动作行为",
    "interaction": "互动接触", "expressions": "表情", "gaze": "视线",
    "gender_age": "性别年龄", "occupation": "职业身份", "species": "种族物种",
    "cosplay": "角色扮演", "group_rel": "人群与关系", "art_style": "绘画风格",
    "medium": "材质技法", "media_format": "媒介格式", "composition": "构图视角",
    "effect": "后期效果", "pattern": "图案纹理", "indoor": "室内场所",
    "outdoor": "室外场所", "nature": "自然景观", "architecture": "建筑",
    "time_weather": "时间天气", "environment": "环境背景", "weapons": "武器",
    "food": "食品饮料", "instruments": "乐器", "electronics": "电子数码",
    "furniture": "家具", "daily": "日常用品", "sports": "运动器材",
    "vehicle": "交通工具", "nature_item": "自然物品", "kaomoji": "颜文字",
    "marks": "符号标记", "era": "年份时代", "manga_format": "漫画格式",
    "count": "人数标注", "text_lang": "文字语言", "event": "事件节日",
    "concept": "抽象概念", "misc": "杂项",
}
SUB_EN = {
    "nudity": "Nudity", "sex_act": "Sexual Activity", "genitals": "Genitals",
    "underwear_swim": "Underwear & Swimwear", "bondage_fetish": "Bondage & Fetish",
    "sexual_suggest": "Sexual Suggestion", "tops": "Tops", "bottoms": "Bottoms",
    "dresses": "Dresses", "uniforms": "Uniforms", "footwear": "Footwear",
    "headwear": "Headwear", "accessories": "Accessories", "armor": "Armor",
    "traditional": "Traditional Costume", "detail": "Clothing Detail",
    "hair": "Hairstyle", "eyes": "Eyes", "face": "Face", "body_parts": "Body Parts",
    "physique": "Physique & Build", "skin_mark": "Skin & Marks",
    "appearance": "Appearance", "posture": "Posture", "arm_pose": "Arm Pose",
    "actions": "Actions", "interaction": "Interaction", "expressions": "Expressions",
    "gaze": "Gaze", "gender_age": "Gender & Age", "occupation": "Occupation",
    "species": "Species", "cosplay": "Cosplay", "group_rel": "Groups & Relations",
    "art_style": "Art Style", "medium": "Medium & Technique",
    "media_format": "Media Format", "composition": "Composition & View",
    "effect": "Effects", "pattern": "Pattern & Texture", "indoor": "Indoor Place",
    "outdoor": "Outdoor Place", "nature": "Nature", "architecture": "Architecture",
    "time_weather": "Time & Weather", "environment": "Environment",
    "weapons": "Weapons", "food": "Food & Drink", "instruments": "Instruments",
    "electronics": "Electronics & Digital", "furniture": "Furniture",
    "daily": "Daily Items", "sports": "Sports Gear", "vehicle": "Vehicles",
    "nature_item": "Natural Items", "kaomoji": "Kaomoji", "marks": "Marks & Symbols",
    "era": "Era", "manga_format": "Manga Format", "count": "Count",
    "text_lang": "Text & Language", "event": "Events & Festivals",
    "concept": "Abstract Concept", "misc": "Misc",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def main() -> int:
    # 1. 合并主类 + 子类 → raw_name -> (group, subclass)
    main_map = {}
    for row in load_jsonl(RUNTIME / "wd_general_groups_semantic.jsonl"):
        main_map[row["raw_name"]] = row["group"]
    sub_map = {}
    for path in sorted((RUNTIME / "subclass-results").glob("*.jsonl")):
        for row in load_jsonl(path):
            sub_map[row["raw_name"]] = row["subclass"]
    if set(main_map) != set(sub_map):
        raise SystemExit("main/subclass key sets differ; abort")
    print(f"merged classification: {len(main_map)} tags")

    # 2. 备份 catalog
    if BACKUP.exists():
        print(f"backup already exists: {BACKUP}")
    else:
        BACKUP.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(CATALOG, BACKUP)
        print(f"backed up catalog -> {BACKUP}")

    # 3. 读取 wd shards，写入新字段
    wd_dir = CATALOG / "wd"
    manifest_path = CATALOG / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    wd_spec = manifest["sources"]["wd"]
    shard_hashes = {}

    for shard_name in wd_spec["shards"]:
        shard_path = CATALOG / shard_name
        lines = shard_path.read_text(encoding="utf-8").splitlines()
        out_lines = []
        changed = 0
        for line in lines:
            row = json.loads(line)
            if row["category_key"] == "general":
                raw = row["raw_name"]
                if raw not in main_map or raw not in sub_map:
                    raise SystemExit(f"general tag missing classification: {raw!r}")
                group = main_map[raw]
                sub = sub_map[raw]
                if group not in GROUP_EN or sub not in SUB_EN:
                    raise SystemExit(f"unknown group/subclass: {raw!r} -> {group}/{sub}")
                row["group_key"] = group
                row["group_en"] = GROUP_EN[group]
                row["group_zh"] = GROUP_ZH[group]
                row["subcategory_key"] = sub
                row["subcategory_en"] = SUB_EN[sub]
                row["subcategory_zh"] = SUB_ZH[sub]
                changed += 1
            out_lines.append(
                json.dumps(row, ensure_ascii=False, separators=(",", ":"))
            )
        shard_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8", newline="\n")
        shard_hashes[shard_name] = sha256(shard_path)
        print(f"{shard_name}: {changed} rows extended")

    # 4. 刷新 manifest 的 shard 哈希
    for evidence in wd_spec["shard_evidence"]:
        evidence["sha256"] = shard_hashes[evidence["path"]]
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print("manifest shard hashes refreshed")

    # 5. 校验：所有 general 行都有分类字段，非 general 无
    from services.tag_catalog import clear_catalog_cache, load_catalog
    clear_catalog_cache()
    catalog = load_catalog("wd")
    general = [e for e in catalog.values() if e["category_key"] == "general"]
    nongeneral = [e for e in catalog.values() if e["category_key"] != "general"]
    missing = [e["raw_name"] for e in general if not e.get("subcategory_key")]
    leaked = [e["raw_name"] for e in nongeneral if e.get("subcategory_key")]
    bad_group = [e["raw_name"] for e in general if e.get("group_key") != main_map[e["raw_name"]]]
    bad_sub = [e["raw_name"] for e in general if e.get("subcategory_key") != sub_map[e["raw_name"]]]
    print(f"general={len(general)} missing={len(missing)} leaked={len(leaked)} "
          f"bad_group={len(bad_group)} bad_sub={len(bad_sub)}")
    if missing or leaked or bad_group or bad_sub:
        print("FAIL:", missing[:5], leaked[:5], bad_group[:5], bad_sub[:5])
        return 1
    print("OK: catalog extended and verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())
