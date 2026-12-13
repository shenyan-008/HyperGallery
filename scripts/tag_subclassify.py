# PURPOSE: Classify all WD general tags into main groups (rule-based first pass).
# WHEN: Build the tag sub-classification mapping for the web UI two-level grouping.
# MAINTAIN: Keep rules additive; unclassified tags stay in 'other' until human review.
# DO NOT: Modify catalogs or databases; output only to the evidence dir.
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CATALOG_DIR = REPO / "config" / "tag_catalog" / "wd"
OUT_DIR = REPO / ".codex-runtime" / "tag-subclassify"

# ---- main-group rules (word lists; additive) ----
ADULT_WORDS = r"nude|naked|topless|bottomless|nipple|vulva|penis|vagina|vaginal|oral|erotic|underwear|lingerie|panties|thong|bondage|fetish|cum|sperm|masturbat|cunnilingus|fellatio|anilingus|pussy|penetrat|clitoris|pubic|genital|ejaculat|blowjob|handjob|areola|labia|intercourse|fondl|grope|rape|incest|pantyshot|upskirt|spread_|insertion|creampie|bukka|paizuri|anal|ass|breasts|breast|bikini|swimsuit|swimwear|_sex|sex_|ahegao|asphyxiation|chastity|dildo|vibrator|sex_toys?|_orgasm|erection|arousal|naked|topless"
BODY_WORDS = r"hair|eyes|eye_|face|nose|ear|mouth|lips|tongue|teeth|chin|neck|shoulder|arm|hand|finger|leg|foot|toe|knee|elbow|wrist|chest|back_|waist|hip|belly|stomach|abdomen|butt|ass|thigh|calf|skin|body|figure|build|muscle|pectoral|abdomen|bang|fringe|eyebrow|eyelash|blush|freckle|dimple|scar|tattoo|mole"
CLOTH_WORDS = r"clothing|clothes|_top|_bottom|skirt|dress|shirt|jacket|hoodie|coat|sweater|cardigan|blazer|vest|suit|uniform|kimono|yukata|robe|apron|scarf|glove|sock|stocking|tights|legging|shoe|boot|sandals|slipper|headwear|hat|cap|hood|veil|mask|eyewear|glasses|monocle|earring|necklace|pendant|choker|bracelet|ring|watch|belt|ribbon|bow|tie|collar|zipper|pocket|sleeve|cape|parka|poncho|garter|cuff|strap|costume|school_uniform|serafuku|sailor|leotard|bodysuit|swimsuit|apron|mitten|sandal|headdress|hachimaki|hairband|hair_ornament|hair_bell|ahoge"
POSE_WORDS = r"sitting|standing|lying|kneeling|crouching|squatting|leaning|hugging|holding|carrying|piggyback|pointing|waving|winking|raising|stretching|bending|dancing|running|walking|jumping|sleeping|staring|looking|smiling|laughing|crying|blushing|angry|surprised|shocked|sad|happy|grinning|pout|sweatdrop|all_fours|arm_around|arm_over|arms_around|spread_arms|hand_on|hands_on|grabbing|pulling|pushing|kicking|touching|embracing|cuddling|petting|eating|drinking|fighting|aiming|saluting|fist|thumbs_up|peace_sign|v_sign|index_finger|posing|lying|prone|supine|sideways"
STYLE_WORDS = r"anime|manga|manhwa|comic|cartoon|sketch|lineart|watercolor|painting|render|3d|pixel|chibi|realistic|photo|film|grain|vintage|colorful|monochrome|black-and-white|greyscale|sepia|hdr|blur|depth_of_field|bokeh|framing|perspective|close-up|wide_shot|full_body|portrait|cross-section|diagram|storyboard|panel|speech_bubble|sound_effect|onomatopoeia|logo|text|lettering|art_nouveau|art_deco|impressionist|expressionist|surreal|abstract|minimalist|watermark|signature|graffiti|mural|poster|cover|album_cover|cinematic|illustration|drawing|oil_painting|acrylic|pastel|pencil|ink|colored_pencil|crayon|marker|airbrush|screen_toning|halftone|motion_blur|long_exposure"
SCENE_WORDS = r"indoor|outdoor|room|bedroom|classroom|kitchen|bathroom|office|library|gym|street|road|alley|park|garden|forest|mountain|beach|ocean|sea|lake|river|sky|cloud|sun|moon|star|snow|rain|city|town|village|building|house|castle|tower|bridge|train|car|bus|bicycle|airplane|space|underwater|cave|ruin|temple|church|night|day|sunset|sunrise|window|door|wall|floor|ceiling|carpet|curtain|bed|chair|table|desk|couch|shelf|roof|balcony|terrace|corridor|hallway|staircase|elevator|pool|hot_spring|bath|shower|toilet|restaurant|cafe|store|shop|market|school|hospital|station|airport|harbor|port|farm|field|meadow|hill|valley|desert|island|volcano|waterfall|pond|swamp|jungle|savanna|tundra|arctic|aurora|milky_way|planet|moon|orbit"
OBJECT_WORDS = r"sword|knife|gun|rifle|pistol|bow|arrow|shield|staff|wand|book|scroll|letter|document|phone|smartphone|camera|computer|laptop|monitor|tv|radio|game|controller|guitar|piano|drum|violin|flute|food|drink|bottle|cup|glass|plate|bowl|fork|spoon|apple|orange|banana|cake|bread|rice|noodle|burger|pizza|ball|bat|racket|umbrella|bag|backpack|purse|box|crate|barrel|rope|chain|lock|key|coin|money|jewel|gem|diamond|flag|banner|poster|sign|board|paper|pen|pencil|brush|scissors|hammer|saw|ax|tool|vehicle|aircraft|tank|ship|boat|cannon|missile|bomb|grenade|ammunition|bullet|crossbow|scythe|hammer|axe|spear|lance|halberd|mace|flail|whip|nunchaku|katana|wakizashi|tanto|rapier|claymore|greatsword|shield|helmet|armor|gauntlet|pauldron|greave|buckler|ak-47|ar-15|m16|m4a1|mp5|glock|beretta|colt|winchester|kalashnikov|uzi|deagle|revolver|shotgun|sniper|machine_gun|flamethrower|rpg|rocket_launcher|landmine|tripwire|handcuff|shackle|ball_and_chain"
CHAR_WORDS = r"girl|boy|woman|man|lady|male|female|child|kid|baby|toddler|loli|shota|milf|dilf|maid|nurse|police|soldier|knight|wizard|witch|elf|dwarf|orc|goblin|fairy|angel|demon|devil|vampire|zombie|ghost|robot|android|cyborg|alien|animal|cat|dog|fox|wolf|rabbit|bear|bird|fish|dragon|tiger|lion|horse|cow|pig|sheep|mouse|rat|snake|frog|turtle|insect|spider|butterfly|bee|ant|astronaut|pirate|ninja|samurai|priest|monk|nun|teacher|student|idol|singer|musician|athlete|cheerleader|waitress|stewardess|flight_attendant|cowboy|gangster|detective|magician|clown|mermaid|centaur|minotaur|satyr|harpy|sphinx|griffin|pegasus|unicorn|kitsune|tanuki|nekomata|bakeneko|werewolf|yokai|oni|tengu|kappa|yuki-onna|\(cosplay\)|\(character\)|androgynous|ambiguous_gender|gender|age_difference|age_progression|age_regression|aged_up|aged_down|absolutely_everyone"
SYMBOL_WORDS = r"^[!?@#%&*+=<>|/~^`;:'\"\-_.()\[\]{}0-9]+$|^[^\w]+$|^[:_;<>|/\\^`~*+=!?@#%&][a-z0-9]+$|^\d{4}s?\(style\)$|^[0-9]+others?$|^[0-9]\+others$|koma|manga_cover|comic_|panel|speech_bubble|sound_effect|chapter|volume|page_|series|story|plot|spoiler|sequel|prequel|spin-off|_others$|^solo$|^duo$|^trio$|^group$|^multiple_|^everyone$|^nobody$|^[0-9]+_girls?$|^[0-9]+_boys?$|^monochrome$|^multicolor$|^color_|\(style\)$"
OTHER_HINTS = r"artist_name|cosplay|alternate_|variant|_(style)|_\(|\(cosplay\)|\(style\)|\(object\)|\(medium\)|\(pattern\)|\(font\)|\(symbol\)|\(person\)|\(animal\)|\(plant\)|\(food\)|\(tool\)|\(weapon\)|\(vehicle\)|\(clothing\)|\(accessory\)|\(music\)|\(game\)|\(company\)|\(franchise\)|\(series\)|\(movie\)|\(anime\)|\(manga\)|\(novel\)|\(artist\)|\(group\)|\(band\)"

RULES = [
    ("adult", ADULT_WORDS),
    ("clothing", CLOTH_WORDS),
    ("pose", POSE_WORDS),
    ("body", BODY_WORDS),
    ("style", STYLE_WORDS),
    ("scene", SCENE_WORDS),
    ("object", OBJECT_WORDS),
    ("character", CHAR_WORDS),
    ("symbol", SYMBOL_WORDS),
]

MAIN_LABELS = {
    "adult": "成人内容", "clothing": "服饰", "pose": "姿势与表情",
    "body": "身体与外貌", "style": "画风与媒介", "scene": "场景与背景",
    "object": "物品道具", "character": "人物", "symbol": "符号与格式",
    "other": "其他",
}


def classify(tag: str) -> str:
    for key, words in RULES:
        if re.search(words, tag):
            return key
    return "other"


def main() -> int:
    rows = []
    for part in sorted(CATALOG_DIR.glob("part-*.jsonl")):
        for line in part.open(encoding="utf-8"):
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    general = [r for r in rows if r.get("category_key") == "general"]
    out = []
    counter = Counter()
    for r in general:
        group = classify(r["raw_name"])
        counter[group] += 1
        out.append({"raw_name": r["raw_name"], "group": group,
                    "group_zh": MAIN_LABELS[group]})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "wd_general_groups.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for item in sorted(out, key=lambda x: (x["group"], x["raw_name"])):
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    total = len(general)
    covered = total - counter.get("other", 0)
    print(f"total general = {total}")
    for key, count in counter.most_common():
        print(f"  {key}: {count}")
    print(f"covered = {covered} ({covered * 100.0 / total:.1f}%)")
    print(f"other = {counter.get('other', 0)}")
    print(f"output = {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
