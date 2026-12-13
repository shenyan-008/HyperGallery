# PURPOSE: Audit the approved Gallery UI surface for resource-backed EN/ZH strings.
# WHEN: Run after UI localization edits and before committing the Task 4 candidate.
# MAINTAIN: Keep the file list aligned with the approved plan and fail closed on missing locale data.
# DO NOT: Open a browser, request media, inspect databases, or treat comments as visible UI.
from __future__ import annotations

import argparse
from html.parser import HTMLParser
import json
from pathlib import Path
import re


HTML_FILE = "templates/index.html"
JS_FILES = (
    "static/js/i18n.js",
    "static/js/app.js",
    "static/js/auth_portal.js",
    "static/js/batch_desc.js",
    "static/js/batch_tag.js",
    "static/js/compute_nodes.js",
    "static/js/faces.js",
    "static/js/filter.js",
    "static/js/gallery.js",
    "static/js/mobile.js",
    "static/js/pagination.js",
    "static/js/search.js",
    "static/js/selection.js",
    "static/js/sidebar.js",
    "static/js/sort.js",
    "static/js/tags.js",
    "static/js/timeline.js",
    "static/js/viewer.js",
)
RESOURCE_FILE = "static/config/ui_i18n.json"
HAN_RE = re.compile(r"[\u3400-\u9fff]")
LATIN_RE = re.compile(r"[A-Za-z]{2,}")
HEX_COLOR_RE = re.compile(r"#[0-9A-Fa-f]{3,8}")
COMPARISON_OPERAND_RE = re.compile(r"(?:===|!==|==|!=)\s*$")
UNICODE_ESCAPE_RE = re.compile(r"\\u([0-9a-fA-F]{4})")
KEY_RE = re.compile(
    r"(?:GalleryI18n|I18n)\.(?:t|format)\(\s*['\"]([a-z0-9_.-]+)['\"]"
)
LOCALIZED_ATTRS = {
    "title": "data-i18n-title",
    "placeholder": "data-i18n-placeholder",
    "aria-label": "data-i18n-aria-label",
    "alt": "data-i18n-alt",
}
VISIBLE_TEXT_ALLOWLIST = {"yes"}
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
JS_SINK_ASSIGNMENT_RE = re.compile(
    r"(?:\.textContent|\.innerHTML|\.title|\.placeholder|\.ariaLabel)\s*="
)
JS_SINK_CALL_RE = re.compile(
    r"(?:alert|prompt|confirm|setStatus|showToast|showStatus|setError|showError)\(\s*$"
)
JS_VISIBLE_ATTRIBUTE_RE = re.compile(
    r"\.setAttribute\(\s*['\"](?:title|placeholder|aria-label|alt)['\"]\s*,"
)


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _template_expression_end(text: str, index: int) -> int:
    depth = 1
    quote = None
    length = len(text)
    while index < length:
        if quote is None and text.startswith("//", index):
            newline = text.find("\n", index + 2)
            index = length if newline < 0 else newline + 1
            continue
        if quote is None and text.startswith("/*", index):
            end = text.find("*/", index + 2)
            index = length if end < 0 else end + 2
            continue

        char = text[index]
        if quote is not None:
            if char == "\\" and index + 1 < length:
                index += 2
                continue
            if quote == "`" and text.startswith("${", index):
                index = _template_expression_end(text, index + 2)
                continue
            if char == quote:
                quote = None
        elif char in {"'", '"', "`"}:
            quote = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return index + 1
        index += 1
    return length


def _javascript_strings(text: str):
    index = 0
    length = len(text)
    while index < length:
        if text.startswith("//", index):
            newline = text.find("\n", index + 2)
            index = length if newline < 0 else newline + 1
            continue
        if text.startswith("/*", index):
            end = text.find("*/", index + 2)
            index = length if end < 0 else end + 2
            continue
        quote = text[index]
        if quote not in {"'", '"', "`"}:
            index += 1
            continue
        start = index
        index += 1
        value = []
        while index < length:
            char = text[index]
            if char == "\\" and index + 1 < length:
                value.extend((char, text[index + 1]))
                index += 2
                continue
            if quote == "`" and text.startswith("${", index):
                expression_start = index
                index = _template_expression_end(text, index + 2)
                value.extend(text[expression_start:index])
                continue
            if char == quote:
                index += 1
                break
            value.append(char)
            index += 1
        yield start, quote, "".join(value)


def _decode_unicode_escapes(value: str) -> str:
    return UNICODE_ESCAPE_RE.sub(lambda match: chr(int(match.group(1), 16)), value)


def _strip_template_interpolations(value: str) -> str:
    result = []
    index = 0
    while index < len(value):
        if not value.startswith("${", index):
            result.append(value[index])
            index += 1
            continue

        index += 2
        depth = 1
        quote = None
        while index < len(value) and depth:
            char = value[index]
            if quote is not None:
                if char == "\\" and index + 1 < len(value):
                    index += 2
                    continue
                if char == quote:
                    quote = None
            elif char in {"'", '"', "`"}:
                quote = char
            elif char == "{":
                depth += 1
            elif char == "}":
                depth -= 1
            index += 1
        result.append(" ")
    return "".join(result)


def _contains_visible_language(value: str) -> bool:
    if HEX_COLOR_RE.fullmatch(value.strip()):
        return False
    return bool(HAN_RE.search(value) or LATIN_RE.search(value))


def _is_top_level_expression(value: str) -> bool:
    stack = []
    quote = None
    index = 0
    pairs = {")": "(", "]": "[", "}": "{"}
    while index < len(value):
        char = value[index]
        if quote is not None:
            if char == "\\" and index + 1 < len(value):
                index += 2
                continue
            if char == quote:
                quote = None
        elif char in {"'", '"', "`"}:
            quote = char
        elif char in {"(", "[", "{"}:
            stack.append(char)
        elif char in pairs and stack and stack[-1] == pairs[char]:
            stack.pop()
        index += 1
    return not stack and quote is None


def _is_visible_javascript_sink(line: str, column: int) -> bool:
    assignments = [
        match
        for match in JS_SINK_ASSIGNMENT_RE.finditer(line)
        if match.end() <= column
    ]
    assignment = assignments[-1] if assignments else None
    if assignment:
        assigned_expression = line[assignment.end():column]
        if (
            not COMPARISON_OPERAND_RE.search(assigned_expression)
            and _is_top_level_expression(assigned_expression)
        ):
            return True
    visible_attributes = [
        match
        for match in JS_VISIBLE_ATTRIBUTE_RE.finditer(line)
        if match.end() <= column
    ]
    visible_attribute = visible_attributes[-1] if visible_attributes else None
    if visible_attribute and _is_top_level_expression(
        line[visible_attribute.end():column],
    ):
        return True
    prefix = line[:column]
    return bool(JS_SINK_CALL_RE.search(prefix))


class _TemplateAudit(HTMLParser):
    def __init__(self, source: str, path: str = HTML_FILE, base_line: int = 0):
        super().__init__(convert_charrefs=True)
        self.source = source
        self.path = path
        self.base_line = base_line
        self.localized_stack: list[bool] = []
        self.skip_stack: list[bool] = []
        self.hardcoded: list[dict] = []
        self.keys: set[str] = set()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        parent_localized = self.localized_stack[-1] if self.localized_stack else False
        localized = parent_localized or bool(values.get("data-i18n"))
        parent_skip = self.skip_stack[-1] if self.skip_stack else False
        skip = parent_skip or tag in {"script", "style"}
        if tag not in VOID_TAGS:
            self.localized_stack.append(localized)
            self.skip_stack.append(skip)
        for name, value in attrs:
            if name.startswith("data-i18n") and value:
                self.keys.add(value)
        if skip:
            return
        for name, marker in LOCALIZED_ATTRS.items():
            value = values.get(name, "")
            static_value = _strip_template_interpolations(value)
            if (
                static_value
                and _contains_visible_language(static_value)
                and static_value not in VISIBLE_TEXT_ALLOWLIST
                and not values.get(marker)
            ):
                self.hardcoded.append(
                    {
                        "path": self.path,
                        "line": self.base_line + self.getpos()[0],
                        "kind": name,
                        "value": static_value,
                    }
                )

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        if self.localized_stack:
            self.localized_stack.pop()
        if self.skip_stack:
            self.skip_stack.pop()

    def handle_data(self, data):
        if self.skip_stack and self.skip_stack[-1]:
            return
        compact = " ".join(_strip_template_interpolations(data).split())
        if not compact or "{{" in compact or "{%" in compact:
            return
        if (
            _contains_visible_language(compact)
            and compact not in VISIBLE_TEXT_ALLOWLIST
            and not (self.localized_stack and self.localized_stack[-1])
        ):
            self.hardcoded.append(
                {
                    "path": self.path,
                    "line": self.base_line + self.getpos()[0],
                    "kind": "text",
                    "value": compact,
                }
            )


def audit_ui_localization(root: Path) -> dict:
    root = Path(root).resolve()
    resource_path = root / RESOURCE_FILE
    resource = json.loads(resource_path.read_text(encoding="utf-8"))
    strings = resource.get("strings", {})
    invalid_entries = sorted(
        key
        for key, entry in strings.items()
        if not isinstance(entry, dict)
        or not isinstance(entry.get("zh"), str)
        or not entry["zh"].strip()
        or not isinstance(entry.get("en"), str)
        or not entry["en"].strip()
    )

    template_text = (root / HTML_FILE).read_text(encoding="utf-8")
    parser = _TemplateAudit(template_text)
    parser.feed(template_text)
    referenced_keys = set(parser.keys)
    hardcoded = list(parser.hardcoded)

    for relative in JS_FILES:
        text = (root / relative).read_text(encoding="utf-8")
        referenced_keys.update(KEY_RE.findall(text))
        lines = text.splitlines()
        for offset, quote, value in _javascript_strings(text):
            decoded_value = _decode_unicode_escapes(value)
            static_value = (
                _strip_template_interpolations(decoded_value)
                if quote == "`"
                else decoded_value
            )
            line_number = _line_number(text, offset)
            line = lines[line_number - 1] if line_number <= len(lines) else ""
            if "i18n-ignore" in line or "console." in line:
                continue
            if "<" in static_value and ">" in static_value:
                fragment = _TemplateAudit(static_value, relative, line_number - 1)
                fragment.feed(static_value)
                referenced_keys.update(fragment.keys)
                hardcoded.extend(fragment.hardcoded)
                continue
            line_start = text.rfind("\n", 0, offset) + 1
            column = offset - line_start
            visible_sink = _is_visible_javascript_sink(line, column)
            visible_chinese = bool(HAN_RE.search(static_value)) and visible_sink
            visible_english = bool(LATIN_RE.search(static_value)) and visible_sink
            if not visible_chinese and not visible_english:
                continue
            hardcoded.append(
                {
                    "path": relative,
                    "line": line_number,
                    "kind": "javascript_string",
                    "value": " ".join(static_value.split()),
                }
            )

    missing_keys = sorted(referenced_keys - set(strings))
    return {
        "status": (
            "ok"
            if not hardcoded and not missing_keys and not invalid_entries
            else "failed"
        ),
        "files_checked": 1 + len(JS_FILES),
        "checked_files": [HTML_FILE, *JS_FILES],
        "resource_entries": len(strings),
        "referenced_keys": len(referenced_keys),
        "hardcoded_visible_strings": hardcoded,
        "missing_resource_keys": missing_keys,
        "invalid_resource_entries": invalid_entries,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument("--evidence-json", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit_ui_localization(args.root)
    args.evidence_json.parent.mkdir(parents=True, exist_ok=True)
    args.evidence_json.write_text(
        json.dumps(result, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(
        {
            "status": result["status"],
            "files_checked": result["files_checked"],
            "resource_entries": result["resource_entries"],
            "referenced_keys": result["referenced_keys"],
            "hardcoded_visible_strings": len(result["hardcoded_visible_strings"]),
            "missing_resource_keys": len(result["missing_resource_keys"]),
            "invalid_resource_entries": len(result["invalid_resource_entries"]),
            "evidence_json": str(args.evidence_json.resolve()),
        },
        ensure_ascii=True,
        separators=(",", ":"),
    ))
    return 0 if result["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
