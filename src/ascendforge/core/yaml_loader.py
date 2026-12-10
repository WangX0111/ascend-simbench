"""Zero-dependency YAML/JSON loader with automatic PyYAML acceleration when installed."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any


def _strip_comment(line: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx].rstrip()
    return line.rstrip()


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if val == "" or val in ("null", "Null", "NULL", "~"):
        return None
    if val in ("true", "True", "TRUE"):
        return True
    if val in ("false", "False", "FALSE"):
        return False
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    if val.startswith("[") or val.startswith("{"):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return ast.literal_eval(val)
    try:
        if "." in val or "e" in val.lower():
            return float(val)
        return int(val)
    except ValueError:
        return val


def _parse_simple_yaml(text: str) -> Any:
    """Parse standard config YAML subset (mappings, sequences, inline arrays/objects, scalars)."""
    lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            continue
        indent = len(cleaned) - len(cleaned.lstrip(" "))
        lines.append((indent, cleaned.strip()))

    if not lines:
        return {}

    def parse_block(idx: int, base_indent: int) -> tuple[Any, int]:
        if lines[idx][1].startswith("- "):
            result_list: list[Any] = []
            while idx < len(lines):
                indent, content = lines[idx]
                if indent < base_indent:
                    break
                if indent != base_indent or not content.startswith("- "):
                    break
                item_str = content[2:].strip()
                if not item_str:
                    idx += 1
                    child, idx = parse_block(idx, lines[idx][0])
                    result_list.append(child)
                elif ":" in item_str and not item_str.startswith(("[", "{", '"', "'")):
                    key, _, rest = item_str.partition(":")
                    item_dict: dict[str, Any] = {}
                    rest = rest.strip()
                    idx += 1
                    if rest:
                        item_dict[key.strip()] = _parse_scalar(rest)
                    elif idx < len(lines) and lines[idx][0] > base_indent:
                        child, idx = parse_block(idx, lines[idx][0])
                        item_dict[key.strip()] = child
                    else:
                        item_dict[key.strip()] = None

                    while idx < len(lines) and lines[idx][0] > base_indent:
                        sub_indent, sub_content = lines[idx]
                        if sub_content.startswith("- "):
                            break
                        sk, _, srest = sub_content.partition(":")
                        srest = srest.strip()
                        idx += 1
                        if srest:
                            item_dict[sk.strip()] = _parse_scalar(srest)
                        elif idx < len(lines) and lines[idx][0] > sub_indent:
                            child, idx = parse_block(idx, lines[idx][0])
                            item_dict[sk.strip()] = child
                        else:
                            item_dict[sk.strip()] = None
                    result_list.append(item_dict)
                else:
                    result_list.append(_parse_scalar(item_str))
                    idx += 1
            return result_list, idx

        result_dict: dict[str, Any] = {}
        while idx < len(lines):
            indent, content = lines[idx]
            if indent < base_indent:
                break
            if indent > base_indent or content.startswith("- "):
                break
            key, _, rest = content.partition(":")
            key = key.strip().strip('"').strip("'")
            rest = rest.strip()
            idx += 1
            if rest:
                result_dict[key] = _parse_scalar(rest)
            elif idx < len(lines) and lines[idx][0] > base_indent:
                child, idx = parse_block(idx, lines[idx][0])
                result_dict[key] = child
            else:
                result_dict[key] = None
        return result_dict, idx

    parsed, _ = parse_block(0, lines[0][0])
    return parsed


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration file."""
    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    if file_path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if data is not None else {}
    except ImportError:
        data = _parse_simple_yaml(text)
        return data if isinstance(data, dict) else {"data": data}


def dump_config_json(data: Any, path: str | Path) -> Path:
    """Write data cleanly as indented JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
