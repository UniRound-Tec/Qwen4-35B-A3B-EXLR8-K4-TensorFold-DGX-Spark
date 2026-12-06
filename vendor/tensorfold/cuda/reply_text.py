"""The CUDA server's reply text: streamed decoding, think blocks and tool-call parsing (the Mac lane server's rules)."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

from tensorfold.server.stopping import StopPolicy
from tensorfold.server.text import _pt_clean_param_value, _pt_hide_tool_markup
from tensorfold.server.tools import parse_glm_tool_call_block
from tensorfold.tool_parameters import decode_parameter, parameter_schemas

_CALL_OPEN, _CALL_CLOSE = "<tool_call>", "</tool_call>"
_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL)
_TOOL_FUNCTION_BLOCK_RE = re.compile(r"^\s*<function=([^>\s]+)>\s*(.*?)\s*</function>\s*$", re.IGNORECASE | re.DOTALL)
_TOOL_PARAMETER_BLOCK_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.IGNORECASE | re.DOTALL)



def _partial_tag(text: str, tag: str) -> int:
    for k in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0


class StreamDecoder:
    """Decode a shared token window to preserve leading spaces and byte boundaries, deferring incomplete characters."""

    def __init__(self, tok, skip: tuple[int, ...] = ()):
        self.tok, self.skip = tok, frozenset(skip)
        self.ids: list[int] = []
        self.text = ""
        self.prefix = 0             # window start
        self.read = 0               # tokens already reflected in ``text``

    def _decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def add(self, new: list[int]) -> str:
        self.ids.extend(t for t in new if t not in self.skip)
        before = self._decode(self.ids[self.prefix:self.read])
        after = self._decode(self.ids[self.prefix:])
        if len(after) > len(before) and not after.endswith("\ufffd"):
            self.text += after[len(before):]
            self.prefix, self.read = self.read, len(self.ids)
        return self.text

    def final(self) -> str:
        """Everything, including a trailing partial character (as decoding it all at once gives)."""

        before = self._decode(self.ids[self.prefix:self.read])
        return self.text + self._decode(self.ids[self.prefix:])[len(before):]



class StopStrings:
    """A request's ``stop`` strings, decided token by token, so a reply cuts at the same token however its tokens arrive."""

    def __init__(self, strings: tuple[str, ...], tok, skip: tuple[int, ...] = ()):
        self.strings, self.tok, self.skip = strings, tok, frozenset(skip)
        # a new match lies in the last (its UTF-8 length) tokens, plus eight as the Mac's ``StopPolicy`` keeps
        self.tail = max((len(s.encode()) for s in strings), default=0) + 8

    def hit(self, tokens: list[int]) -> bool:
        """Whether the text through the newest token holds a stop string (earlier tokens were checked already)."""

        ids = [t for t in tokens[-self.tail:] if t not in self.skip]
        text = self.tok.decode(ids, skip_special_tokens=False)
        return any(stop in text for stop in self.strings)

    def visible(self, text: str, *, partial: bool = False) -> str:
        """The text before the first match; ``partial`` also holds back an end that may begin one (the Mac's rule)."""

        return StopPolicy.visible(self, text, partial=partial)


_PT_ENV_RE = re.compile(
    r"<(?:[A-Za-z_][\w.-]*:)?tool_call\b[^>]*>\s*([\s\S]*?)\s*(?:</(?:[A-Za-z_][\w.-]*:)?tool_call\s*>|$)"
    r"|(<function=\s*['\"]?[A-Za-z_][\w.:-]*['\"]?\s*>[\s\S]*?</function\s*>)(?:\s*</tool_call\s*>)?",
    re.IGNORECASE,
)
_PT_FUNC_ITER_RE = re.compile(
    r"<function=\s*['\"]?([^>'\"\s]+)['\"]?\s*>([\s\S]*?)</function\s*>",
    re.IGNORECASE,
)
_PT_PARAM_ITER_RE = re.compile(
    r"<parameter=\s*['\"]?([^>'\"\s]+)['\"]?\s*>([\s\S]*?)(?:</parameter\s*>|(?=<parameter=\s*['\"]?[^>'\"\s]+['\"]?\s*>)|$)",
    re.IGNORECASE,
)
_PT_VALID_TOOL_NAME_RE = re.compile(r"[A-Za-z_][\w.:-]*")


def hide_tool_calls(text: str, *, finished: bool) -> str:
    return _pt_hide_tool_markup(text, finished=finished)


def _tool_name(tool: dict[str, Any]) -> str:
    fn = tool.get("function") if isinstance(tool, dict) else None
    return str((fn or tool).get("name") or "").strip() if isinstance(tool, dict) else ""


def _pt_parse_block_items(block: str, tools: list[dict[str, Any]], schemas: dict[str, dict[str, Any]], *, complete: bool) -> list[tuple[str, dict[str, Any]]]:
    items: list[tuple[str, dict[str, Any]]] = []
    stripped = block.strip()
    if not stripped:
        return items
    try:
        payload = json.loads(stripped)
        plist = payload if isinstance(payload, list) else [payload]
        for entry in plist:
            if isinstance(entry, dict):
                fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
                nm = str(fn.get("name") or fn.get("tool") or fn.get("function") or "").strip()
                ag = fn.get("arguments", fn.get("parameters", {}))
                if isinstance(ag, str):
                    ag = json.loads(ag) if ag.strip() else {}
                if nm and isinstance(ag, dict):
                    items.append((nm, ag))
        if items:
            return items
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
        pass

    func_matches = list(_PT_FUNC_ITER_RE.finditer(stripped))
    if func_matches:
        for fm in func_matches:
            nm = fm.group(1).strip().strip("'\"")
            body = fm.group(2)
            props = schemas.get(nm.lower(), {})
            args: dict[str, Any] = {}
            for pm in _PT_PARAM_ITER_RE.finditer(body):
                key = pm.group(1).strip().strip("'\"")
                val = _pt_clean_param_value(pm.group(2))
                args[key] = decode_parameter(val, props.get(key, {}))
            if nm:
                items.append((nm, args))
        return items

    glm = parse_glm_tool_call_block(stripped, tools, complete=complete)
    if glm is not None:
        items.append(glm)
    return items


def parse_tool_calls(text: str, tools: list[dict[str, Any]] | None, *, max_calls: int | None = None) -> tuple[str, list[dict[str, Any]] | None]:
    """Qwen ``<function=name><parameter=k>v</parameter></function>``, GLM ``name<arg_key>..`` or JSON calls.
    Unknown tool names (not present in `tools`) are still parsed and returned as `tool_calls` for client handling."""

    tool_list = tools or []
    known = {_tool_name(t).lower(): _tool_name(t) for t in tool_list if _tool_name(t)}
    schemas = parameter_schemas(tool_list)
    calls: list[dict[str, Any]] = []
    residue: list[str] = []
    cursor = 0
    for match in _PT_ENV_RE.finditer(text):
        # When `tools` is empty, ignore example tags inside markdown triple-backtick code fences
        if not tool_list and text[:match.start()].count("```") % 2 == 1:
            continue
        block = (match.group(1) if match.group(1) is not None else match.group(2) or "").strip()
        parsed_items = _pt_parse_block_items(block, tool_list, schemas, complete=max_calls is not None)
        if not parsed_items:
            # Unclosed `<tool_call>` at EOF that didn't hold a valid call: leave untouched only if not a real tag
            raw_chunk = match.group(0)
            if not raw_chunk.lower().rstrip().endswith(("</tool_call>", "</function>")):
                continue
            residue.append(text[cursor:match.start()])
            cursor = match.end()
            continue
        residue.append(text[cursor:match.start()])
        cursor = match.end()
        for nm, args in parsed_items:
            if max_calls is not None and len(calls) >= max_calls:
                break
            resolved = known.get(nm.lower(), nm)
            if not resolved or _PT_VALID_TOOL_NAME_RE.fullmatch(resolved) is None:
                continue
            if not isinstance(args, dict):
                continue
            try:
                arg_json = json.dumps(args, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            except (ValueError, TypeError):
                arg_json = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
            calls.append({
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": resolved, "arguments": arg_json},
            })
    residue.append(text[cursor:])
    return "".join(residue).strip(), calls or None


# -- chat template -------------------------------------------------------------------------
