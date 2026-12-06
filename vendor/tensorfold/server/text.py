"""Prompt rendering and streamed reply text with think blocks, tool markup and locked tokenizer access."""

from __future__ import annotations

import re
from typing import Any

from tensorfold.server.messages import _normalize_tool_call_arguments, late_system_role, normalize_messages

_THINK_END = "</think>"
# (what a reply writes to open its think block, what closes it): Qwen's prompt opens the block; Gemma 4's reply does
THINK_MARKERS = ("", _THINK_END)
CHANNEL_MARKERS = ("<|channel>thought", "<channel|>")
# (opener, closer) of a tool call's markup: Qwen's, Gemma 4's, DeepSeek-V4's DSML block
_CALLS = (("<tool_call>", "</tool_call>"), ("<|tool_call>", "<tool_call|>"),
          ("<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"))


def _partial_tag(text: str, tag: str) -> int:
    """How many characters at the end of ``text`` could be the start of ``tag``."""

    for k in range(min(len(tag) - 1, len(text)), 0, -1):
        if text.endswith(tag[:k]):
            return k
    return 0



# -- robust Qwen / XML / JSON tool-call helpers (patch_toolcalls) --
_PT_REAL_CALL_START_RE = re.compile(
    r"<tool_call\b[^>]*>\s*(?:<function=|\{|\[|[A-Za-z0-9_.:-]+\s*<arg_key>)"
    r"|<function=\s*['\"]?[A-Za-z_][\w.:-]*['\"]?\s*>"
    r"|<\|tool_call>"
    r"|<｜DSML｜tool_calls>",
    re.IGNORECASE | re.DOTALL,
)
_PT_CAND_OPEN_RE = re.compile(
    r"<tool_call\b|<function=|<\|tool_call>|<｜DSML｜tool_calls>",
    re.IGNORECASE,
)
_PT_HIDE_ENVELOPE_RE = re.compile(
    r"<(?:[A-Za-z_][\w.-]*:)?tool_call\b[^>]*>[\s\S]*?(?:</(?:[A-Za-z_][\w.-]*:)?tool_call\s*>|$)"
    r"|<function=\s*['\"]?[A-Za-z_][\w.:-]*['\"]?\s*>[\s\S]*?(?:</function\s*>(?:\s*</tool_call\s*>)?|$)"
    r"|<\|tool_call>[\s\S]*?(?:<tool_call\|>|$)"
    r"|<｜DSML｜tool_calls>[\s\S]*?(?:</｜DSML｜tool_calls>|$)",
    re.IGNORECASE,
)
_PT_PARTIAL_PREFIXES = ("<tool_call", "<function=", "<|tool_call>", "<｜DSML｜tool_calls>")


def _pt_partial_hold(tail: str, extra: tuple[str, ...] = ()) -> int:
    low = tail.lower()
    best = 0
    for tag in (*_PT_PARTIAL_PREFIXES, *extra):
        tlow = tag.lower()
        limit = min(len(tlow) - 1, len(low))
        for k in range(limit, 0, -1):
            if low.endswith(tlow[:k]):
                if k > best:
                    best = k
                break
    # Also hold `<ns:tool_call` partial prefixes while `<` is open near the tail
    lt = tail.rfind("<")
    if lt >= 0 and ">" not in tail[lt:] and len(tail) - lt <= 32:
        inner = tail[lt + 1:]
        p, sep, sfx = inner.partition(":")
        if sep and re.fullmatch(r"[A-Za-z_][\w.-]*", p) and "tool_call".startswith(sfx.lower()):
            best = max(best, len(tail) - lt)
        elif re.fullmatch(r"tool_call\s*", inner, flags=re.IGNORECASE):
            best = max(best, len(tail) - lt)
        elif re.fullmatch(r"function=\s*['\"]?[A-Za-z0-9_.:-]*['\"]?\s*", inner, flags=re.IGNORECASE):
            best = max(best, len(tail) - lt)
    return best


def _pt_hide_tool_markup(text: str, *, finished: bool) -> str:
    out: list[str] = []
    pos = 0
    for m in _PT_HIDE_ENVELOPE_RE.finditer(text):
        chunk = m.group(0)
        # If finished and an unclosed `<tool_call>` had no `<function=` / JSON / GLM payload, only hide if real
        is_closed = any(
            chunk.lower().rstrip().endswith(c)
            for c in ("</tool_call>", "</function>", "<tool_call|>", "</｜dsml｜tool_calls>")
        ) or re.search(r"</(?:[A-Za-z_][\w.-]*:)?tool_call\s*>$", chunk, flags=re.I) is not None
        if finished and not is_closed and _PT_REAL_CALL_START_RE.match(chunk) is None:
            continue
        out.append(text[pos:m.start()])
        pos = m.end()
    tail = text[pos:]
    hold = 0 if finished else _pt_partial_hold(tail)
    out.append(tail[:len(tail) - hold] if hold else tail)
    return "".join(out)


def _pt_clean_param_value(raw_val: str) -> str:
    if "\n" in raw_val:
        if raw_val.startswith("\r\n"):
            raw_val = raw_val[2:]
        elif raw_val.startswith("\n"):
            raw_val = raw_val[1:]
        if raw_val.endswith("\r\n"):
            raw_val = raw_val[:-2]
        elif raw_val.endswith("\n"):
            raw_val = raw_val[:-1]
        return raw_val
    stripped = raw_val.strip(" \t\r")
    return stripped if (stripped or not raw_val) else raw_val


def split_thinking(text: str, *, finished: bool, markers: tuple[str, str] = THINK_MARKERS) -> tuple[str, str]:
    """(reasoning, answer) of a thinking reply; rescues tool calls written before/without </think>."""

    opener, closer = markers
    if opener and not text.startswith(opener):
        start = text.find(opener)
        if start > 0:
            prefix = text[:start]
            prefix = prefix[: len(prefix) - _partial_tag(prefix, opener)]
            reasoning, answer = split_thinking(text[start:], finished=finished, markers=markers)
            return reasoning, prefix + answer
        if not finished:
            hold = _pt_partial_hold(text, (opener, closer))
            return "", text[: len(text) - hold]
        return "", text
    if opener:
        text = text[len(opener):].lstrip("\n")

    end = text.find(closer)
    real_call = _PT_REAL_CALL_START_RE.search(text)
    call_pos = real_call.start() if real_call is not None else -1

    # Case 1: Normal `</think>` appears before any real tool call
    if end >= 0 and (call_pos < 0 or end < call_pos):
        return text[:end], text[end + len(closer):].lstrip("\n")

    # Case 2: A confirmed real tool call (`<tool_call><function=...` etc.) started BEFORE `</think>` (or without `</think>`)
    if call_pos >= 0:
        if not finished:
            return text[:call_pos], ""
        if end > call_pos:
            # Strip the stray `</think>` that came after the tool call while keeping all tool calls & trailing text
            after = text[call_pos:end] + "\n" + text[end + len(closer):]
            return text[:call_pos].rstrip(), after.lstrip("\n")
        return text[:call_pos], text[call_pos:]

    # Case 3: No `</think>` and no confirmed real call yet; while streaming, hold unconfirmed `<tool_call` near tail
    if not finished:
        for m_cand in _PT_CAND_OPEN_RE.finditer(text):
            cpos = m_cand.start()
            if len(text) - cpos <= 48:
                return text[:cpos], ""
        hold = _pt_partial_hold(text, (closer,))
        return text[: len(text) - hold], ""
    return text, ""


def reasoning_count(tokens: list[int], think_end: int | None) -> int:
    """A thinking reply's reasoning tokens: through its close ``think_end`` (None or -1: not thinking), else all."""

    if think_end is None or think_end < 0:
        return 0
    return tokens.index(think_end) + 1 if think_end in tokens else len(tokens)


def think_markers(tokenizer: Any) -> tuple[str, str]:
    """Gemma 4's thought channel when the tokenizer has its ``<channel|>`` token, else Qwen's ``</think>``."""

    try:
        close = tokenizer.convert_tokens_to_ids(CHANNEL_MARKERS[1])
    except Exception:  # noqa: BLE001 - a tokenizer without the lookup: the default markers
        return THINK_MARKERS
    unk = getattr(tokenizer, "unk_token_id", None)
    return CHANNEL_MARKERS if isinstance(close, int) and close >= 0 and close != unk else THINK_MARKERS


def hide_tool_calls(text: str, *, finished: bool) -> str:
    """Hide tool-call blocks, bare <function=...> blocks, and partial opening tags while streaming."""

    return _pt_hide_tool_markup(text, finished=finished)


def render_prompt_ids(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    enable_thinking: bool = False,
    add_generation_prompt: bool = True,
    reasoning_effort: str | None = None,
    late_system: str | None = None,
) -> list[int]:
    """Render chat tokens; Qwen3.8 thinking effort ``medium`` preserves the system block, while default ``xhigh`` adds an instruction."""

    if late_system is None:
        late_system = template_late_system(tokenizer)
    messages = _normalize_tool_call_arguments(normalize_messages(messages, late_system=late_system))
    kwargs: dict[str, Any] = {
        "add_generation_prompt": add_generation_prompt,
        "enable_thinking": enable_thinking,
        "thinking_mode": "thinking" if enable_thinking else "chat",   # DeepSeek-V4's templates read this switch
    }
    if enable_thinking and reasoning_effort:
        kwargs["reasoning_effort"] = reasoning_effort
    if tools:
        kwargs["tools"] = tools
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("tools", None)
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    if isinstance(rendered, str):
        rendered = tokenizer.encode(rendered)
    ids = [int(t) for t in rendered]
    if not enable_thinking and add_generation_prompt:
        ids = _close_open_think(tokenizer, ids)
    return ids


def _close_open_think(tokenizer: Any, ids: list[int]) -> list[int]:
    """Close a trailing bare ``<think>`` when thinking is off: GLM-5.3's template writes one whatever the switch."""

    if not ids:
        return ids
    try:
        if tokenizer.decode([ids[-1]]).strip() != "<think>":
            return ids
        close = tokenizer.encode("</think>", add_special_tokens=False)
    except Exception:  # noqa: BLE001 - a tokenizer without these tokens keeps the prompt as rendered
        return ids
    return ids + [int(t) for t in close] if len(close) == 1 else ids


def template_late_system(tokenizer: Any) -> str:
    """The role a later system message renders as in this tokenizer's chat template (see ``late_system_role``)."""

    return late_system_role(lambda messages: tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False))


def eos_ids_of(tokenizer: Any) -> frozenset[int]:
    values = getattr(tokenizer, "eos_token_ids", None)
    if values:
        return frozenset(int(t) for t in values)
    single = getattr(tokenizer, "eos_token_id", None)
    return frozenset({int(single)}) if single is not None else frozenset()


def is_title_request(messages: list[dict[str, Any]], tools: Any) -> bool:
    """Identify short session-title requests without tools so they can yield to foreground turns."""

    if tools or not messages or messages[0].get("role") != "system":
        return False
    size = sum(len(m["content"]) if isinstance(m.get("content"), str) else 4096 for m in messages)
    text = messages[0].get("content")
    return size < 4096 and isinstance(text, str) and "title" in text.lower()



class IncrementalText:
    """Decode only new tokens with the previous chunk as context so multi-byte characters split across tokens remain whole."""

    def __init__(self, tokenizer: Any, lock: Any) -> None:
        self.tokenizer = tokenizer
        self.lock = lock
        self.tokens: list[int] = []
        self.text = ""
        self._prefix = 0
        self._read = 0

    def extend(self, tokens: list[int]) -> str:
        self.tokens.extend(int(t) for t in tokens)
        with self.lock:
            before = self.tokenizer.decode(self.tokens[self._prefix:self._read])
            after = self.tokenizer.decode(self.tokens[self._prefix:])
        if len(after) > len(before) and not after.endswith("\ufffd"):
            self.text += after[len(before):]
            self._prefix, self._read = self._read, len(self.tokens)
        return self.text


class _LockedTokenizer:
    """The app's tokenizer behind its lock, for proposers on the scheduler thread."""

    def __init__(self, tokenizer: Any, lock: Any) -> None:
        self._tokenizer = tokenizer
        self._lock = lock

    def decode(self, ids: list[int]) -> str:
        with self._lock:
            return self._tokenizer.decode(ids)

    def encode(self, text: str, **kwargs: Any) -> list[int]:
        with self._lock:
            return self._tokenizer.encode(text, **kwargs)

    def convert_tokens_to_ids(self, token: str) -> Any:
        with self._lock:
            return self._tokenizer.convert_tokens_to_ids(token)


def strip_trailing_stops(tokens: list[int], stop_ids: set[int]) -> list[int]:
    end = len(tokens)
    while end > 0 and tokens[end - 1] in stop_ids:
        end -= 1
    return tokens[:end]


HARMONY_FINAL_MARKER = "<|channel|>final<|message|>"
HARMONY_ANALYSIS_MARKER = "<|channel|>analysis<|message|>"
HARMONY_TERMINATORS = ("<|return|>", "<|end|>", "<|call|>", "<|start|>")


def parse_harmony_output(text: str) -> tuple[str, str | None]:
    """Split Harmony content and reasoning, pass other text unchanged, and return empty content when the final channel is absent."""

    if "<|channel|>" not in text:
        return text, None

    reasoning: str | None = None
    if HARMONY_ANALYSIS_MARKER in text:
        reasoning = text.split(HARMONY_ANALYSIS_MARKER, 1)[1]
        for terminator in (HARMONY_FINAL_MARKER, *HARMONY_TERMINATORS):
            reasoning = reasoning.split(terminator, 1)[0]

    if HARMONY_FINAL_MARKER not in text:
        return "", reasoning
    content = text.split(HARMONY_FINAL_MARKER, 1)[1]
    for terminator in HARMONY_TERMINATORS:
        content = content.split(terminator, 1)[0]
    return content, reasoning


def streaming_visible_text(text: str) -> str:
    """The part of partially-decoded output that should stream to the client."""

    if "<|channel|>" not in text:
        return text
    content, _ = parse_harmony_output(text)
    return content
