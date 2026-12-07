"""Prepare bounded text or image prompts before queueing GPU work."""
from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any
import uuid

from tensorfold.server.errors import CapacityError, RequestError, refusal
from tensorfold.server.messages import _normalize_tool_call_arguments, normalize_messages
from tensorfold.vision.images import DEFAULT_LIMITS, ImageLimits


@dataclass
class RenderedPrompt:
    tokens: list[int]
    history_len: int = 0
    vision: Any = None


def has_images(messages):
    return any(isinstance(m, dict) and isinstance(m.get('content'), list)
               and any(isinstance(p, dict) and p.get('type') in ('image_url', 'video_url') for p in m['content'])
               for m in messages or [])


IMAGE_SLOTS = threading.BoundedSemaphore(16)      # requests decoding and processing images at once (host memory)
IMAGE_WAITERS = threading.BoundedSemaphore(128)   # requests waiting for a slot; past that, refused at once
IMAGE_WAIT_S = 60.0


def image_slot():
    """Hold one image-preparation slot, or refuse with 503 when the queue is full or the wait runs out."""
    if not IMAGE_WAITERS.acquire(blocking=False):
        raise CapacityError('image request queue is full; retry shortly')
    try:
        if not IMAGE_SLOTS.acquire(timeout=IMAGE_WAIT_S):
            raise CapacityError('image processing capacity is busy; retry shortly')
    finally:
        IMAGE_WAITERS.release()
    return IMAGE_SLOTS


def _frontend_literal_markers(frontend) -> tuple[str, ...]:
    inner = getattr(frontend, 'frontend', frontend)
    markers = []
    for attr in ('image_token', 'video_token'):
        tok = getattr(inner, attr, None)
        if isinstance(tok, str) and tok and tok not in markers:
            markers.append(tok)
    return tuple(markers)


def _contains_any_marker(obj: Any, markers: tuple[str, ...]) -> bool:
    if isinstance(obj, str):
        return any(m in obj for m in markers)
    if isinstance(obj, list):
        return any(_contains_any_marker(v, markers) for v in obj)
    if isinstance(obj, tuple):
        return any(_contains_any_marker(v, markers) for v in obj)
    if isinstance(obj, dict):
        return any(_contains_any_marker(k, markers) or _contains_any_marker(v, markers) for k, v in obj.items())
    return False


def _replace_markers(obj: Any, replacements: list[tuple[str, str]]) -> Any:
    if isinstance(obj, str):
        out = obj
        for old, new in replacements:
            if old in out:
                out = out.replace(old, new)
        return out
    if isinstance(obj, list):
        return [_replace_markers(v, replacements) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_replace_markers(v, replacements) for v in obj)
    if isinstance(obj, dict):
        return {
            (_replace_markers(k, replacements) if isinstance(k, str) else k): _replace_markers(v, replacements)
            for k, v in obj.items()
        }
    return obj


def _escape_literal_markers(obj: Any, markers: tuple[str, ...]) -> tuple[Any, dict[str, str]]:
    """Replace literal image/video marker strings in data with pure-ASCII per-request sentinels (no-op when absent)."""
    if not markers or obj is None or not _contains_any_marker(obj, markers):
        return obj, {}
    replacements: list[tuple[str, str]] = []
    sentinel_to_marker: dict[str, str] = {}
    for idx, marker in enumerate(markers):
        if not _contains_any_marker(obj, (marker,)):
            continue
        while True:
            sentinel = f"__TFLIT{idx}_{uuid.uuid4().hex}__"
            if not _contains_any_marker(obj, (sentinel,)):
                break
        replacements.append((marker, sentinel))
        sentinel_to_marker[sentinel] = marker
    return _replace_markers(obj, replacements), sentinel_to_marker


def escape_tools_markers(frontend, tools: Any) -> tuple[Any, dict[str, str]]:
    """Escape literal vision marker strings inside tool schemas for multimodal prompts."""
    if not tools or frontend is None:
        return tools, {}
    return _escape_literal_markers(tools, _frontend_literal_markers(frontend))


def prepare_images(frontend, messages, render, *, context_limit=None, limits: ImageLimits = DEFAULT_LIMITS,
                   extra_literal_markers: dict[str, str] | None = None):
    from tensorfold.vision.images import ImageInputError, ImageSource, load_images, split_images

    if frontend is None:
        raise RequestError('image input requires a supported vision checkpoint served with --vision')
    allow_urls = bool(getattr(frontend, 'allow_urls', False))
    videos = bool(getattr(frontend, 'videos', False))       # a frontend that encodes video frames too
    try:
        template, sources = split_images(messages, limits=limits, allow_urls=allow_urls, allow_videos=videos)
    except (ImageInputError, ValueError) as exc:
        raise RequestError(str(exc)) from exc
    markers = _frontend_literal_markers(frontend)
    template, literal_markers = _escape_literal_markers(template, markers)
    if extra_literal_markers:
        literal_markers = {**extra_literal_markers, **literal_markers}
    slot = image_slot()
    try:
        images = load_images([s for s in sources if isinstance(s, ImageSource)], limits=limits, allow_urls=allow_urls)
        budget = {} if limits.max_visual_tokens == DEFAULT_LIMITS.max_visual_tokens else \
            {"max_visual_tokens": limits.max_visual_tokens}
        clips = [s for s in sources if not isinstance(s, ImageSource)]
        if clips:
            from tensorfold.vision.videos import load_videos

            budget["videos"] = load_videos(clips, frontend.video_size, allow_urls=allow_urls)
        if literal_markers:
            budget["literal_markers"] = literal_markers
        prepared = frontend.prepare(render(template), images, max_prompt_tokens=context_limit, **budget)
    except (ImageInputError, ValueError, ImportError) as exc:
        raise refusal(str(exc)) from exc                # an image prompt past the window: context_length_exceeded
    finally:
        slot.release()
    return RenderedPrompt(list(prepared.token_ids), vision=prepared)


def prepare_prompt(app, messages, tools, thinking, prompt, fields):
    if prompt is not None:
        if isinstance(prompt, str):
            with app.tokenizer_lock:
                tokens = [int(t) for t in app.tokenizer.encode(prompt)]
        else:
            tokens = [int(t) for t in prompt]
        return RenderedPrompt(tokens)
    if not has_images(messages):
        tokens, history = app.render(messages, tools, thinking=thinking)
        return RenderedPrompt(tokens, history)
    messages = _normalize_tool_call_arguments(normalize_messages(messages, late_system=app.late_system,
                                                                 allow_images=True))
    effort = app.effort_for(fields.get('reasoning_effort'))

    vision = getattr(app, 'vision', None)
    esc_tools, tool_lit = escape_tools_markers(vision, tools)

    def render(template):
        kwargs = dict(add_generation_prompt=True, tokenize=False, enable_thinking=thinking)
        if esc_tools:
            kwargs['tools'] = esc_tools
        if thinking and effort:
            kwargs['reasoning_effort'] = effort
        with app.tokenizer_lock:
            return app.tokenizer.apply_chat_template(template, **kwargs)

    return prepare_images(vision, messages, render, context_limit=app.context_window or None,
                          limits=getattr(app, 'image_limits', DEFAULT_LIMITS),
                          extra_literal_markers=tool_lit or None)
