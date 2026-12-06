"""Message-start resume points for CUDA engines, found by the Mac planner's rule through the CUDA chat template."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

MIN_GAP = 256            # a snapshot this close to the prompt start or to the previous snapshot saves too little


class TemplateTokens:
    """The tokenizer surface ``message_markers`` reads, over a CUDA server's tokenizer and chat template."""

    def __init__(self, tok: Any, template: Any) -> None:
        self.tok, self.template = tok, template
        self.added_tokens_decoder = tok.get_added_tokens_decoder()
        self.all_special_ids = [int(i) for i, t in self.added_tokens_decoder.items() if t.special]

    def apply_chat_template(self, messages: list[dict[str, Any]], tokenize: bool = True,
                            add_generation_prompt: bool = False, **kwargs: Any):
        text = self.template.template.render(**self.template.specials, messages=messages,
                                             add_generation_prompt=add_generation_prompt, **kwargs)
        return self.tok.encode(text, add_special_tokens=False).ids if tokenize else text


GRID_STEP_NEAR = 4096
GRID_STEP_FAR = 8192
MSG_GAP_NEAR = 1024
MSG_GAP_FAR = 4096


def snapshot_points(openers: Sequence[int], assistant: Sequence[int]) -> Callable[[Sequence[int]], list[int]]:
    """Multi-granularity resume points: shared system root, adaptive message boundaries, last turns, and aligned grid."""

    from tensorfold.engine.prefill_plan import PrefillPlan

    plan = PrefillPlan(openers=openers, assistant=assistant, min_chunk=max(MIN_GAP, len(assistant)))

    def points(ids: Sequence[int]) -> list[int]:
        n = len(ids)
        if n <= MIN_GAP + 1:
            return []
        arr = np.asarray(ids, dtype=np.int64)
        found = plan.points(arr)
        starts = [int(x) for x in (np.flatnonzero(np.isin(arr, plan.openers)) if plan.openers else ())]
        chosen: list[int] = []

        # 1. Shared system+tools root (starts[1]) always included first if >= MIN_GAP
        if len(starts) > 1 and MIN_GAP <= starts[1] < n:
            chosen.append(starts[1])

        # 2. Adaptive message starts across conversation history
        for s in starts[2:]:
            if not (MIN_GAP <= s < n):
                continue
            gap = MSG_GAP_NEAR if s < 32768 else MSG_GAP_FAR
            if not chosen or s - chosen[-1] >= gap:
                chosen.append(s)

        # 3. Last 2 message starts + last assistant start (for immediate retry/edit recovery)
        tail_pts = set()
        for s in starts[-2:]:
            if MIN_GAP <= s < n:
                tail_pts.add(s)
        if found and MIN_GAP <= found[-1] < n:
            tail_pts.add(int(found[-1]))
        for p in sorted(tail_pts):
            if all(abs(p - c) >= MIN_GAP for c in chosen):
                chosen.append(p)

        chosen = sorted(set(chosen))

        # 4. Aligned periodic grid checkpoints inside giant messages / huge cold prefills (4096 / 8192 aligned)
        anchors = [0, *chosen, n]
        grid_pts: list[int] = []
        for lo, hi in zip(anchors, anchors[1:]):
            step = GRID_STEP_NEAR if lo < 65536 else GRID_STEP_FAR
            if hi - lo <= step + MIN_GAP:
                continue
            # Snap to multiples of step to align with 4096-row prefill chunks (zero mid-chunk splits)
            p = ((lo // step) + 1) * step
            while p <= hi - MIN_GAP:
                if p >= lo + MIN_GAP and p < n:
                    grid_pts.append(p)
                step = GRID_STEP_NEAR if p < 65536 else GRID_STEP_FAR
                p += step

        out: list[int] = []
        for p in sorted(set(chosen + grid_pts)):
            if MIN_GAP <= p < n and (not out or p - out[-1] >= MIN_GAP):
                out.append(p)
        return out

    points.root_of = lambda ids: (  # helper for tagging shared system root
        int(starts[1]) if plan.openers and len(starts := np.flatnonzero(np.isin(np.asarray(ids, dtype=np.int64), plan.openers))) > 1 else None
    )
    return points


def resume_points(model_dir: str | Path) -> Callable[[Sequence[int]], list[int]] | None:
    """``snapshot_points`` for this checkpoint's chat template, or None when it marks no message starts."""

    from tokenizers import Tokenizer

    from tensorfold.engine.prefill_plan import message_markers

    from .chat_template import ChatTemplate

    model_dir = Path(model_dir)
    _tok_p = model_dir / "tokenizer.json"
    if not _tok_p.is_file():
        _tok_p = model_dir / "tokenizer-compat" / "tokenizer.json"
    if not _tok_p.is_file():
        return None
    try:
        tokens = TemplateTokens(Tokenizer.from_file(str(_tok_p)), ChatTemplate(model_dir))
        openers, assistant = message_markers(tokens)
    except (OSError, ValueError, KeyError):
        return None
    return snapshot_points(openers, assistant) if openers or assistant else None
