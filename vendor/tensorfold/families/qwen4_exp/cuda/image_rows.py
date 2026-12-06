"""Image embeddings and full prompt rotary positions owned by one Flash Next stream."""

import torch
import triton
import triton.language as tl


@triton.jit
def rope_axis(pos, ROPE, DELTA, length, index, MODE: tl.constexpr, S1: tl.constexpr, S2: tl.constexpr):
    if MODE == 0:
        axis = pos
    elif MODE == 1:
        axis = pos + tl.load(DELTA)
    else:
        live = pos < length
        text = pos + tl.load(DELTA)
        pt = tl.load(ROPE + pos * 3, mask=live, other=0)
        ph = tl.load(ROPE + pos * 3 + 1, mask=live, other=0)
        pw = tl.load(ROPE + pos * 3 + 2, mask=live, other=0)
        axis = tl.where((index % 3 == 1) & (index < 3 * S1), ph,
                        tl.where((index % 3 == 2) & (index < 3 * S2), pw, pt))
        axis = tl.where(live, axis, text)
    return axis


def vision_meta(prepared) -> dict | None:
    """Compact canonical media metadata (spans, hashes, grids, cumulative rope deltas) without holding pixel arrays."""

    if prepared is None:
        return None
    if isinstance(prepared, dict) and "items" in prepared and "spans" in prepared:
        return prepared
    items = []
    img_spans = tuple(getattr(prepared, "image_spans", ()))
    img_hashes = tuple(getattr(prepared, "image_hashes", ()))
    img_grid = getattr(prepared, "image_grid_thw", None)
    for i, (start, end) in enumerate(img_spans):
        g = tuple(int(x) for x in img_grid[i]) if img_grid is not None and i < len(img_grid) else ()
        h = str(img_hashes[i]) if i < len(img_hashes) else ""
        items.append(("img", int(start), int(end), h, g))
    vid_spans = tuple(getattr(prepared, "video_spans", ()))
    vid_hashes = tuple(getattr(prepared, "video_hashes", ()))
    vid_grid = getattr(prepared, "video_grid_thw", None)
    if vid_spans:
        idx = 0
        if vid_grid is not None:
            for v, row in enumerate(vid_grid):
                t, gh, gw = (int(x) for x in row)
                vh = str(vid_hashes[v]) if v < len(vid_hashes) else ""
                for f in range(t):
                    if idx < len(vid_spans):
                        start, end = vid_spans[idx]
                        items.append(("vid", int(start), int(end), vh, (f, t, gh, gw)))
                        idx += 1
        while idx < len(vid_spans):
            start, end = vid_spans[idx]
            items.append(("vid", int(start), int(end), "", (idx,)))
            idx += 1
    items.sort(key=lambda x: (x[1], x[2], x[0]))
    spans = tuple((x[1], x[2]) for x in items)
    pos_ids = getattr(prepared, "position_ids", None)
    rope_delta = int(getattr(prepared, "rope_delta", 0))
    span_deltas = []
    for a, b in spans:
        if pos_ids is not None and b < pos_ids.shape[-1]:
            da = int(pos_ids[0, 0, b]) - b
        else:
            da = rope_delta
        span_deltas.append((a, b, da))
    return {"items": tuple(items), "spans": spans, "span_deltas": tuple(span_deltas), "rope_delta": rope_delta}


def safe_cut(meta, pos: int) -> bool:
    """True when ``pos`` does not split any image or video placeholder span."""

    return meta is None or not any(a < pos < b for a, b in meta["spans"])


def media_sig(vision_or_meta, limit: int) -> tuple | None:
    """Canonical media signature covering [0, limit), or None if ``limit`` splits a media span."""

    if vision_or_meta is None:
        return ()
    meta = vision_or_meta if isinstance(vision_or_meta, dict) else vision_meta(vision_or_meta)
    if not safe_cut(meta, limit):
        return None
    return tuple(item for item in meta["items"] if item[2] <= limit)


def delta_at(meta, pos: int) -> int:
    """Exact cumulative mRoPE decode offset after prefix [0, pos) (for any safe cut ``pos``)."""

    if meta is None:
        return 0
    d = 0
    for _, b, da in meta["span_deltas"]:
        if b <= pos:
            d = da
        else:
            break
    return d


def begin(engine, stream, tower, start: int = 0) -> None:
    """Encode uncached images on an admitted slot before prompt passes (skipping images already in [0, start))."""

    if stream.vision is None:
        return
    if tower is None:
        raise ValueError("image inputs require starting this server with --vision")
    prepared = stream.vision
    meta = getattr(stream, "_vision_meta", None) or vision_meta(prepared)
    stream._vision_meta = meta
    if not safe_cut(meta, start):
        raise ValueError("resumed prefix splits an image or video span")
    has_uncached = any(b > start for _, b in meta["spans"])
    if not has_uncached:
        if tuple(stream.prompt) != tuple(prepared.token_ids):
            raise ValueError("vision preparation belongs to different prompt tokens")
        if tuple(prepared.position_ids.shape) != (3, 1, len(stream.prompt)):
            raise ValueError("image positions must have shape (3, 1, prompt tokens)")
        st = engine.st
        st.image_rows, st.image_features = (), None
        st.set_rope_delta(int(prepared.rope_delta))
        ratio = int(getattr(st, "ratio", 4))
        b0 = (start // ratio) * ratio
        if any(b > b0 for _, b in meta["spans"]):
            st.image_positions = torch.tensor(
                prepared.position_ids[:, 0, :].T, dtype=torch.int32, device=st.pos_dev.device
            ).contiguous()
        else:
            st.image_positions = None
        stream.vision = None
        return
    attach(engine.st, tower.encode(prepared, stream.prompt, start=start), len(stream.prompt))
    stream.vision = None


def attach(st, encoded, length: int) -> None:
    """Keep absolute image positions through decode, including pool blocks that cross the prompt end."""

    if encoded.positions.shape != (3, length) or len(encoded.rows) != encoded.features.shape[0]:
        raise ValueError("image features and rotary positions must cover the prepared prompt")
    if any(p < 0 or p >= length for p in encoded.rows):
        raise ValueError("image feature row is outside the prepared prompt")
    st.image_positions = encoded.positions.t().contiguous().to(dtype=torch.int32)
    st.image_rows, st.image_features = tuple(encoded.rows), encoded.features
    st.set_rope_delta(encoded.rope_delta)


def embed(segs, b, streams: int) -> None:
    """Replace image placeholder embeddings in each prompt piece, preserving every text row."""

    for st, a0, a1 in segs:
        if st.image_features is None:
            continue
        inside = [(i, p - st.pos + a0) for i, p in enumerate(st.image_rows) if st.pos <= p < st.pos + a1 - a0]
        if inside:
            source, target = zip(*inside)
            source = torch.tensor(source, dtype=torch.int64, device=b.h.device)
            target = torch.tensor(target, dtype=torch.int64, device=b.h.device)
            b.h.index_copy_(0, target, st.image_features.index_select(0, source).to(b.h.dtype).repeat(1, streams))


def finish(st) -> None:
    """Image feature tensors end with prefill; clear image_positions when no unfinished pool block holds image rows."""

    st.image_rows, st.image_features = (), None
    if st.image_positions is not None:
        n = int(st.image_positions.shape[0])
        ratio = int(getattr(st, "ratio", 4))
        b0 = (n // ratio) * ratio
        if b0 >= n:
            st.image_positions = None
        else:
            expect = b0 + int(st.rope_delta)
            if st.image_positions[b0].tolist() == [expect, expect, expect]:
                st.image_positions = None
