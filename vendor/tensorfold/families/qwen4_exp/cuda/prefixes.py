"""Select and retain prompt prefixes without consuming a longer chain when a spare slot can hold a copy."""


from . import image_rows


def _matches(entry, prompt, vision_meta):
    ids, _, snap, _ = entry
    n = len(ids)
    if n >= len(prompt) or prompt[:n] != ids:
        return False
    sig = image_rows.media_sig(vision_meta, n)
    return sig is not None and snap.get("media", ()) == sig


def _best(kept, prompt, busy=(), vision_meta=None):
    return max((k for k in kept if id(k[1]) not in busy and _matches(k, prompt, vision_meta)),
               key=lambda k: len(k[0]), default=None)


def _longer(kept, entry):
    return any(k[1] is entry[1] and len(k[0]) > len(entry[0]) for k in kept)


MAX_PER_SLOT = 16


def _touch(owner, entry) -> None:
    """Promote ``entry`` (and any root prefix on the same slot) to MRU and count its hit."""

    entry[2]["hits"] = int(entry[2].get("hits", 0)) + 1
    st = entry[1]
    promoted = [k for k in owner.kept if k is entry or (k[1] is st and k[2].get("root"))]
    if promoted:
        pset = {id(k) for k in promoted}
        owner.kept = [k for k in owner.kept if id(k) not in pset] + promoted


def _pick_idle_slot(owner, busy, *, avoid=None, prefer_not_solo=False):
    """Choose the coldest idle kept slot to reclaim: prefer non-root, lowest-hit, oldest-LRU slots."""

    solo_st = getattr(getattr(owner, "solo", None), "st", None) if prefer_not_solo else None
    slots: dict[int, tuple] = {}
    for idx, (ids, st, snap, _) in enumerate(owner.kept):
        if st is avoid or id(st) in busy:
            continue
        sid = id(st)
        prev = slots.get(sid)
        is_root = bool(snap.get("root"))
        hits = int(snap.get("hits", 0))
        if prev is None:
            slots[sid] = (st, is_root, hits, idx, len(ids))
        else:
            slots[sid] = (st, prev[1] or is_root, max(prev[2], hits), max(prev[3], idx), max(prev[4], len(ids)))
    if not slots:
        return None
    cands = list(slots.values())
    if solo_st is not None:
        non_solo = [c for c in cands if c[0] is not solo_st]
        if non_solo:
            cands = non_solo
    # Evict lowest priority: (has_root, has_hits > 0, last_used_idx)
    cands.sort(key=lambda c: (1 if c[1] else 0, 1 if c[2] > 0 else 0, c[3]))
    return cands[0][0]


def _thin_slot(owner, st) -> None:
    """Keep at most MAX_PER_SLOT entries on one slot: protect roots, hot entries, and newest 3; thin densest middle."""

    mine = [k for k in owner.kept if k[1] is st]
    if len(mine) <= MAX_PER_SLOT:
        return
    by_len = sorted(mine, key=lambda k: len(k[0]))
    protected = {id(k) for k in by_len[-3:]}
    for k in by_len:
        if k[2].get("root") or int(k[2].get("hits", 0)) > 0:
            protected.add(id(k))
    drop: set[int] = set()
    cur = list(by_len)
    while len(cur) > MAX_PER_SLOT:
        # Pick removable entry with smallest distance to its immediate neighbors (keeps checkpoints evenly spaced!)
        best_i, best_gap = None, 1 << 60
        for i in range(len(cur)):
            if id(cur[i]) in protected:
                continue
            left = len(cur[i][0]) - len(cur[i - 1][0]) if i > 0 else (1 << 50)
            right = len(cur[i + 1][0]) - len(cur[i][0]) if i + 1 < len(cur) else (1 << 50)
            gap = min(left, right)
            if gap < best_gap:
                best_gap, best_i = gap, i
        if best_i is None:
            # Fallback: drop oldest removable entry even if hot (never drop the newest 2)
            newest2 = {id(k) for k in cur[-2:]}
            best_i = next((i for i, k in enumerate(cur) if id(k) not in newest2 and not k[2].get("root")), 0)
        drop.add(id(cur.pop(best_i)))
    if drop:
        owner.kept = [k for k in owner.kept if id(k) not in drop]


def _evict_one_entry(owner):
    """Evict one LRU entry when len(kept) > keep, protecting root entries until no non-root entries remain."""

    # Prefer evicting oldest non-root entry that shares its slot with other entries, then oldest non-root, then oldest
    counts: dict[int, int] = {}
    for _, st, _, _ in owner.kept:
        counts[id(st)] = counts.get(id(st), 0) + 1
    for pred in (
        lambda k: not k[2].get("root") and counts.get(id(k[1]), 0) > 1 and int(k[2].get("hits", 0)) == 0,
        lambda k: not k[2].get("root") and counts.get(id(k[1]), 0) > 1,
        lambda k: not k[2].get("root"),
        lambda k: True,
    ):
        for i, k in enumerate(owner.kept):
            if pred(k):
                return owner.kept.pop(i)
    return owner.kept.pop(0)


def slot_for(owner, prompt: list[int], reuse: bool, vision_meta=None):
    """Copy a fork into spare capacity; otherwise retain the released idle-slot and memory-pressure behavior."""

    busy = owner._busy()
    best = _best(owner.kept, prompt, vision_meta=vision_meta) if reuse else None
    fork = best is not None and (id(best[1]) in busy or _longer(owner.kept, best))
    if fork:
        if not owner.free:
            idle = _pick_idle_slot(owner, busy, avoid=best[1], prefer_not_solo=True)
            if idle is not None:
                owner._drop_kept(idle)
                owner.free.append(idle)
        if owner.free:
            spare = owner.free.pop()
            try:
                if owner._grow(spare, len(prompt) + owner.depth + 2, protect=best[1]):
                    spare.copy_prefix(best[1], len(best[0]), best[2]["mtp_len"])
                    _touch(owner, best)
                    return spare, {"state": best[2], "tail": best[3]}, len(best[0])
            except Exception:
                owner.free.append(spare)
                owner._shrink(spare, force=True)
                raise
            owner.free.append(spare)
        best = _best(owner.kept, prompt, busy, vision_meta=vision_meta) if reuse else None
        if best is not None and owner.free and _longer(owner.kept, best):
            best = None
    if best is not None:
        n = len(best[0])
        b_media = best[2].get("media", ())
        _touch(owner, best)
        owner.kept = [k for k in owner.kept if k[1] is not best[1]
                      or (len(k[0]) <= n and best[0][:len(k[0])] == k[0]
                          and k[2].get("media", ()) == tuple(m for m in b_media if m[2] <= len(k[0])))]
        return best[1], {"state": best[2], "tail": best[3]}, n
    if not owner.free:
        idle = _pick_idle_slot(owner, busy)
        if idle is None:
            raise RuntimeError("no free stream slot")
        owner._drop_kept(idle)
        owner.free.append(idle)
    return owner.free.pop(), None, 0


def remember(owner, ids, st, snap, tail) -> None:
    """Keep each slot's prefix chain with per-slot thinning and root-protected LRU eviction."""

    media = snap.get("media", ())
    prev_hits = 0
    prev_root = False
    gone = []
    kept_next = []
    for k in owner.kept:
        if k[0] == ids and k[2].get("media", ()) == media:
            gone.append(k[1])
            prev_hits = max(prev_hits, int(k[2].get("hits", 0)))
            prev_root = prev_root or bool(k[2].get("root"))
        else:
            kept_next.append(k)
    if prev_hits:
        snap["hits"] = max(int(snap.get("hits", 0)), prev_hits)
    if prev_root:
        snap["root"] = True
    owner.kept = kept_next + [(ids, st, snap, tail)]
    _thin_slot(owner, st)
    while len(owner.kept) > owner.keep:
        gone.append(_evict_one_entry(owner)[1])
    busy = owner._busy()
    for old in gone:
        if old is not st and id(old) not in busy and all(k[1] is not old for k in owner.kept) and \
                all(f is not old for f in owner.free):
            owner.free.append(old)
