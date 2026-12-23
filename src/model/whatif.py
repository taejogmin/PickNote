"""WHAT IF — 다섯 자리를 모두 내 챔피언으로 채운다면.

자리마다 후보(내 모스트 3 + 내 챔피언 풀)를 모아 가능한 조합을 전부 매긴다.
상대는 '평균 팀'(자리마다 픽률 가중 평균 챔피언)이다. 그래서 평균 팀끼리 붙으면 정확히 50%다.

모델 로짓은 슬롯 하나짜리 항(강함 · 평균 상대와의 상성)과 아군 두 자리짜리 항(궁합)의 합이라
조합 전체를 다섯 축 배열에 더해 한 번에 구한다. 후보가 자리마다 8개여도 3만 개 남짓이다.

숫자만 보여 준다 — "이 조합을 하라"는 말은 하지 않는다 (Riot 정책 · 업데이트 노트).
"""

from __future__ import annotations

import numpy as np

from src.model.fm import sigmoid
from src.model.recommend import MIN_GAMES, POSITIONS

MOST_N = 3          # 자리마다 모스트 몇 개
MOST_MIN = 3        # 그 자리에서 이만큼은 했어야 모스트로 친다
PER_POSITION = 12   # 한 자리 후보 상한
MAX_COMBOS = 400_000
PAIRS_N = 5
BINS = 24


def candidates(record: dict, pool: dict[str, list[int]]) -> dict[str, list[dict]]:
    """자리마다 후보 — 모스트(판 수 순) 먼저, 그다음 풀. 같은 챔피언은 한 번만, 출처는 둘 다 적는다."""
    out: dict[str, list[dict]] = {}
    for pos in POSITIONS:
        mine = sorted(((n, w, c) for (c, p), (n, w) in record.items() if p == pos and n >= MOST_MIN),
                      reverse=True)[:MOST_N]
        rows: dict[int, dict] = {}
        for n, w, c in mine:
            rows[c] = {"championId": int(c), "most": True, "pool": False, "games": int(n), "wins": int(w)}
        for c in pool.get(pos, []) or []:
            c = int(c)
            if c in rows:
                rows[c]["pool"] = True
            else:
                n, w = record.get((c, pos), (0, 0))
                rows[c] = {"championId": c, "most": False, "pool": True, "games": int(n), "wins": int(w)}
        out[pos] = list(rows.values())[:PER_POSITION]
    # 조합이 너무 많으면 후보가 가장 많은 자리부터 풀 쪽 끝을 자른다
    while np.prod([max(1, len(v)) for v in out.values()]) > MAX_COMBOS:
        pos = max(out, key=lambda p: len(out[p]))
        out[pos].pop()
    return out


def evaluate(rec, cands: dict[str, list[dict]], tier: int) -> dict:
    m, U, s = rec.model, rec.unknown, rec.scale
    W = m.pair_weight()
    pairs_on = bool(rec.base.use_pairs)

    # 자리마다 후보 슬롯. 후보가 없는 자리는 평균 챔피언 하나.
    slots, champs, info = [], [], []
    for p, pos in enumerate(POSITIONS):
        rows = cands.get(pos) or []
        if not rows:
            slots.append(np.array([U[p]])); champs.append(np.array([-1])); info.append([None])
            continue
        sl = np.array([rec.slot_of.get((r["championId"], p), U[p]) for r in rows], dtype=np.int64)
        slots.append(sl); champs.append(np.array([r["championId"] for r in rows])); info.append(rows)

    def strength(p, sl):
        return (m.b[sl] + m.tier_b[tier, sl]) - (m.b[U[p]] + m.tier_b[tier, U[p]])

    def counter(p, sl):
        """평균 상대 팀과의 상성 — 평균 챔피언이 같은 자리에 있을 때 대비."""
        if not pairs_on:
            return np.zeros(len(sl))
        tot = np.zeros(len(sl))
        for q in range(5):
            dq, aq = m.d[U[q]], m.a[U[q]]
            tot += m.cx[p, q] * ((m.a[sl] - m.a[U[p]]) @ dq) - m.cx[q, p] * ((m.d[sl] - m.d[U[p]]) @ aq)
        return tot

    def synergy(p, q, si, sj):
        """아군 두 자리 궁합 — 평균 팀의 같은 두 자리 대비. (n_p, n_q)"""
        if not pairs_on:
            return np.zeros((len(si), len(sj)))
        return W[p, q] * (m.v[si] @ m.v[sj].T - float(m.v[U[p]] @ m.v[U[q]]))

    def axis(arr, p):
        shape = [1] * 5
        shape[p] = -1
        return arr.reshape(shape)

    st = [strength(p, slots[p]) for p in range(5)]
    co = [counter(p, slots[p]) for p in range(5)]
    S = sum(axis(st[p], p) for p in range(5))
    C = sum(axis(co[p], p) for p in range(5))
    Y = 0.0
    dup = np.zeros([len(x) for x in slots], dtype=bool)
    for p in range(5):
        for q in range(p + 1, 5):
            sy = synergy(p, q, slots[p], slots[q])
            shape = [1] * 5
            shape[p], shape[q] = len(slots[p]), len(slots[q])
            Y = Y + sy.reshape(shape)
            same = (champs[p][:, None] == champs[q][None, :]) & (champs[p][:, None] >= 0)
            dup |= same.reshape(shape)
    shape = dup.shape
    S, C, Y = (np.broadcast_to(x, shape) for x in (S, C, Y))
    total = S + C + Y
    win = sigmoid(s * total)
    ok = ~dup
    if not ok.any():
        return {"available": False, "reason": "같은 챔피언만 겹쳐서 만들 수 있는 조합이 없습니다"}

    def combo(flat):
        idx = np.unravel_index(flat, shape)
        w = float(win[idx])
        k = w * (1 - w) * 100 * s
        team = []
        for p, pos in enumerate(POSITIONS):
            i = int(idx[p])
            r = info[p][i]
            slot = int(slots[p][i])
            games = int(rec.games[slot]) if slot < len(rec.games) else 0
            team.append({
                "position": pos,
                "championId": None if r is None else r["championId"],
                "most": bool(r and r["most"]), "pool": bool(r and r["pool"]),
                "strength": round(float(st[p][i]) * k, 2),
                "lowSample": r is not None and games < MIN_GAMES,
                "noData": r is not None and games == 0,
            })
        return {
            "winrate": round(w * 100, 2),
            "strength": round(float(S[idx]) * k, 2),
            "synergy": round(float(Y[idx]) * k, 2),
            "counter": round(float(C[idx]) * k, 2),
            "team": team,
        }

    flat_win = np.where(ok, win, -np.inf).ravel()
    best = combo(int(np.argmax(flat_win)))
    worst = combo(int(np.argmin(np.where(ok, win, np.inf).ravel())))

    vals = win[ok] * 100
    lo, hi = float(vals.min()), float(vals.max())
    counts, edges = np.histogram(vals, bins=BINS, range=(lo, hi if hi > lo else lo + 1e-6))

    # 짝 궁합 — 둘 다 평균 챔피언으로 바꿨을 때 대비 '둘이 함께라서' 생기는 몫만 (상호작용).
    # 각자 평균 팀과 어울리는 정도는 빼야 짝 자체의 궁합이다.
    pairs = []
    if pairs_on:
        for p in range(5):
            for q in range(p + 1, 5):
                if info[p][0] is None or info[q][0] is None:
                    continue
                dv_p = m.v[slots[p]] - m.v[U[p]]
                dv_q = m.v[slots[q]] - m.v[U[q]]
                inter = W[p, q] * (dv_p @ dv_q.T) * s * 25.0
                for i, ri in enumerate(info[p]):
                    for j, rj in enumerate(info[q]):
                        if ri["championId"] == rj["championId"]:
                            continue
                        if slots[p][i] == U[p] or slots[q][j] == U[q]:
                            continue   # 그 자리 기록이 없는 챔피언은 궁합을 모른다
                        pairs.append({"a": {"championId": ri["championId"], "position": POSITIONS[p]},
                                      "b": {"championId": rj["championId"], "position": POSITIONS[q]},
                                      "pp": round(float(inter[i, j]), 2)})
    pairs.sort(key=lambda r: -r["pp"])
    good = [r for r in pairs if r["pp"] > 0][:PAIRS_N]
    bad = [r for r in reversed(pairs) if r["pp"] < 0][:PAIRS_N]

    return {
        "available": True,
        "combos": int(ok.sum()),
        "candidates": cands,
        "best": best,
        "worst": worst,
        "median": round(float(np.median(vals)), 2),
        "hist": {"counts": counts.tolist(), "lo": round(lo, 2), "hi": round(hi, 2)},
        "pairs": {"good": good, "bad": bad, "total": len(pairs)},
        "usePairs": pairs_on,
    }
