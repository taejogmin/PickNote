"""프로였다면 — 프로 경기 + 고티어 솔랭으로 배운 '챔피언 강함' 모델.

    python -m src.model.pro

- 프로 경기: Oracle's Elixir 자료 (https://oracleselixir.com — 연도별 CSV를 data/pro/ 에 받아 두거나 PICKNOTE_PRO_DATA 로 폴더를 알려 준다). 2024년부터.
  보통은 돌릴 필요가 없다 — 배포본에 학습된 models/pro.* 가 들어 있다.
- 고티어 솔랭: DB의 마스터 · 그랜드마스터 · 챌린저 경기 전부. 프로 경기만으로는 챔피언 × 자리가 너무 드물고
  (내 최근 픽의 12~14%가 프로 20판 미만), 프로 경기만 쓴 모델이 프로 경기를 더 못 맞혔다
  (10월 이후 프로 645판: 프로만 0.515 · 고티어 가중 4배 0.555 · 고티어만 0.559).
  고티어를 더 모을수록 이 모델도 다시 돌리면 된다.
- 챔피언 강함만 배운다 (L2 로지스틱). 궁합까지 배우기에는 프로 경기가 적다.
- 사이드 이점은 상수로 따로 배우고 예측에서는 뺀다 — 추천 모델과 같다.

저장: models/pro.npz (slots, w) · models/pro.json (경기 수 · 평가 AUC · 가중치).
평가: 프로 경기의 마지막 10%를 떼어 두고, 고티어도 그 날짜 전 것만 써서 한 번 학습해 잰다. 저장 모델은 전부로 다시 배운다.
"""

from __future__ import annotations

import datetime
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from src.model.fm import auc, sigmoid

ROOT = Path(__file__).resolve().parents[2]
PRO_DIR = Path(os.environ.get("PICKNOTE_PRO_DATA") or ROOT / "data" / "pro")
MODEL_DIR = ROOT / "models"
YEARS = (2024, 2025, 2026)
APEX_WEIGHT = 4.0       # 고티어 솔랭 한 판의 무게 (프로 한 판 = 1)
L2 = 10.0
ITERS = 400
LR = 0.5
OE_POS = {"top": 0, "jng": 1, "mid": 2, "bot": 3, "sup": 4}

_norm = lambda s: re.sub(r"[^a-z]", "", str(s).lower())


def _champion_ids() -> dict[str, int]:
    from src.data.champions import load
    ch = load()["champions"]
    by = {_norm(c["en"]): cid for cid, c in ch.items()}
    by.update({_norm(c["image"]): cid for cid, c in ch.items()})
    by.update({"wukong": 62, "nunuwillump": 20, "renataglasc": 888})
    return by


def load_pro() -> list[tuple[float, list[tuple[int, int]], int]]:
    """(시각 ms, 블루 5 + 레드 5의 (챔피언, 자리), 블루 승리)."""
    import pandas as pd
    by = _champion_ids()
    out = []
    for y in YEARS:
        f = PRO_DIR / f"{y}_LoL_esports_match_data_from_OraclesElixir.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f, low_memory=False, usecols=["gameid", "date", "side", "position", "champion", "result"])
        d = d[d.position.isin(OE_POS)]
        d = d.assign(cid=d.champion.map(lambda s: by.get(_norm(s))), q=d.position.map(OE_POS))
        for _gid, g in d.groupby("gameid", sort=False):
            if g.cid.isna().any():
                continue
            b = g[g.side == "Blue"].sort_values("q")
            r = g[g.side == "Red"].sort_values("q")
            if list(b.q) != [0, 1, 2, 3, 4] or list(r.q) != [0, 1, 2, 3, 4]:
                continue
            t = datetime.datetime.fromisoformat(str(g.date.iloc[0])).timestamp() * 1000
            lineup = [(int(c), q) for c, q in zip(b.cid, b.q)] + [(int(c), q) for c, q in zip(r.cid, r.q)]
            out.append((t, lineup, int(b.result.iloc[0])))
    out.sort(key=lambda x: x[0])
    return out


def load_apex():
    """DB의 고티어 경기 — (시각 ms 배열, (N,10) (챔피언, 자리) 배열, 블루 승리)."""
    from src.model.dataset import APEX_TIERS, load
    d = load(tiers=list(APEX_TIERS))
    ok = (d.X >= 0).all(1)
    champs = np.array([c for c, _ in d.slots])[d.X[ok]]
    return d.created_ms[ok], champs, d.y[ok].astype(int)


def _fit(X: np.ndarray, y: np.ndarray, wts: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    """X는 슬롯 번호 (N,10). 블루 − 레드 강함 합 + 사이드 상수."""
    w = np.zeros(n)
    c = 0.0
    N = wts.sum()
    for _ in range(ITERS):
        z = w[X[:, :5]].sum(1) - w[X[:, 5:]].sum(1) + c
        g = (sigmoid(z) - y) * wts
        gw = np.zeros(n)
        np.add.at(gw, X[:, :5].ravel(), np.repeat(g, 5))
        np.add.at(gw, X[:, 5:].ravel(), -np.repeat(g, 5))
        w -= LR * (gw / N + L2 * w / N)
        c -= LR * g.sum() / N
    return w, c


def train() -> dict:
    t0 = time.time()
    pro = load_pro()
    at, ax, ay = load_apex()
    slot: dict[tuple[int, int], int] = {}
    S = lambda c, q: slot.setdefault((int(c), int(q)), len(slot))
    PX = np.array([[S(c, q) for c, q in lineup] for _t, lineup, _y in pro], dtype=np.int64)
    PY = np.array([y for *_r, y in pro])
    PT = np.array([t for t, *_r in pro])
    AX = np.array([[S(c, q % 5) for q, c in enumerate(row)] for row in ax], dtype=np.int64).reshape(-1, 10)
    n = len(slot)

    # 평가 — 프로 마지막 10%, 고티어는 그 전 것만
    cut = PT[int(len(PT) * 0.9)]
    tr, te = PT < cut, PT >= cut
    atr = at < cut
    X = np.vstack([PX[tr], AX[atr]])
    y = np.concatenate([PY[tr], ay[atr]])
    wts = np.concatenate([np.ones(tr.sum()), np.full(atr.sum(), APEX_WEIGHT)])
    w, _c = _fit(X, y, wts, n)
    lin = lambda w, X: w[X[:, :5]].sum(1) - w[X[:, 5:]].sum(1)
    eval_auc = auc(lin(w, PX[te]), PY[te])

    # 저장 모델 — 전부로
    X = np.vstack([PX, AX])
    y = np.concatenate([PY, ay])
    wts = np.concatenate([np.ones(len(PY)), np.full(len(ay), APEX_WEIGHT)])
    w, c = _fit(X, y, wts, n)
    # 자리마다 출현 수 가중 평균을 0으로 — 모르는 챔피언(0)이 '그 자리 평균'이 되게
    cnt = np.zeros(n)
    np.add.at(cnt, X.ravel(), np.repeat(wts, 10))
    slots = np.array(sorted(slot, key=slot.get), dtype=np.int64)
    for q in range(5):
        k = slots[:, 1] == q
        w[k] -= np.average(w[k], weights=cnt[k])

    MODEL_DIR.mkdir(exist_ok=True)
    np.savez(MODEL_DIR / "pro.npz", slots=slots, w=w, games=cnt)
    meta = {
        "pro_games": int(len(PY)), "apex_games": int(len(ay)), "apex_weight": APEX_WEIGHT,
        "years": list(YEARS), "eval_auc": round(float(eval_auc), 4), "eval_games": int(te.sum()),
        "eval_from": datetime.datetime.fromtimestamp(cut / 1000).strftime("%Y-%m-%d"),
        "side": round(float(c), 4),
        "trained_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    (MODEL_DIR / "pro.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    meta["sec"] = round(time.time() - t0)
    return meta


# ---------------------------------------------------------------- 쓰기

class ProModel:
    def __init__(self, slots, w, meta):
        self.w = {(int(c), int(q)): float(v) for (c, q), v in zip(slots, w)}
        self.meta = meta

    @classmethod
    def load(cls, directory: Path = MODEL_DIR) -> "ProModel | None":
        try:
            a = np.load(directory / "pro.npz")
            meta = json.loads((directory / "pro.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        return cls(a["slots"], a["w"], meta)

    def winrate(self, mine: dict[str, int], theirs: dict[str, int]) -> float:
        """우리 팀 승률 (사이드 이점 뺀 값). 자리 → 챔피언. 모르는 챔피언은 그 자리 평균."""
        from src.model.recommend import POSITIONS
        z = sum(self.w.get((mine.get(p, -1), q), 0.0) - self.w.get((theirs.get(p, -1), q), 0.0)
                for q, p in enumerate(POSITIONS))
        return float(sigmoid(np.array(z)))


_cached: "ProModel | None" = None
_tried = False


def get() -> "ProModel | None":
    """처음 부를 때 한 번 읽는다. 파일이 없으면 None — 화면은 '프로였다면'을 숨긴다."""
    global _cached, _tried
    if not _tried:
        _cached, _tried = ProModel.load(), True
    return _cached


def verdict(pm: "ProModel", mine: dict[str, int], theirs: dict[str, int], won: bool) -> dict:
    """프로였다면 — 이 밴픽 그대로 프로 기준 승률과 판정, 실제 결과와 갈렸나."""
    wr = pm.winrate(mine, theirs)
    pro_win = wr >= 0.5
    return {"winrate": round(wr * 100, 1), "win": pro_win, "actual": bool(won), "flip": pro_win != bool(won)}


if __name__ == "__main__":
    print(json.dumps(train(), ensure_ascii=False, indent=1))
