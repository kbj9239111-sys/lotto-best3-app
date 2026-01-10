# app.py
# Lotto 6/45: best>=3 확률을 올리기 위한 "B버전"
# - 목적함수: MC로 P_hat(best>=3) 직접 최대화(누수없는 과거 draw 샘플 기반)
# - 구조: 후보 대량 생성 -> 포트폴리오(10게임) SA 최적화
# - 보강: 트리플(3개 조합) 커버 + 게임간 중복 패널티
# - 앙상블: 여러 seed로 포트폴리오 생성 후 MC 점수 최고 1개만 출력
#
# 배포: Streamlit Community Cloud
# 로컬 실행: streamlit run app.py

import json
import math
import random
import itertools
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import streamlit as st

try:
    import requests
except Exception:
    requests = None

DATA_URL = "https://smok95.github.io/lotto/results/all.json"


# ----------------------------
# Utilities
# ----------------------------
def bitmask(game: Tuple[int, ...]) -> int:
    m = 0
    for x in game:
        m |= 1 << (x - 1)
    return m

def popcount(x: int) -> int:
    return int(x.bit_count())

def encode_triple(a: int, b: int, c: int) -> int:
    # 1..45 -> 0..44
    a -= 1; b -= 1; c -= 1
    return a * 45 * 45 + b * 45 + c

def passes_basic(
    game: Tuple[int, ...],
    sum_lo: int = 75,
    sum_hi: int = 200,
    min_hi: int = 1,
    max_bday: int = 5,
    max_consec: int = 3,
) -> bool:
    g = sorted(game)
    s = sum(g)
    if not (sum_lo <= s <= sum_hi):
        return False
    if sum(1 for x in g if x >= 32) < min_hi:
        return False
    if sum(1 for x in g if x <= 31) > max_bday:
        return False
    run = 1
    for i in range(1, 6):
        if g[i] == g[i - 1] + 1:
            run += 1
        else:
            run = 1
        if run > max_consec:
            return False
    return True


# ----------------------------
# Params (B preset: 폰/클라우드에서 무리 없게)
# ----------------------------
@dataclass
class ModelParams:
    window_W: int = 900
    alpha: int = 100
    k_prev_anchor: int = 1
    pool_top: int = 40
    n_candidate_games: int = 1200
    sa_steps: int = 120
    temperature: float = 3.0

    # SA objective weights
    lam_mc: float = 1.60          # MC(best>=3) 비중
    lam_triple: float = 0.55      # 트리플 커버 비중
    lam_num_cover: float = 0.18   # 숫자 커버(보조)
    lam_overlap: float = 1.10     # 게임간 중복 패널티(>=3 강함, =2 약함)

    mc_samples: int = 260         # MC 평가용 과거 draw 샘플 수


@dataclass
class FilterParams:
    sum_lo: int = 75
    sum_hi: int = 200
    min_hi: int = 1
    max_bday: int = 5
    max_consec: int = 3


# ----------------------------
# Data
# ----------------------------
@st.cache_data(show_spinner=False)
def fetch_all_json(url: str = DATA_URL) -> List[dict]:
    if requests is None:
        raise RuntimeError("requests가 없어 원격 데이터를 가져올 수 없습니다.")
    r = requests.get(url, timeout=25)
    r.raise_for_status()
    return r.json()

def load_draws_from_json(all_json: List[dict]) -> Tuple[List[int], List[List[int]]]:
    all_json = sorted(all_json, key=lambda x: x["draw_no"])
    draw_nos = [d["draw_no"] for d in all_json]
    nums = [sorted(d["numbers"]) for d in all_json]  # bonus 제외
    return draw_nos, nums


# ----------------------------
# Rolling window counts
# ----------------------------
def build_counts_window(nums: List[List[int]], W: int) -> Tuple[int, np.ndarray, np.ndarray]:
    window = nums[-W:] if W and len(nums) > W else nums
    Nw = len(window)
    freq = np.zeros(46, dtype=int)
    pair = np.zeros((46, 46), dtype=int)
    for row in window:
        for n in row:
            freq[n] += 1
        for a, b in itertools.combinations(row, 2):
            pair[a, b] += 1
            pair[b, a] += 1
    return Nw, freq, pair


# ----------------------------
# Scoring (log-lift from prev anchors)
# ----------------------------
def score_and_weights(
    freq: np.ndarray,
    pair_counts: np.ndarray,
    Nw: int,
    prev: List[int],
    alpha: int,
    temperature: float,
) -> Tuple[List[int], Dict[int, float], Dict[int, float], np.ndarray]:
    p = freq / max(Nw, 1)
    prev_set = set(prev)
    cand = [c for c in range(1, 46) if c not in prev_set]

    scores: Dict[int, float] = {}
    for c in cand:
        base = p[c] if p[c] > 0 else 1e-12
        s = 0.0
        for a in prev:
            denom = freq[a] + alpha
            num = pair_counts[a, c] + alpha * base
            pc_a = (num / denom) if denom > 0 else base
            if pc_a <= 0:
                pc_a = 1e-12
            s += math.log(pc_a) - math.log(base)
        scores[c] = s

    ranked = sorted(cand, key=lambda x: scores[x], reverse=True)
    mx = max([scores[c] for c in ranked[:40]] or [0.0])
    weights = {c: math.exp((scores[c] - mx) / max(temperature, 1e-6)) for c in ranked}
    return ranked, scores, weights, p


def weighted_sample_without_replacement(
    rng: random.Random,
    items: List[int],
    weights: Dict[int, float],
    k: int,
) -> List[int]:
    items = list(items)
    chosen = []
    for _ in range(k):
        ws = [weights.get(i, 1.0) for i in items]
        total = sum(ws)
        if total <= 0:
            pick = rng.choice(items)
            items.remove(pick)
            chosen.append(pick)
            continue

        r = rng.random() * total
        acc = 0.0
        pick_idx = 0
        for idx, (it, w) in enumerate(zip(items, ws)):
            acc += w
            if acc >= r:
                pick_idx = idx
                break
        chosen.append(items.pop(pick_idx))
    return chosen


def generate_candidate_games(
    prev: List[int],
    ranked: List[int],
    weights: Dict[int, float],
    rng: random.Random,
    params: ModelParams,
    filt: FilterParams,
) -> Tuple[List[Tuple[int, ...]], List[int], List[set]]:
    prev_sorted = sorted(prev)
    pool = [x for x in ranked[: params.pool_top] if x not in prev_sorted]

    games: List[Tuple[int, ...]] = []
    masks: List[int] = []
    triplesets: List[set] = []
    seen = set()

    target = params.n_candidate_games
    attempts = 0

    while len(games) < target and attempts < target * 16:
        attempts += 1

        base: List[int] = []
        if params.k_prev_anchor == 1:
            base = [prev_sorted[rng.randrange(6)]]
        elif params.k_prev_anchor == 2:
            a = prev_sorted[rng.randrange(6)]
            b = prev_sorted[rng.randrange(6)]
            base = [a] if a == b else [a, b]

        need = 6 - len(base)
        candidates = [c for c in pool if c not in base and c not in prev_sorted]
        if len(candidates) < need:
            continue

        pick = weighted_sample_without_replacement(rng, candidates, weights, need)
        g = tuple(sorted(base + pick))
        if len(g) != 6:
            continue

        if not passes_basic(g, filt.sum_lo, filt.sum_hi, filt.min_hi, filt.max_bday, filt.max_consec):
            continue

        m = bitmask(g)
        if m in seen:
            continue
        seen.add(m)

        # triple set (20 triples)
        tset = set()
        for a, b, c in itertools.combinations(g, 3):
            tset.add(encode_triple(a, b, c))

        games.append(g)
        masks.append(m)
        triplesets.append(tset)

    return games, masks, triplesets


def sample_draw_masks(train_nums: List[List[int]], mc_samples: int, rng: random.Random) -> np.ndarray:
    # 최근성 조금 반영하려고: train 구간에서 균등 랜덤 샘플링
    n = len(train_nums)
    if n <= 0:
        return np.zeros((0,), dtype=np.uint64)

    s = min(mc_samples, n)
    idxs = rng.sample(range(n), s)
    masks = np.zeros((s,), dtype=np.uint64)
    for i, idx in enumerate(idxs):
        masks[i] = bitmask(tuple(train_nums[idx]))
    return masks


def precompute_overlap_matrix(game_masks: List[int], draw_masks: np.ndarray) -> np.ndarray:
    # overlaps[i, j] = popcount(game_i & draw_j)
    # size: (#games, #samples)
    g = np.array(game_masks, dtype=np.uint64).reshape(-1, 1)
    d = draw_masks.reshape(1, -1)
    inter = (g & d)
    # vectorized popcount via numpy unpackbits is slow; use python bit_count in loop per row for speed and simplicity
    overlaps = np.zeros((len(game_masks), len(draw_masks)), dtype=np.uint8)
    for i in range(len(game_masks)):
        row = inter[i, :]
        overlaps[i, :] = np.array([int(x).bit_count() for x in row], dtype=np.uint8)
    return overlaps


def portfolio_score_mc(
    selected_idxs: List[int],
    overlaps: np.ndarray,
) -> float:
    # P_hat(best>=3) on sampled draws
    if overlaps.shape[1] == 0:
        return 0.0
    mx = overlaps[selected_idxs, :].max(axis=0)
    return float((mx >= 3).mean())


def portfolio_objective_B(
    selected_idxs: List[int],
    games: List[Tuple[int, ...]],
    masks: List[int],
    triplesets: List[set],
    overlaps: np.ndarray,
    params: ModelParams,
) -> float:
    # 1) MC best>=3
    p_hat = portfolio_score_mc(selected_idxs, overlaps)

    # 2) triple coverage
    t_union = set()
    n_union = set()
    for i in selected_idxs:
        t_union.update(triplesets[i])
        n_union.update(games[i])
    triple_cover = len(t_union) / 200.0  # max=200 (10games*20triples)
    num_cover = len(n_union) / 45.0

    # 3) overlap penalty
    pen = 0.0
    for a in range(len(selected_idxs)):
        for b in range(a + 1, len(selected_idxs)):
            ov = popcount(masks[selected_idxs[a]] & masks[selected_idxs[b]])
            if ov == 2:
                pen += 0.35
            elif ov >= 3:
                pen += (ov - 2) ** 2

    return (
        params.lam_mc * p_hat
        + params.lam_triple * triple_cover
        + params.lam_num_cover * num_cover
        - params.lam_overlap * pen
    )


def select_10_games_sa_B(
    games: List[Tuple[int, ...]],
    masks: List[int],
    triplesets: List[set],
    overlaps: np.ndarray,
    rng: random.Random,
    params: ModelParams,
    k: int = 10,
) -> Tuple[List[Tuple[int, ...]], float]:
    if len(games) <= k:
        return games[:k], portfolio_score_mc(list(range(len(games))), overlaps)

    # start: top games by MC contribution heuristic (mean overlap>=3)
    # 간단히: 각 게임의 ">=3 빈도"를 점수로 삼아 상위 k로 시작
    per_game = (overlaps >= 3).mean(axis=1)
    order = np.argsort(-per_game).tolist()
    current = set(order[:k])

    cur_val = portfolio_objective_B(list(current), games, masks, triplesets, overlaps, params)
    best = set(current)
    best_val = cur_val

    all_idx = set(range(len(games)))
    T0 = 0.35

    for step in range(params.sa_steps):
        T = T0 * (1 - step / max(params.sa_steps, 1))
        out = rng.choice(list(current))
        inn = rng.choice(list(all_idx - current))

        proposal = set(current)
        proposal.remove(out)
        proposal.add(inn)

        val = portfolio_objective_B(list(proposal), games, masks, triplesets, overlaps, params)
        delta = val - cur_val
        if delta > 0 or rng.random() < math.exp(delta / max(T, 1e-9)):
            current = proposal
            cur_val = val
            if val > best_val:
                best_val = val
                best = set(current)

    picked_idxs = sorted(best)
    picked = [games[i] for i in picked_idxs]
    p_hat = portfolio_score_mc(picked_idxs, overlaps)
    return picked, p_hat


def recommend_B(
    all_nums: List[List[int]],
    prev_nums: List[int],
    params: ModelParams,
    filt: FilterParams,
    seed: int,
) -> Tuple[List[Tuple[int, ...]], float]:
    # training window: last W draws from history
    train_nums = all_nums[-params.window_W:] if params.window_W and len(all_nums) > params.window_W else all_nums

    Nw, freq, pair = build_counts_window(train_nums, params.window_W)
    ranked, scores, weights, p_emp = score_and_weights(freq, pair, Nw, prev_nums, params.alpha, params.temperature)

    rng = random.Random(seed)
    games, masks, triplesets = generate_candidate_games(prev_nums, ranked, weights, rng, params, filt)

    # MC sample masks from training window
    draw_masks = sample_draw_masks(train_nums, params.mc_samples, rng)
    overlaps = precompute_overlap_matrix(masks, draw_masks) if len(games) > 0 else np.zeros((0, 0), dtype=np.uint8)

    # if too few candidates, fallback: random fill with filter
    if len(games) < 60:
        rng2 = random.Random(seed + 999)
        # fair-ish random within 1..45 but keep anchor rule and filter
        seen = set()
        ports = []
        attempts = 0
        while len(ports) < 10 and attempts < 20000:
            attempts += 1
            base = []
            if params.k_prev_anchor == 1:
                base = [sorted(prev_nums)[rng2.randrange(6)]]
            need = 6 - len(base)
            cand = [n for n in range(1, 46) if n not in base]
            g = tuple(sorted(base + rng2.sample(cand, need)))
            if not passes_basic(g, filt.sum_lo, filt.sum_hi, filt.min_hi, filt.max_bday, filt.max_consec):
                continue
            m = bitmask(g)
            if m in seen:
                continue
            seen.add(m)
            ports.append(g)
        return ports, 0.0

    picked, p_hat = select_10_games_sa_B(games, masks, triplesets, overlaps, rng, params, k=10)
    return picked, p_hat


# ----------------------------
# Streamlit UI (원버튼)
# ----------------------------
st.set_page_config(page_title="로또 best≥3 B버전 (원버튼)", layout="wide")
st.title("로또 6/45: best≥3 확률 극대화 B버전 (원버튼)")
st.caption("목표: 예측이 아니라 ‘10게임 포트폴리오’로 best≥3(최소 3개 맞춤) 경험확률을 올리는 방향으로 최적화")

# Load data
with st.spinner("당첨 데이터를 불러오는 중..."):
    all_json = fetch_all_json()
draw_nos, all_nums = load_draws_from_json(all_json)

latest_draw = draw_nos[-1]
latest_nums = all_nums[-1]
st.info(f"현재 데이터 최신: **{latest_draw}회** / 당첨번호(보너스 제외): **{latest_nums}**")

# Input (default: latest numbers)
prev_text = st.text_input("지난 회차 6개 숫자(예: 3 11 15 29 35 44)", value=" ".join(map(str, latest_nums)))

def parse_nums(s: str) -> List[int]:
    parts = [p.strip() for p in s.replace(",", " ").split() if p.strip()]
    vals = sorted(set(int(x) for x in parts))
    return vals

try:
    prev_nums = parse_nums(prev_text)
    if len(prev_nums) != 6 or any(n < 1 or n > 45 for n in prev_nums):
        st.error("숫자는 1~45 사이의 서로 다른 6개여야 합니다.")
        st.stop()
except Exception:
    st.error("입력 형식을 확인하세요. 예: 3 11 15 29 35 44")
    st.stop()

# B preset (숨김: 원버튼)
params = ModelParams()
filt = FilterParams()

# Ensemble seeds (자동 경쟁)
ENSEMBLE_SEEDS = [7, 17, 27, 37, 47, 57, 67]

go = st.button("🎯 원버튼 추천 생성", type="primary", use_container_width=True)

if go:
    with st.spinner("포트폴리오 최적화 중... (MC 목적함수 + 트리플 커버 + 앙상블)"):
        best_games = None
        best_p = -1.0
        best_seed = None

        for sd in ENSEMBLE_SEEDS:
            games, p_hat = recommend_B(all_nums, prev_nums, params, filt, seed=sd)
            if p_hat > best_p and len(games) == 10:
                best_p = p_hat
                best_games = games
                best_seed = sd

        if not best_games:
            st.error("추천 생성 실패(후보 부족). 잠시 후 다시 시도하거나 입력/환경을 확인하세요.")
            st.stop()

        df = pd.DataFrame({
            "game": list(range(1, 11)),
            "numbers": [", ".join(map(str, g)) for g in best_games],
            "sum": [sum(g) for g in best_games],
            "hi(32~45)": [sum(1 for x in g if x >= 32) for g in best_games],
            "lo(1~31)": [sum(1 for x in g if x <= 31) for g in best_games],
        })
        st.subheader("추천 10게임")
        st.dataframe(df, use_container_width=True, hide_index=True)

        # Portfolio diagnostics
        masks = [bitmask(g) for g in best_games]
        used_nums = sorted(set(n for g in best_games for n in g))
        t_union = set()
        for g in best_games:
            for a, b, c in itertools.combinations(g, 3):
                t_union.add(encode_triple(a, b, c))

        # overlap pairs
        max_ov = 0
        ov_cnt_2 = 0
        ov_cnt_3p = 0
        for i in range(10):
            for j in range(i + 1, 10):
                ov = popcount(masks[i] & masks[j])
                max_ov = max(max_ov, ov)
                if ov == 2:
                    ov_cnt_2 += 1
                if ov >= 3:
                    ov_cnt_3p += 1

        st.markdown("### 이번 추천의 내부 점수(참고)")
        st.write(f"- 앙상블 선택 seed: **{best_seed}**")
        st.write(f"- MC 추정 P̂(best≥3): **{best_p:.3f}**  (학습창 안 과거 {params.mc_samples}회 샘플 기반)")
        st.write(f"- 유니크 숫자 커버: **{len(used_nums)} / 45**")
        st.write(f"- 유니크 트리플 커버: **{len(t_union)} / 200**")
        st.write(f"- 게임간 최대 겹침: **{max_ov}개**  | (겹침=2 쌍: {ov_cnt_2}, 겹침≥3 쌍: {ov_cnt_3p})")

        # CSV download
        csv = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button("⬇️ CSV 다운로드", data=csv, file_name="lotto_10games_B_version.csv", mime="text/csv")

st.caption("참고: Community Cloud는 일정 시간 사용이 없으면 sleep 모드가 될 수 있어요. 다시 접속하면 자동으로 깨어납니다. :contentReference[oaicite:1]{index=1}")
