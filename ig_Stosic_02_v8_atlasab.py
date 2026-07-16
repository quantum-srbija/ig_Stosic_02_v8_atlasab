from __future__ import annotations

# IG = Information Geometry (informaciona geometrija) 

"""
inspiration / upgrade  <--->  inspiracija / nadogradnja


Dragan Stošić / dva rada LUCES / ESP32 osvetljenje: 

1. Empirijska IG: Fisher metric, Multi-Chart (kad signal padne prelaz chartova), Christoffel / Levi-Civita, Histerezis.
https://zenodo.org/records/20094759
(DOI 10.5281/zenodo.20094759) — Fisher, chartovi, Christoffel, histerezis.

2. Ceo experimentalni sloj (paper + data + PVS) — ovo je „journal-ready“ paket. 
isti Manifold + mikro-ekscitacija + Fisher-preconditioned kontrola (A/B −25% jitter) + PVS dokazi + senzorski CSV.
https://zenodo.org/records/20389804
(novija PDF verzija: https://zenodo.org/records/20393695)
Naslov: Excitation-Dependent Observability Geometry…
Sadrži: paper 15 str, 6 CSV (boot…), serial logovi, PVS dokazi, A/B Boot 291 (GEO −25% jitter).
"""


"""
Fisher metrika na porodici raspodela nad istorijom (npr. frekvencije / uslovne raspodele)
multi-chart kad „observabilnost“ padne (npr. drugačiji režim / era)
natural gradient (Fisher precondition) ako nešto optimizujem 
histerezis putanja kroz vreme
mikro-ekscitacija (loto ne možeš da „probudiš“ kao lampu); PVS dokazi.
"""



"""
atlas A/B — eksplicitno poređenje U1 vs U2 skorova u istom koraku (kao Boot 291)

U1 vs U2 snaga → oba next + pobednik.

U1: par-uslovni Fisher skor (p_pair − p_glob)·√g
U2: overdue Fisher skor
A/B:
  - izračunaj oba skor-vektora
  - izaberi chart sa većim L2 excess-a (jači signal)
  - štampa oba next-kandidata + pobednika

Ban last. CSV ceo, seed=39.
"""



import csv
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
MIN_PAIR = 20
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4650_k56.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def global_p(draws: np.ndarray) -> np.ndarray:
    cnt = Counter(draws.reshape(-1).tolist())
    n_slots = len(draws) * FRONT_SELECT
    return np.array([cnt.get(i, 0) / n_slots for i in range(1, FRONT_N + 1)], dtype=float)


def pair_transition_tables(draws: np.ndarray) -> tuple[dict, dict]:
    present = np.zeros((len(draws), FRONT_N), dtype=np.uint8)
    for i, d in enumerate(draws):
        for x in d.tolist():
            present[i, int(x) - 1] = 1
    pair_count: dict[tuple[int, int], int] = {}
    pair_next: dict[tuple[int, int], np.ndarray] = {}
    for t in range(len(draws) - 1):
        xs = np.where(present[t] == 1)[0]
        ys = np.where(present[t + 1] == 1)[0]
        for a, b in combinations(xs.tolist(), 2):
            key = (a, b) if a < b else (b, a)
            pair_count[key] = pair_count.get(key, 0) + 1
            if key not in pair_next:
                pair_next[key] = np.zeros(FRONT_N, dtype=np.float64)
            for yi in ys:
                pair_next[key][yi] += 1.0
    return pair_count, pair_next


def conditional_from_last_pairs(
    last: np.ndarray,
    pair_count: dict,
    pair_next: dict,
    min_pair: int = MIN_PAIR,
) -> np.ndarray:
    carriers = sorted(int(x) - 1 for x in last.tolist())
    masses = []
    for a, b in combinations(carriers, 2):
        key = (a, b)
        c = pair_count.get(key, 0)
        if c < min_pair:
            continue
        masses.append(pair_next[key] / float(c))
    if not masses:
        for a, b in combinations(carriers, 2):
            key = (a, b)
            c = pair_count.get(key, 0)
            if c <= 0:
                continue
            masses.append(pair_next[key] / float(c))
    if not masses:
        mass = np.ones(FRONT_N, dtype=np.float64)
    else:
        mass = np.mean(np.stack(masses, axis=0), axis=0)
    mass = mass + 1e-6
    return mass / mass.sum()


def overdue_simplex(draws: np.ndarray) -> np.ndarray:
    present = np.zeros((len(draws), FRONT_N), dtype=np.float64)
    for i, d in enumerate(draws):
        for x in d.tolist():
            present[i, int(x) - 1] = 1.0
    t_end = len(draws) - 1
    mass = np.zeros(FRONT_N, dtype=np.float64)
    for n in range(FRONT_N):
        idx = np.where(present[:, n] == 1.0)[0]
        mean_g = float(np.diff(idx).mean()) if len(idx) >= 2 else float(len(draws))
        last_i = int(idx[-1]) if len(idx) else -1
        cur = t_end - last_i if last_i >= 0 else len(draws)
        mass[n] = (cur / mean_g) if mean_g > 0 else 0.0
    mass = mass + 1e-6
    return mass / mass.sum()


def fisher_score_vec(p_chart: np.ndarray, p_glob: np.ndarray) -> np.ndarray:
    g = 1.0 / np.clip(p_chart, 1e-18, None)
    return (p_chart - p_glob) * np.sqrt(g)


def scores_dict(vec: np.ndarray, ban: set[int]) -> dict[int, float]:
    out = {}
    for i in range(FRONT_N):
        n = i + 1
        out[n] = -1e18 if n in ban else float(vec[i])
    return out


def _combo_fit(
    combo: list[int],
    score: dict[int, float],
    target_sum: float,
    pos_means: list[float],
    target_odd: float,
    ban: set[int],
) -> float:
    nums = sorted(combo)
    if any(x in ban for x in nums):
        return -1e18
    s = sum(score[x] for x in nums)
    s -= 0.08 * abs(sum(nums) - target_sum)
    s -= 0.04 * sum(abs(nums[i] - pos_means[i]) for i in range(FRONT_SELECT))
    odd = sum(1 for x in nums if x % 2)
    s -= 0.3 * abs(odd - target_odd)
    return s


def predict_next(draws: np.ndarray, score: dict[int, float], ban: set[int]) -> list[int]:
    ranked = sorted((n for n in score if n not in ban), key=lambda n: (-score[n], n))
    target_sum = float(draws.sum(axis=1).mean())
    pos_means = [float(draws[:, i].mean()) for i in range(FRONT_SELECT)]
    target_odd = float(np.mean([sum(1 for x in d if x % 2) for d in draws]))

    candidates = [sorted(ranked[:FRONT_SELECT])]
    for start in range(0, min(20, len(ranked) - FRONT_SELECT + 1)):
        candidates.append(sorted(ranked[start : start + FRONT_SELECT]))

    best, best_fit = None, -1e18
    for base in candidates:
        fit = _combo_fit(base, score, target_sum, pos_means, target_odd, ban)
        if fit > best_fit:
            best_fit, best = fit, list(base)
        for i in range(FRONT_SELECT):
            for repl in ranked[:30]:
                cand = sorted(set(base[:i] + base[i + 1 :] + [repl]))
                if len(cand) != FRONT_SELECT:
                    continue
                fit = _combo_fit(cand, score, target_sum, pos_means, target_odd, ban)
                if fit > best_fit:
                    best_fit, best = fit, cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def run_ig_02_v8(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    last = draws[-1]
    ban = set(int(x) for x in last.tolist())
    p_glob = global_p(draws)
    pair_count, pair_next = pair_transition_tables(draws)

    p_u1 = conditional_from_last_pairs(last, pair_count, pair_next)
    p_u2 = overdue_simplex(draws)
    s_u1 = fisher_score_vec(p_u1, p_glob)
    s_u2 = fisher_score_vec(p_u2, p_glob)

    # signal strength = L2 of positive part (ban ignored in strength)
    mask = np.ones(FRONT_N, dtype=bool)
    for x in ban:
        mask[x - 1] = False
    strength_u1 = float(np.linalg.norm(np.clip(s_u1[mask], 0, None)))
    strength_u2 = float(np.linalg.norm(np.clip(s_u2[mask], 0, None)))

    winner = "U1_pair" if strength_u1 >= strength_u2 else "U2_overdue"
    score_u1 = scores_dict(s_u1, ban)
    score_u2 = scores_dict(s_u2, ban)
    next_u1 = predict_next(draws, score_u1, ban)
    next_u2 = predict_next(draws, score_u2, ban)
    next_win = next_u1 if winner == "U1_pair" else next_u2

    print(f"CSV: {csv_path.name}")
    print(f"Kola: {len(draws)} | seed={SEED} | ig_02_v8 atlas A/B")
    print(f"last: {last.tolist()}")
    print()

    print("=== A/B U1 vs U2 ===")
    print(
        {
            "strength_U1": round(strength_u1, 6),
            "strength_U2": round(strength_u2, 6),
            "winner": winner,
            "delta_U1-U2": round(strength_u1 - strength_u2, 6),
        }
    )
    print()

    print("=== next U1 (pair) ===")
    print(next_u1)
    print("=== next U2 (overdue) ===")
    print(next_u2)
    print()
    print("=== next (ig_02_v8 pobednik) ===")
    print("next:", next_win)
    print("overlap last:", sorted(set(next_win) & ban))


if __name__ == "__main__":
    run_ig_02_v8()



"""
CSV: loto7_4650_k56.csv
Kola: 4650 | seed=39 | ig_02_v8 atlas A/B
last: [4, 5, 6, 11, 12, 18, 28]

=== A/B U1 vs U2 ===
{'strength_U1': 0.036373, 'strength_U2': 0.49714, 'winner': 'U2_overdue', 'delta_U1-U2': -0.460768}

=== next U1 (pair) ===
[9, 10, 16, 19, 25, 29, 32]
=== next U2 (overdue) ===
[2, 9, 14, 19, 25, 33, 36]

=== next (ig_02_v8 pobednik) ===
next: [2, 9, 14, 19, 25, 33, 36]
overlap last: []
"""
