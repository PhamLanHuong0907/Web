"""
algo_alns.py
Phương án 3 (Khuyến nghị chính cho Đồ án II):
Adaptive Large Neighborhood Search kết hợp Adaptive Local Search (ALNS + ALS).
  - 5 Toán tử Destroy chuyên biệt cho 3 mục tiêu Z1 (thời tiết/trải nghiệm), Z2 (quãng đường), Z3 (thời gian chờ).
  - 3 Toán tử Repair thông minh (Greedy Delta-F, Regret-2, Weather-First Match).
  - Cơ chế học trọng số thích nghi Roulette-Wheel theo chu kỳ.
  - Tiêu chuẩn chấp nhận Simulated Annealing + Adaptive Local Search tăng cường.
"""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Generator, List, Set, Tuple

from models import ProblemInstance, Solution
from timing_solver import compute_day_f_score, compute_f_score, compute_reference_values, evaluate_routes, solve_day_timing
from spatial_clustering import distance_guided_2opt, is_better_f_z2


def _day_f(instance: ProblemInstance, ds) -> float:
    return compute_day_f_score(instance, ds)


def _roulette_select(weights: List[float], rng: random.Random) -> int:
    total = sum(weights)
    if total <= 0:
        return rng.randrange(len(weights))
    r = rng.random() * total
    acc = 0.0
    for idx, w in enumerate(weights):
        acc += w
        if r <= acc:
            return idx
    return len(weights) - 1


# =============================================================================
# 5 TOÁN TỬ DESTROY CHUYÊN BIỆT CHO (Z1, Z2, Z3)
# =============================================================================
def _destroy_worst_weather_efficiency(
    instance: ProblemInstance, sol: Solution, q: int, rng: random.Random
) -> List[List[int]]:
    """Destroy 1 (nhắm Z1 & thời tiết): Loại bỏ POI có hiệu suất trải nghiệm / độ phù hợp thời tiết kém nhất."""
    routes = copy.deepcopy(sol.routes)
    scored = []
    for k, ds in enumerate(sol.days):
        for v in ds.visits:
            w_eff = v.avg_weather * getattr(v, "avg_condition", 1.0)
            eff = (v.experience / max(1.0, v.duration)) * (0.4 + 0.6 * w_eff)
            # Thêm nhiễu nhỏ kiểu Shaw/Ropke để tránh lặp vô hạn
            noise = rng.uniform(0.85, 1.15)
            scored.append((eff * noise, k, v.poi_id))
    scored.sort(key=lambda x: x[0])
    to_remove = {pid for _, _, pid in scored[:q]}
    return [[pid for pid in r if pid not in to_remove] for r in routes]


def _destroy_worst_distance(
    instance: ProblemInstance, sol: Solution, q: int, rng: random.Random
) -> List[List[int]]:
    """Destroy 2 (nhắm Z2): Loại bỏ POI tạo độ lệch quãng đường (detour) lớn nhất."""
    routes = copy.deepcopy(sol.routes)
    d_mat = instance.dist_matrix
    scored = []
    for k, r in enumerate(routes):
        for idx, pid in enumerate(r):
            prev_n = 0 if idx == 0 else r[idx - 1]
            next_n = 0 if idx == len(r) - 1 else r[idx + 1]
            detour = float(d_mat[prev_n, pid] + d_mat[pid, next_n] - d_mat[prev_n, next_n])
            scored.append((detour * rng.uniform(0.85, 1.15), pid))
    scored.sort(key=lambda x: x[0], reverse=True)
    to_remove = {pid for _, pid in scored[:q]}
    return [[pid for pid in r if pid not in to_remove] for r in routes]


def _destroy_worst_wait(
    instance: ProblemInstance, sol: Solution, q: int, rng: random.Random
) -> List[List[int]]:
    """Destroy 3 (nhắm Z3): Loại bỏ POI gây thời gian chờ lớn nhất hoặc cản trở cửa sổ thời gian."""
    routes = copy.deepcopy(sol.routes)
    scored = []
    for k, ds in enumerate(sol.days):
        for idx, v in enumerate(ds.visits):
            wait_pen = v.wait_time
            if idx + 1 < len(ds.visits):
                wait_pen += 0.5 * ds.visits[idx + 1].wait_time
            scored.append((wait_pen + rng.uniform(0.0, 2.0), v.poi_id))
    scored.sort(key=lambda x: x[0], reverse=True)
    to_remove = {pid for _, pid in scored[:q]}
    return [[pid for pid in r if pid not in to_remove] for r in routes]


def _destroy_shaw_relatedness(
    instance: ProblemInstance, sol: Solution, q: int, rng: random.Random
) -> List[List[int]]:
    """Destroy 4 (Shaw): Loại bỏ cụm POI gần nhau về khoảng cách và khung giờ mở cửa."""
    routes = copy.deepcopy(sol.routes)
    visited = [pid for r in routes for pid in r]
    if not visited:
        return routes
    seed_pid = rng.choice(visited)
    seed_poi = instance.poi_map[seed_pid]
    d_mat = instance.dist_matrix

    scored = []
    for pid in visited:
        poi = instance.poi_map[pid]
        dist_rel = float(d_mat[seed_pid, pid])
        tw_rel = abs(poi.open_time - seed_poi.open_time) / 60.0
        env_rel = 0.0 if poi.environment == seed_poi.environment else 1.5
        scored.append(((dist_rel + tw_rel + env_rel) * rng.uniform(0.85, 1.15), pid))
    scored.sort(key=lambda x: x[0])
    to_remove = {pid for _, pid in scored[:q]}
    return [[pid for pid in r if pid not in to_remove] for r in routes]


def _destroy_random(
    instance: ProblemInstance, sol: Solution, q: int, rng: random.Random
) -> List[List[int]]:
    """Destroy 5: Loại bỏ ngẫu nhiên q POI để tăng đa dạng."""
    routes = copy.deepcopy(sol.routes)
    visited = [pid for r in routes for pid in r]
    if not visited:
        return routes
    to_remove = set(rng.sample(visited, min(q, len(visited))))
    return [[pid for pid in r if pid not in to_remove] for r in routes]


# =============================================================================
# 3 TOÁN TỬ REPAIR THÔNG MINH (CÓ CƠ CHẾ CHỌN LỌC THỜI TIẾT)
# =============================================================================
def _repair_greedy_delta_f(
    instance: ProblemInstance, routes: List[List[int]], unvisited: Set[int], rng: random.Random
) -> List[List[int]]:
    """Repair 1: Chèn tham lam theo độ tăng Delta F lớn nhất."""
    num_days = instance.config.num_days
    day_scheds = [solve_day_timing(instance, k, routes[k], weather_align=False) for k in range(num_days)]

    while unvisited:
        best_key = (1e-7, -1e18)
        best_move = None
        best_ds = None
        for pid in list(unvisited):
            for k in range(num_days):
                base_f = _day_f(instance, day_scheds[k])
                base_z2 = day_scheds[k].z2
                rk = routes[k]
                for pos in range(len(rk) + 1):
                    cand = rk[:pos] + [pid] + rk[pos:]
                    ds = solve_day_timing(instance, k, cand, weather_align=False)
                    if ds.feasible:
                        gain = _day_f(instance, ds) - base_f
                        if gain > 1e-7:
                            cand_key = (round(gain, 6), -(ds.z2 - base_z2))
                            if cand_key > best_key:
                                best_key = cand_key
                                best_move = (k, pos, pid)
                                best_ds = ds
        if best_move is None:
            break
        k, pos, pid = best_move
        routes[k].insert(pos, pid)
        day_scheds[k] = best_ds
        unvisited.remove(pid)
    return routes


def _repair_regret_2(
    instance: ProblemInstance, routes: List[List[int]], unvisited: Set[int], rng: random.Random
) -> List[List[int]]:
    """
    Repair 2 (Regret-2): Ưu tiên chèn POI có khoảng cách giữa vị trí tốt nhất và tốt nhì lớn nhất.
    Đặc biệt hiệu quả với POI có cửa sổ thời gian hẹp hoặc chỉ đẹp trời trong 1 ngày duy nhất.
    """
    num_days = instance.config.num_days
    day_scheds = [solve_day_timing(instance, k, routes[k], weather_align=False) for k in range(num_days)]

    while unvisited:
        best_regret = -1e18
        chosen = None

        for pid in list(unvisited):
            insertions = []
            for k in range(num_days):
                base_f = _day_f(instance, day_scheds[k])
                base_z2 = day_scheds[k].z2
                rk = routes[k]
                for pos in range(len(rk) + 1):
                    cand = rk[:pos] + [pid] + rk[pos:]
                    ds = solve_day_timing(instance, k, cand, weather_align=False)
                    if ds.feasible:
                        gain = _day_f(instance, ds) - base_f
                        if gain > 1e-7:
                            insertions.append((round(gain, 6), -(ds.z2 - base_z2), gain, k, pos, ds))
            if not insertions:
                continue
            insertions.sort(key=lambda x: (x[0], x[1]), reverse=True)
            _, _, best_gain, bk, bpos, bds = insertions[0]
            second_gain = insertions[1][2] if len(insertions) >= 2 else 0.0
            regret = (best_gain - second_gain) + 0.35 * best_gain
            if regret > best_regret:
                best_regret = regret
                chosen = (bk, bpos, pid, bds)

        if chosen is None:
            break
        k, pos, pid, ds = chosen
        routes[k].insert(pos, pid)
        day_scheds[k] = ds
        unvisited.remove(pid)
    return routes


def _repair_weather_first(
    instance: ProblemInstance, routes: List[List[int]], unvisited: Set[int], rng: random.Random
) -> List[List[int]]:
    """
    Repair 3 (Cách A — Weather-First thuần, không hằng số cứng):
      - Sắp xếp toàn bộ POI chưa thăm theo cặp khóa giảm dần (rho_i, P0_i):
        Outdoor (1.0) -> Mixed (rho_mix) -> Indoor (0.0).
      - Với mỗi POI i, thử chèn vào MỌI ngày k ∈ {0..K-1} và MỌI vị trí pos ∈ {0..|R_k|}:
          * Outdoor / Mixed: Score = Delta_F * W_ngang_ik
          * Indoor (W = 1):  Score = Delta_F
      - Chọn (k*, pos*) có Score > 0 lớn nhất.
    """
    num_days = instance.config.num_days
    day_scheds = [solve_day_timing(instance, k, routes[k], weather_align=False) for k in range(num_days)]

    ordered = sorted(
        list(unvisited),
        key=lambda pid: (
            instance.poi_map[pid].rho(instance.config.rho_mix),
            instance.poi_map[pid].base_score,
        ),
        reverse=True,
    )

    for pid in ordered:
        poi = instance.poi_map[pid]
        best_key = (1e-7, -1e18)
        best_move = None
        best_ds = None
        for k in range(num_days):
            base_f = _day_f(instance, day_scheds[k])
            base_z2 = day_scheds[k].z2
            rk = routes[k]
            for pos in range(len(rk) + 1):
                cand = rk[:pos] + [pid] + rk[pos:]
                ds = solve_day_timing(instance, k, cand, weather_align=False)
                if ds.feasible:
                    gain = _day_f(instance, ds) - base_f
                    if gain <= 1e-7:
                        continue
                    v_ins = ds.visits[pos]
                    w_c = v_ins.avg_weather * getattr(v_ins, "avg_condition", 1.0)
                    sc = gain * max(0.05, w_c) if poi.environment != "Indoor" else gain
                    cand_key = (round(sc, 6), -(ds.z2 - base_z2))
                    if cand_key > best_key:
                        best_key = cand_key
                        best_move = (k, pos)
                        best_ds = ds
        if best_move is not None:
            k, pos = best_move
            routes[k].insert(pos, pid)
            day_scheds[k] = best_ds
            unvisited.remove(pid)
    return routes


# =============================================================================
# ADAPTIVE LOCAL SEARCH (TĂNG CƯỜNG CỤC BỘ)
# =============================================================================
def _adaptive_local_search(
    instance: ProblemInstance,
    routes: List[List[int]],
    unvisited: Set[int],
    ls_weights: List[float],
    rng: random.Random,
    deadline: float,
) -> Tuple[List[List[int]], int, bool]:
    """
    Chạy 1 lân cận tìm kiếm cục bộ được chọn thích nghi:
      0: 2-Opt nội ngày (giảm Z2)
      1: Or-Opt nội ngày (giảm Z2 & Z3)
      2: Inter-Day Weather-Swap (đổi POI giữa 2 ngày để tối ưu thời tiết Z1 & gom cụm Z2)
      3: Replace POI chưa thăm (tăng Z1)
    """
    op = _roulette_select(ls_weights, rng)
    num_days = instance.config.num_days
    day_scheds = [solve_day_timing(instance, k, routes[k], weather_align=False) for k in range(num_days)]
    improved = False

    if op == 0:  # Distance-Guided 2-Opt (Project1/engine.py)
        for k in range(num_days):
            if len(routes[k]) < 3 or time.perf_counter() >= deadline:
                continue
            new_r, did_imp = distance_guided_2opt(instance, k, routes[k])
            if did_imp:
                routes[k] = new_r
                day_scheds[k] = solve_day_timing(instance, k, new_r, weather_align=False)
                improved = True

    elif op == 1:  # Or-Opt
        for k in range(num_days):
            r = routes[k]
            m = len(r)
            if m < 2:
                continue
            cur_f = _day_f(instance, day_scheds[k])
            cur_z2 = day_scheds[k].z2
            for i in range(m):
                pid = r[i]
                rem = r[:i] + r[i + 1:]
                for j in range(len(rem) + 1):
                    if j == i:
                        continue
                    cand = rem[:j] + [pid] + rem[j:]
                    ds = solve_day_timing(instance, k, cand, weather_align=False)
                    if ds.feasible and is_better_f_z2(_day_f(instance, ds), ds.z2, cur_f, cur_z2):
                        routes[k] = cand
                        day_scheds[k] = ds
                        cur_f = _day_f(instance, ds)
                        cur_z2 = ds.z2
                        improved = True
                        break
                if time.perf_counter() >= deadline:
                    break

    elif op == 2 and num_days >= 2:  # Inter-day Weather-Swap
        for k1 in range(num_days):
            for k2 in range(k1 + 1, num_days):
                if not routes[k1] or not routes[k2]:
                    continue
                f_pair = _day_f(instance, day_scheds[k1]) + _day_f(instance, day_scheds[k2])
                z2_pair = day_scheds[k1].z2 + day_scheds[k2].z2
                swapped = False
                for i in range(len(routes[k1])):
                    for j in range(len(routes[k2])):
                        c1 = routes[k1][:i] + [routes[k2][j]] + routes[k1][i + 1:]
                        c2 = routes[k2][:j] + [routes[k1][i]] + routes[k2][j + 1:]
                        ds1 = solve_day_timing(instance, k1, c1, weather_align=False)
                        if not ds1.feasible:
                            continue
                        ds2 = solve_day_timing(instance, k2, c2, weather_align=False)
                        if ds2.feasible and is_better_f_z2(
                            _day_f(instance, ds1) + _day_f(instance, ds2),
                            ds1.z2 + ds2.z2,
                            f_pair,
                            z2_pair,
                        ):
                            routes[k1], routes[k2] = c1, c2
                            day_scheds[k1], day_scheds[k2] = ds1, ds2
                            improved = True
                            swapped = True
                            break
                    if swapped or time.perf_counter() >= deadline:
                        break

    elif op == 3 and unvisited:  # Replace
        for k in range(num_days):
            r = routes[k]
            cur_f = _day_f(instance, day_scheds[k])
            cur_z2 = day_scheds[k].z2
            for i in range(len(r)):
                old_pid = r[i]
                for new_pid in list(unvisited):
                    cand = r[:i] + [new_pid] + r[i + 1:]
                    ds = solve_day_timing(instance, k, cand, weather_align=False)
                    if ds.feasible and is_better_f_z2(_day_f(instance, ds), ds.z2, cur_f, cur_z2):
                        routes[k] = cand
                        day_scheds[k] = ds
                        unvisited.remove(new_pid)
                        unvisited.add(old_pid)
                        cur_f = _day_f(instance, ds)
                        cur_z2 = ds.z2
                        improved = True
                        break
                if time.perf_counter() >= deadline:
                    break

    return routes, op, improved


def _estimate_initial_temperature(
    instance: ProblemInstance,
    cur_sol: Solution,
    all_poi_ids: set,
    destroy_ops: list,
    repair_ops: list,
    rng: random.Random,
    p0: float = 0.5,
    m_samples: int = 12,
    deadline: float | None = None,
) -> Tuple[float, str]:
    """
    Tính nhiệt độ khởi đầu T0 theo Ben-Ameur (2004):
      Lấy mẫu tối đa m_samples nghiệm lân cận kém hơn quanh x0, tính độ suy giảm trung bình
      mean(|F(x') - F(x0)|), rồi đặt T0 = -mean_delta / ln(p0) (p0 = 0.5).
      Bất biến hoàn toàn với dấu và độ lớn của F0.
    """
    fallback_t0 = max(1e-4, -0.05 * max(0.1, abs(cur_sol.f_score)) / math.log(p0))
    cfg = instance.config
    n_vis = max(1, cur_sol.visited_count)
    q_min = max(1, int(math.floor(cfg.alns_destroy_min * n_vis)))
    q_max = max(q_min, min(10, int(math.ceil(cfg.alns_destroy_max * n_vis))))

    worse_deltas: List[float] = []
    max_trials = max(m_samples * 2, 16)
    for _ in range(max_trials):
        if len(worse_deltas) >= m_samples:
            break
        if deadline is not None and time.perf_counter() >= deadline:
            break
        d_op = rng.choice(destroy_ops)
        r_op = rng.choice(repair_ops)
        q = rng.randint(q_min, q_max)
        partial = d_op(instance, cur_sol, q, rng)
        unvisited = all_poi_ids - {pid for r in partial for pid in r}
        repaired = r_op(instance, partial, unvisited, rng)
        cand = evaluate_routes(instance, repaired, algo_name="SA_Sample", weather_align=False)
        if cand.feasible and cand.f_score < cur_sol.f_score - 1e-9:
            worse_deltas.append(abs(cand.f_score - cur_sol.f_score))

    if worse_deltas:
        mean_delta = sum(worse_deltas) / len(worse_deltas)
        t0 = max(1e-4, -mean_delta / math.log(p0))
        return t0, f"SA=Ben-Ameur(m={len(worse_deltas)}, ΔF⁻={mean_delta:.4f}), T0={t0:.4f}"
    return fallback_t0, f"SA=Ben-Ameur(fallback), T0={fallback_t0:.4f}"


def solve(instance: ProblemInstance, time_limit: float | None = None) -> Solution:
    """Giải bài toán bằng Phương án 3: ALNS + Adaptive Local Search."""
    t0 = time.perf_counter()
    cfg = instance.config
    compute_reference_values(instance)

    limit = float(time_limit if time_limit is not None else cfg.time_limit_sec)
    deadline = t0 + max(0.3, limit)
    rng = random.Random(cfg.random_seed)

    num_days = cfg.num_days
    all_poi_ids = {p.id for p in instance.pois}

    if not all_poi_ids:
        sol = evaluate_routes(instance, [[] for _ in range(num_days)], algo_name="PA3: ALNS + ALS")
        sol.runtime_sec = time.perf_counter() - t0
        return sol

    # Khởi tạo nghiệm ban đầu trực tiếp bằng Weather-First Repair (Outdoor -> Mixed -> Indoor) + 2-Opt
    init_routes: List[List[int]] = [[] for _ in range(num_days)]
    init_unvisited = set(all_poi_ids)
    _repair_weather_first(instance, init_routes, init_unvisited, rng)
    for k in range(num_days):
        init_routes[k], _ = distance_guided_2opt(instance, k, init_routes[k])
    cur_sol = evaluate_routes(instance, init_routes, algo_name="PA3: ALNS + ALS", weather_align=True)
    best_sol = copy.deepcopy(cur_sol)
    history: List[Tuple[float, float]] = [(time.perf_counter() - t0, best_sol.f_score)]

    # Thiết lập toán tử và trọng số thích nghi
    destroy_ops = [
        _destroy_worst_weather_efficiency,
        _destroy_worst_distance,
        _destroy_worst_wait,
        _destroy_shaw_relatedness,
        _destroy_random,
    ]
    repair_ops = [
        _repair_greedy_delta_f,
        _repair_regret_2,
        _repair_weather_first,
    ]
    w_d = [1.0] * len(destroy_ops)
    s_d = [0.0] * len(destroy_ops)
    u_d = [0] * len(destroy_ops)

    w_r = [1.0] * len(repair_ops)
    s_r = [0.0] * len(repair_ops)
    u_r = [0] * len(repair_ops)

    w_ls = [1.0, 1.0, 1.0, 1.0]
    s_ls = [0.0] * 4
    u_ls = [0] * 4

    sigma1, sigma2, sigma3 = 33.0, 9.0, 3.0
    reaction = max(0.05, min(0.8, cfg.alns_reaction))
    cooling = max(0.95, min(0.9995, cfg.alns_sa_cooling))
    seg_len = 40

    # Nhiệt độ Simulated Annealing ban đầu theo Ben-Ameur (2004)
    sample_deadline = t0 + min(0.20 * max(0.3, limit), 0.5)
    temp, sa_info = _estimate_initial_temperature(
        instance, cur_sol, all_poi_ids, destroy_ops, repair_ops, rng,
        p0=0.5, m_samples=12, deadline=sample_deadline,
    )

    iters = 0
    while time.perf_counter() < deadline:
        iters += 1
        d_idx = _roulette_select(w_d, rng)
        r_idx = _roulette_select(w_r, rng)
        u_d[d_idx] += 1
        u_r[r_idx] += 1

        n_vis = max(1, cur_sol.visited_count)
        q_min = max(1, int(math.floor(cfg.alns_destroy_min * n_vis)))
        q_max = max(q_min, min(10, int(math.ceil(cfg.alns_destroy_max * n_vis))))
        q = rng.randint(q_min, q_max)

        # Pha Destroy + Repair
        partial_routes = destroy_ops[d_idx](instance, cur_sol, q, rng)
        unvisited = all_poi_ids - {pid for r in partial_routes for pid in r}
        repaired_routes = repair_ops[r_idx](instance, partial_routes, unvisited, rng)

        # Pha Adaptive Local Search tăng cường
        if time.perf_counter() < deadline:
            repaired_routes, ls_idx, ls_imp = _adaptive_local_search(
                instance, repaired_routes, unvisited, w_ls, rng, deadline
            )
            u_ls[ls_idx] += 1
            if ls_imp:
                s_ls[ls_idx] += sigma2

        cand_sol = evaluate_routes(instance, repaired_routes, algo_name="PA3: ALNS + ALS", weather_align=True)
        if not cand_sol.feasible:
            temp *= cooling
            continue

        # Pha Acceptance (Simulated Annealing) & Cộng điểm thích nghi
        delta = cand_sol.f_score - cur_sol.f_score
        if is_better_f_z2(cand_sol.f_score, cand_sol.z2, best_sol.f_score, best_sol.z2):
            best_sol = copy.deepcopy(cand_sol)
            cur_sol = cand_sol
            s_d[d_idx] += sigma1
            s_r[r_idx] += sigma1
            history.append((time.perf_counter() - t0, best_sol.f_score))
        elif is_better_f_z2(cand_sol.f_score, cand_sol.z2, cur_sol.f_score, cur_sol.z2):
            cur_sol = cand_sol
            s_d[d_idx] += sigma2
            s_r[r_idx] += sigma2
        elif temp > 1e-9 and rng.random() < math.exp(max(-50.0, delta / temp)):
            cur_sol = cand_sol
            s_d[d_idx] += sigma3
            s_r[r_idx] += sigma3

        temp *= cooling

        # Cập nhật trọng số cuối mỗi chu kỳ
        if iters % seg_len == 0:
            for i in range(len(w_d)):
                if u_d[i] > 0:
                    w_d[i] = max(0.1, (1.0 - reaction) * w_d[i] + reaction * (s_d[i] / u_d[i]))
                s_d[i], u_d[i] = 0.0, 0
            for i in range(len(w_r)):
                if u_r[i] > 0:
                    w_r[i] = max(0.1, (1.0 - reaction) * w_r[i] + reaction * (s_r[i] / u_r[i]))
                s_r[i], u_r[i] = 0.0, 0
            for i in range(len(w_ls)):
                if u_ls[i] > 0:
                    w_ls[i] = max(0.1, (1.0 - reaction) * w_ls[i] + reaction * (s_ls[i] / u_ls[i]))
                s_ls[i], u_ls[i] = 0.0, 0

    best_sol.runtime_sec = time.perf_counter() - t0
    best_sol.history = history
    best_sol.notes = (
        f"ALNS+ALS ({iters} vòng) | Trọng số Destroy: "
        f"[Weather={w_d[0]:.2f}, Dist={w_d[1]:.2f}, Wait={w_d[2]:.2f}, Shaw={w_d[3]:.2f}, Rand={w_d[4]:.2f}]"
    )
    return best_sol


def _fmt_delta(prev: Solution, curr: Solution) -> str:
    """Định dạng chuỗi so sánh đầy đủ các chỉ số trước -> sau mỗi bước."""
    return (
        f"W̄: {prev.avg_weather:.2f}→{curr.avg_weather:.2f} ({curr.avg_weather - prev.avg_weather:+.2f}) | "
        f"Z1: {prev.z1:.1f}→{curr.z1:.1f} ({curr.z1 - prev.z1:+.1f}) | "
        f"Z2: {prev.z2:.1f}→{curr.z2:.1f}km ({curr.z2 - prev.z2:+.1f}) | "
        f"Z3: {prev.z3:.0f}→{curr.z3:.0f}p ({curr.z3 - prev.z3:+.0f}) | "
        f"F: {prev.f_score:.4f}→{curr.f_score:.4f} ({curr.f_score - prev.f_score:+.4f})"
    )


def solve_steps(
    instance: ProblemInstance,
    max_iters: int = 25,
) -> Generator[Tuple[str, str, Solution, Solution], None, None]:
    """
    Generator phát ra từng bước tối ưu của PA3 (ALNS + ALS) để giao diện Tkinter
    trực quan hóa quy trình sắp xếp POI, đổi chỗ, Destroy/Repair và thay đổi các chỉ số.
    Yields: (phase_name, detail_description, current_solution, best_solution).
    """
    cfg = instance.config
    compute_reference_values(instance)
    rng = random.Random(cfg.random_seed)
    num_days = cfg.num_days
    all_poi_ids = {p.id for p in instance.pois}

    empty_sol = evaluate_routes(instance, [[] for _ in range(num_days)], algo_name="PA3: ALNS + ALS")
    best_sol = copy.deepcopy(empty_sol)
    yield (
        "Khởi tạo rỗng",
        f"Bắt đầu với {num_days} ngày trống xuất phát từ '{instance.depot.name}'. "
        f"Tham chiếu: Z1_ref={cfg.z1_ref:.1f}, Z2_ref={cfg.z2_ref:.1f}km, Z3_ref={cfg.z3_ref:.0f}p.",
        empty_sol,
        best_sol,
    )

    if not all_poi_ids:
        return

    # --- Bước 1: Khởi tạo Cách A (Weather-First thuần: Outdoor -> Mixed -> Indoor) ---
    w_routes: List[List[int]] = [[] for _ in range(num_days)]
    ordered_pois = sorted(
        list(all_poi_ids),
        key=lambda pid: (instance.poi_map[pid].rho(cfg.rho_mix), instance.poi_map[pid].base_score),
        reverse=True,
    )
    prev_w_sol = empty_sol
    day_scheds = [solve_day_timing(instance, k, [], weather_align=False) for k in range(num_days)]

    for pid in ordered_pois:
        poi = instance.poi_map[pid]
        best_sc = 1e-7
        best_mv = None
        best_ds = None
        best_gain_val = 0.0
        best_w_val = 1.0
        for k in range(num_days):
            base_f = _day_f(instance, day_scheds[k])
            rk = w_routes[k]
            for pos in range(len(rk) + 1):
                cand = rk[:pos] + [pid] + rk[pos:]
                ds = solve_day_timing(instance, k, cand, weather_align=False)
                if ds.feasible:
                    gain = _day_f(instance, ds) - base_f
                    if gain <= 1e-7:
                        continue
                    v_ins = ds.visits[pos]
                    w_c = v_ins.avg_weather * getattr(v_ins, "avg_condition", 1.0)
                    sc = gain * max(0.05, w_c) if poi.environment != "Indoor" else gain
                    if sc > best_sc:
                        best_sc = sc
                        best_mv = (k, pos)
                        best_ds = ds
                        best_gain_val = gain
                        best_w_val = v_ins.avg_weather
        if best_mv is not None:
            k, pos = best_mv
            w_routes[k].insert(pos, pid)
            day_scheds[k] = best_ds
            cur_w_sol = evaluate_routes(instance, w_routes, algo_name="PA3: ALNS + ALS", weather_align=True)
            if cur_w_sol.feasible and cur_w_sol.f_score > best_sol.f_score:
                best_sol = copy.deepcopy(cur_w_sol)
            sc_formula = f"Score=ΔF·W̄={best_sc:.4f} (W̄_POI={best_w_val:.2f})" if poi.environment != "Indoor" else f"Score=ΔF={best_gain_val:.4f}"
            yield (
                f"Khởi tạo ({poi.environment} — Weather-First)",
                f"Chèn #{pid} '{poi.name}' ({poi.environment}, P0={poi.base_score:.2f}) vào Ngày {k+1} vị trí {pos+1} [{sc_formula}]. "
                f"{_fmt_delta(prev_w_sol, cur_w_sol)}",
                cur_w_sol,
                best_sol,
            )
            prev_w_sol = cur_w_sol

    # Chạy Distance-Guided 2-Opt làm gọn đường thực tế sau khởi tạo
    cur_sol = prev_w_sol
    for k in range(num_days):
        opt_r, did = distance_guided_2opt(instance, k, w_routes[k])
        if did:
            old_str = "→".join(f"#{pid}" for pid in w_routes[k])
            w_routes[k] = opt_r
            new_str = "→".join(f"#{pid}" for pid in opt_r)
            new_sol = evaluate_routes(instance, w_routes, algo_name="PA3: ALNS + ALS", weather_align=True)
            if new_sol.feasible and new_sol.f_score > best_sol.f_score:
                best_sol = copy.deepcopy(new_sol)
            yield (
                f"Khởi tạo — Distance-Guided 2-Opt Ngày {k+1}",
                f"Rút ngắn đường thực tế [{old_str}] → [{new_str}]. {_fmt_delta(cur_sol, new_sol)}",
                new_sol,
                best_sol,
            )
            cur_sol = new_sol

    if cur_sol.f_score > best_sol.f_score:
        best_sol = copy.deepcopy(cur_sol)
    yield (
        "Hoàn tất Khởi tạo",
        f"Nghiệm khởi tạo sẵn sàng cho vòng lặp ALNS + ALS: F={cur_sol.f_score:.4f}, "
        f"Z1={cur_sol.z1:.1f}, Z2={cur_sol.z2:.1f}km, Z3={cur_sol.z3:.0f}p, W̄={cur_sol.avg_weather:.2f}.",
        cur_sol,
        best_sol,
    )

    # --- Bước 2: Vòng lặp ALNS + ALS từng bước ---
    destroy_ops = [
        ("Worst-Weather (nhắm Z1)", _destroy_worst_weather_efficiency),
        ("Worst-Distance (nhắm Z2)", _destroy_worst_distance),
        ("Worst-Wait (nhắm Z3)", _destroy_worst_wait),
        ("Shaw Relatedness (Cụm)", _destroy_shaw_relatedness),
        ("Random Removal", _destroy_random),
    ]
    repair_ops = [
        ("Greedy Delta-F", _repair_greedy_delta_f),
        ("Regret-2 Insertion", _repair_regret_2),
        ("Weather-First Match", _repair_weather_first),
    ]
    ls_names = ["Distance-Guided 2-Opt", "Or-Opt (Dịch vị trí)", "Inter-Day Weather-Swap", "Replace POI"]

    w_d = [1.0] * len(destroy_ops)
    s_d, u_d = [0.0] * len(destroy_ops), [0] * len(destroy_ops)
    w_r = [1.0] * len(repair_ops)
    s_r, u_r = [0.0] * len(repair_ops), [0] * len(repair_ops)
    w_ls = [1.0] * 4
    s_ls, u_ls = [0.0] * 4, [0] * 4

    sigma1, sigma2, sigma3 = 33.0, 9.0, 3.0
    reaction = max(0.05, min(0.8, cfg.alns_reaction))
    cooling = max(0.95, min(0.9995, cfg.alns_sa_cooling))
    temp, _ = _estimate_initial_temperature(
        instance, cur_sol, all_poi_ids, destroy_ops, repair_ops, rng,
        p0=0.5, m_samples=8, deadline=time.perf_counter() + 0.35,
    )

    for it in range(1, max_iters + 1):
        d_idx = _roulette_select(w_d, rng)
        r_idx = _roulette_select(w_r, rng)
        u_d[d_idx] += 1
        u_r[r_idx] += 1

        n_vis = max(1, cur_sol.visited_count)
        q_min = max(1, int(math.floor(cfg.alns_destroy_min * n_vis)))
        q_max = max(q_min, min(8, int(math.ceil(cfg.alns_destroy_max * n_vis))))
        q = rng.randint(q_min, q_max)

        # 2.1 Destroy
        d_name, d_fn = destroy_ops[d_idx]
        before_set = {pid for r in cur_sol.routes for pid in r}
        partial_routes = d_fn(instance, cur_sol, q, rng)
        after_set = {pid for r in partial_routes for pid in r}
        removed_ids = sorted(before_set - after_set)
        rem_names = ", ".join(f"#{pid} {instance.poi_map[pid].name[:18]}" for pid in removed_ids[:4])
        if len(removed_ids) > 4:
            rem_names += f" (+{len(removed_ids) - 4})"
        part_sol = evaluate_routes(instance, partial_routes, algo_name="PA3: ALNS + ALS", weather_align=False)
        yield (
            f"Vòng {it} — Destroy: {d_name}",
            f"Loại bỏ {len(removed_ids)} POI: [{rem_names}]. {_fmt_delta(cur_sol, part_sol)}",
            part_sol,
            best_sol,
        )

        # 2.2 Repair
        r_name, r_fn = repair_ops[r_idx]
        unvisited = all_poi_ids - after_set
        repaired_routes = r_fn(instance, copy.deepcopy(partial_routes), set(unvisited), rng)
        rep_set = {pid for r in repaired_routes for pid in r}
        added_ids = sorted(rep_set - after_set)
        add_names = ", ".join(f"#{pid} {instance.poi_map[pid].name[:18]}" for pid in added_ids[:4])
        if len(added_ids) > 4:
            add_names += f" (+{len(added_ids) - 4})"
        rep_sol = evaluate_routes(instance, repaired_routes, algo_name="PA3: ALNS + ALS", weather_align=True)
        yield (
            f"Vòng {it} — Repair: {r_name}",
            f"Chèn lại {len(added_ids)} POI: [{add_names}]. {_fmt_delta(part_sol, rep_sol)}",
            rep_sol,
            best_sol,
        )

        # 2.3 Adaptive Local Search
        unvis_after = all_poi_ids - rep_set
        ls_routes, ls_idx, ls_imp = _adaptive_local_search(
            instance, copy.deepcopy(repaired_routes), set(unvis_after), w_ls, rng, time.perf_counter() + 1.5
        )
        u_ls[ls_idx] += 1
        cand_sol = evaluate_routes(instance, ls_routes, algo_name="PA3: ALNS + ALS", weather_align=True)
        if ls_imp:
            s_ls[ls_idx] += sigma2
            yield (
                f"Vòng {it} — ALS: {ls_names[ls_idx]}",
                f"Cải thiện cấu trúc tuyến ({ls_names[ls_idx]})! {_fmt_delta(rep_sol, cand_sol)}",
                cand_sol,
                best_sol,
            )

        # 2.4 Acceptance (Simulated Annealing)
        if not cand_sol.feasible:
            temp *= cooling
            continue

        delta = cand_sol.f_score - cur_sol.f_score
        if cand_sol.f_score > best_sol.f_score + 1e-7:
            prev_best = best_sol
            best_sol = copy.deepcopy(cand_sol)
            cur_sol = cand_sol
            s_d[d_idx] += sigma1
            s_r[r_idx] += sigma1
            yield (
                f"Vòng {it} — KỶ LỤC MỚI (+σ1)",
                f"Chấp nhận & cập nhật kỷ lục toàn cục! {_fmt_delta(prev_best, best_sol)}",
                best_sol,
                best_sol,
            )
        elif delta > 1e-7:
            prev_cur = cur_sol
            cur_sol = cand_sol
            s_d[d_idx] += sigma2
            s_r[r_idx] += sigma2
            yield (
                f"Vòng {it} — Chấp nhận cải thiện (+σ2)",
                f"Tốt hơn nghiệm hiện tại (chưa vượt kỷ lục {best_sol.f_score:.4f}). {_fmt_delta(prev_cur, cur_sol)}",
                cur_sol,
                best_sol,
            )
        elif temp > 1e-9 and rng.random() < math.exp(max(-50.0, delta / temp)):
            prev_cur = cur_sol
            cur_sol = cand_sol
            s_d[d_idx] += sigma3
            s_r[r_idx] += sigma3
            yield (
                f"Vòng {it} — Chấp nhận SA (+σ3)",
                f"Chấp nhận bước lùi có kiểm soát (T={temp:.4f}) để thoát cực trị cục bộ. {_fmt_delta(prev_cur, cur_sol)}",
                cur_sol,
                best_sol,
            )
        else:
            yield (
                f"Vòng {it} — Từ chối (giữ nghiệm cũ)",
                f"Nghiệm ứng viên F={cand_sol.f_score:.4f} < F_hiện_tại={cur_sol.f_score:.4f} (Kỷ lục={best_sol.f_score:.4f}).",
                cur_sol,
                best_sol,
            )

        temp *= cooling
        if it % 10 == 0:
            for i in range(len(w_d)):
                if u_d[i] > 0:
                    w_d[i] = max(0.1, (1.0 - reaction) * w_d[i] + reaction * (s_d[i] / u_d[i]))
                s_d[i], u_d[i] = 0.0, 0
            for i in range(len(w_r)):
                if u_r[i] > 0:
                    w_r[i] = max(0.1, (1.0 - reaction) * w_r[i] + reaction * (s_r[i] / u_r[i]))
                s_r[i], u_r[i] = 0.0, 0

    yield (
        "HOÀN THÀNH (PA3)",
        f"Kết thúc {max_iters} vòng mô phỏng ALNS + ALS! Kỷ lục cuối: "
        f"F={best_sol.f_score:.4f} | Z1={best_sol.z1:.1f} | Z2={best_sol.z2:.1f}km | "
        f"Z3={best_sol.z3:.0f}p | W̄={best_sol.avg_weather:.2f} | {best_sol.visited_count} POI.",
        best_sol,
        best_sol,
    )
