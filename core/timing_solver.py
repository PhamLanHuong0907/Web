"""
timing_solver.py
Bộ giải bài toán con tối ưu thời điểm tham quan (t_ik), thời lượng lưu trú (d_ik),
triệt tiêu thời gian chờ (l_ik) và căn chỉnh khung giờ thời tiết tốt nhất cho từng ngày.
Đồng thời cung cấp hàm đánh giá lời giải và tính giá trị tham chiếu Z1_ref, Z2_ref, Z3_ref.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from models import (
    DaySchedule,
    ProblemInstance,
    ScheduledVisit,
    Solution,
)


def compute_f_score(instance: ProblemInstance, z1: float, z2: float, z3: float) -> float:
    """Tính hàm mục tiêu tổng hợp F theo phương trình (41)/(70)."""
    cfg = instance.config
    l1, l2, l3 = cfg.normalized_lambdas()
    z1_ref = max(1e-6, cfg.z1_ref)
    z2_ref = max(1e-6, cfg.z2_ref)
    z3_ref = max(1e-6, cfg.z3_ref)
    return l1 * (z1 / z1_ref) - l2 * (z2 / z2_ref) - l3 * (z3 / z3_ref)


def compute_condition_bonus(instance: ProblemInstance, visits: List[ScheduledVisit], gamma_c: float = 0.50) -> float:
    """
    Thành phần điều chỉnh cộng tính theo dạng thời tiết C_{ik} ∈ [0, 1] (nắng đẹp 1.00 > u ám 0.90 > mưa nhẹ 0.78):
      Delta_F_cond = lambda_1 * gamma_c * sum(V_ik * (C_ik - 1.0)) / Z1_ref
    - Giữ nguyên hoàn toàn Z1 và W_{ik} theo công thức gốc, đồng thời đảm bảo tính cộng tính theo ngày:
      sum_k F_day(R_k) == F(x).
    - Khi trời quang/Indoor (C = 1.0) thì Delta_F_cond = 0; khi Outdoor rơi vào mưa nhẹ/u ám (C < 1.0)
      thì bị trừ điểm nhẹ tương ứng để PA3/PA5 chủ động ưu tiên khung giờ & ngày nắng đẹp.
    """
    if not visits:
        return 0.0
    cfg = instance.config
    l1, _, _ = cfg.normalized_lambdas()
    z1_ref = max(1e-6, cfg.z1_ref)
    cond_diff = sum(v.experience * (getattr(v, "avg_condition", 1.0) - 1.0) for v in visits)
    return l1 * gamma_c * (cond_diff / z1_ref)


def compute_day_f_score(instance: ProblemInstance, ds: DaySchedule) -> float:
    """Hàm mục tiêu của 1 ngày có xét đồng thời (Z1, Z2, Z3) và dạng thời tiết C_{ik}."""
    return compute_f_score(instance, ds.z1, ds.z2, ds.z3) + compute_condition_bonus(instance, ds.visits)


def _compute_max_shift(
    instance: ProblemInstance,
    route_ids: List[int],
    starts: List[float],
    durations: List[float],
    waits: List[float],
    t_end: float,
) -> List[float]:
    """
    Tính MaxShift[j]: độ dịch chuyển sang phải tối đa cho phép tại điểm rời r_j = starts[j] + durations[j]
    mà không vi phạm cửa sổ thời gian của các POI sau và thời điểm quay về depot T_k^e.
    """
    m = len(route_ids)
    max_shift = [0.0] * m
    if m == 0:
        return max_shift

    strict = instance.config.strict_close
    t_mat = instance.time_matrix

    # Tại POI cuối cùng m-1: chỉ bị chặn bởi thời điểm quay về depot 0
    last_id = route_ids[m - 1]
    rem_depot = t_end - (starts[m - 1] + durations[m - 1] + float(t_mat[last_id, 0]))
    max_shift[m - 1] = max(0.0, rem_depot)

    # Lan truyền ngược từ cuối về đầu
    for j in range(m - 2, -1, -1):
        nxt_id = route_ids[j + 1]
        nxt_poi = instance.poi_map[nxt_id]
        # Ràng buộc cửa sổ thời gian của POI j+1
        if strict:
            tw_slack_nxt = nxt_poi.close_time - (starts[j + 1] + durations[j + 1])
        else:
            tw_slack_nxt = nxt_poi.close_time - starts[j + 1]
        # Nếu POI j+1 đang có thời gian chờ waits[j+1], việc đẩy j muộn hơn sẽ hấp thụ waits[j+1] trước
        allow_nxt_start_shift = min(max(0.0, tw_slack_nxt), max_shift[j + 1])
        max_shift[j] = max(0.0, waits[j + 1] + allow_nxt_start_shift)

    return max_shift


def _forward_simulate(
    instance: ProblemInstance,
    day_idx: int,
    route_ids: List[int],
    durations: List[float],
    depart_time: float,
    start_node: int = 0,
    first_leg_time: Optional[Dict[int, float]] = None,
) -> Optional[Tuple[List[float], List[float], List[float], float]]:
    """
    Mô phỏng tiến theo thứ tự route_ids với thời lượng durations và giờ xuất phát depart_time.
    Hỗ trợ first_leg_time (thời gian di chuyển từ vị trí GPS thực tế tới POI đầu tiên của hậu tố).
    Trả về (arrivals, waits, starts, return_depot_time) nếu khả thi, ngược lại trả về None.
    """
    m = len(route_ids)
    cfg = instance.config
    t_end = cfg.day_end_min
    t_mat = instance.time_matrix
    strict = cfg.strict_close

    arrivals = [0.0] * m
    waits = [0.0] * m
    starts = [0.0] * m

    cur_node = start_node
    cur_time = depart_time

    for idx, pid in enumerate(route_ids):
        poi = instance.poi_map[pid]
        if idx == 0 and first_leg_time is not None and pid in first_leg_time:
            travel_t = float(first_leg_time[pid])
        else:
            travel_t = float(t_mat[cur_node, pid])
        arr = cur_time + travel_t
        start = max(arr, poi.open_time)
        wait = start - arr
        dur = durations[idx]

        # Kiểm tra cửa sổ thời gian (53) hoặc (56)
        if strict:
            if start + dur > poi.close_time + 1e-6:
                return None
        else:
            if start > poi.close_time + 1e-6:
                return None

        arrivals[idx] = arr
        waits[idx] = wait
        starts[idx] = start
        cur_time = start + dur
        cur_node = pid

    ret_time = cur_time + float(t_mat[cur_node, 0])
    if ret_time > t_end + 1e-6:
        return None

    return arrivals, waits, starts, ret_time


def solve_day_timing(
    instance: ProblemInstance,
    day_idx: int,
    route_ids: List[int],
    fixed_visits: Optional[List[ScheduledVisit]] = None,
    resume_node: int = 0,
    resume_time: Optional[float] = None,
    weather_align: bool = True,
    first_leg_time: Optional[Dict[int, float]] = None,
    first_leg_dist: Optional[Dict[int, float]] = None,
) -> DaySchedule:
    """
    Giải bài toán con tối ưu thời điểm tham quan (t_ik), thời lượng (d_ik) và thời gian chờ (l_ik)
    cho 1 ngày k với thứ tự route_ids đã cố định.
    Hỗ trợ fixed_visits (khóa tiền tố đã tham quan) cho Phương án 5 (Dynamic ALS).
    """
    cfg = instance.config
    day_date = cfg.trip_dates()[day_idx]
    t_start = cfg.day_start_min if resume_time is None else resume_time
    t_end = cfg.day_end_min
    fixed_visits = fixed_visits or []

    # Nếu không còn POI mới nào
    if not route_ids:
        if not fixed_visits:
            return DaySchedule(
                day_idx=day_idx,
                day_date=day_date,
                depart_depot_time=t_start,
                return_depot_time=t_start,
                visits=[],
                feasible=True,
            )
        # Chỉ có phần tiền tố đã khóa -> quay về depot
        last_v = fixed_visits[-1]
        ret_dist = float(instance.dist_matrix[last_v.poi_id, 0])
        ret_time_dur = float(instance.time_matrix[last_v.poi_id, 0])
        ret_t = last_v.depart_time + ret_time_dur
        z1 = sum(v.experience for v in fixed_visits)
        z2 = sum(v.travel_dist_from_prev for v in fixed_visits) + ret_dist
        z3 = sum(v.wait_time for v in fixed_visits)
        t_vis = sum(v.duration for v in fixed_visits)
        t_trv = sum(v.travel_time_from_prev for v in fixed_visits) + ret_time_dur
        return DaySchedule(
            day_idx=day_idx,
            day_date=day_date,
            depart_depot_time=fixed_visits[0].arrival_time - fixed_visits[0].travel_time_from_prev,
            return_depot_time=ret_t,
            visits=list(fixed_visits),
            return_dist=ret_dist,
            return_time=ret_time_dur,
            z1=z1,
            z2=z2,
            z3=z3,
            total_visit_time=t_vis,
            total_travel_time=t_trv,
            feasible=(ret_t <= t_end + 1e-6),
        )

    m = len(route_ids)
    durations = [instance.poi_map[pid].min_duration for pid in route_ids]

    # Bước 1: Kiểm tra khả thi với thời lượng tối thiểu D_i^min
    depart_time = t_start
    sim = _forward_simulate(
        instance, day_idx, route_ids, durations, depart_time,
        start_node=resume_node, first_leg_time=first_leg_time,
    )
    if sim is None:
        return DaySchedule(
            day_idx=day_idx,
            day_date=day_date,
            depart_depot_time=t_start,
            return_depot_time=t_end + 1.0,
            visits=[],
            feasible=False,
        )

    arrivals, waits, starts, ret_time = sim

    # Bước 2: Lùi giờ xuất phát khỏi depot (nếu cho phép và không đang khóa tiền tố)
    # Giúp xóa thời gian chờ ở POI đầu tiên (waits[0]) và đón khung giờ thời tiết tốt hơn
    if cfg.allow_delayed_start and not fixed_visits and first_leg_time is None:
        if waits[0] > 1e-6:
            # Lùi depart_time đúng bằng waits[0] -> không ảnh hưởng lịch các POI sau mà giảm thẳng Z3!
            cand_dep = depart_time + waits[0]
            sim2 = _forward_simulate(
                instance, day_idx, route_ids, durations, cand_dep,
                start_node=resume_node, first_leg_time=first_leg_time,
            )
            if sim2 is not None:
                depart_time = cand_dep
                arrivals, waits, starts, ret_time = sim2

    # Bước 3: Wait-Absorption Pass (Hấp thụ thời gian chờ nội tuyến bằng cách tăng d_ik của POI trước)
    # Vừa TĂNG Z1, vừa GIẢM Z3 mà KHÔNG TĂNG Z2!
    wm = instance.weather_model
    for j in range(1, m):
        if waits[j] <= 1e-6:
            continue
        rem_wait = waits[j]
        # Tìm các POI trước j (0..j-1) có thể tăng thời lượng mà không đẩy j vượt quá starts[j]
        # Ưu tiên POI có lợi nhuận biên P_i^0 * W_{i,t} cao nhất
        candidates = []
        for p in range(j):
            pid = route_ids[p]
            poi = instance.poi_map[pid]
            if durations[p] < poi.max_duration - 1e-6:
                rate = poi.base_score * wm.point_w(pid, day_idx, starts[p] + durations[p])
                candidates.append((rate, p))
        candidates.sort(reverse=True)

        for _, p in candidates:
            if rem_wait <= 1e-6:
                break
            pid = route_ids[p]
            poi = instance.poi_map[pid]
            max_add_dur = poi.max_duration - durations[p]
            if cfg.strict_close:
                max_add_dur = min(max_add_dur, poi.close_time - (starts[p] + durations[p]))
            # Kiểm tra các POI trung gian giữa p+1 .. j-1 có bị vi phạm cửa sổ thời gian không
            max_shift_mid = rem_wait
            for mid in range(p + 1, j):
                mid_poi = instance.poi_map[route_ids[mid]]
                if cfg.strict_close:
                    mid_slack = mid_poi.close_time - (starts[mid] + durations[mid])
                else:
                    mid_slack = mid_poi.close_time - starts[mid]
                max_shift_mid = min(max_shift_mid, max(0.0, mid_slack))
            add_d = min(rem_wait, max_add_dur, max_shift_mid)
            if add_d > 1e-6:
                durations[p] += add_d
                sim_new = _forward_simulate(
                    instance, day_idx, route_ids, durations, depart_time,
                    start_node=resume_node, first_leg_time=first_leg_time,
                )
                if sim_new is not None:
                    arrivals, waits, starts, ret_time = sim_new
                    rem_wait = waits[j]
                else:
                    durations[p] -= add_d

    # Bước 4: Weather-Weighted Slack Allocation (Tối đa hóa Z1 bằng cách phân bổ thời gian dư)
    # Khi weather_align=False (đang tìm kiếm nhanh): dùng bước 30p (tăng tốc 8-10x cho ILS/ALNS/NSGA-II)
    # Khi weather_align=True (đánh giá tinh cuối cùng): dùng bước mịn 10p để bám sát biến thiên W_{i,t}
    step = max(10.0, min(15.0, cfg.dt)) if weather_align else 30.0
    max_iters = 60 if weather_align else 24
    for _ in range(max_iters):
        max_shifts = _compute_max_shift(instance, route_ids, starts, durations, waits, t_end)
        best_p = -1
        best_add = 0.0
        best_rate = 0.0

        for p in range(m):
            if max_shifts[p] <= 1e-6:
                continue
            pid = route_ids[p]
            poi = instance.poi_map[pid]
            cap = poi.max_duration - durations[p]
            if cfg.strict_close:
                cap = min(cap, poi.close_time - (starts[p] + durations[p]))
            add_d = min(step, cap, max_shifts[p])
            if add_d <= 1e-6:
                continue
            marginal_v = wm.experience_value(poi, day_idx, starts[p] + durations[p], add_d)
            c_seg = wm.avg_cond(pid, day_idx, starts[p] + durations[p], add_d)
            rate = (marginal_v * (0.5 + 0.5 * c_seg)) / add_d
            if rate > best_rate + 1e-9:
                best_rate = rate
                best_p = p
                best_add = add_d

        if best_p == -1 or best_rate <= 1e-9:
            break

        durations[best_p] += best_add
        sim_new = _forward_simulate(
            instance, day_idx, route_ids, durations, depart_time,
            start_node=resume_node, first_leg_time=first_leg_time,
        )
        if sim_new is None:
            durations[best_p] -= best_add
            break
        arrivals, waits, starts, ret_time = sim_new

    # Bước 5: Weather-Optimal Shift Alignment (Cơ chế chọn lọc dịch chuyển toàn tuyến đón thời tiết tốt nhất)
    # Nếu cho phép lùi giờ xuất phát (chưa khóa tiền tố) và còn slack ở cuối ngày,
    # thử dịch depart_time theo lưới để tối đa hóa tổng F (đặc biệt giúp POI Outdoor né khung mưa!)
    if weather_align and cfg.allow_delayed_start and not fixed_visits and first_leg_time is None:
        max_shifts = _compute_max_shift(instance, route_ids, starts, durations, waits, t_end)
        # Giới hạn dịch toàn tuyến sao cho mọi POI vẫn trong cửa sổ thời gian
        route_shift_cap = max_shifts[0]
        for p in range(m):
            poi = instance.poi_map[route_ids[p]]
            if cfg.strict_close:
                s_p = poi.close_time - (starts[p] + durations[p])
            else:
                s_p = poi.close_time - starts[p]
            route_shift_cap = min(route_shift_cap, max(0.0, s_p))

        if route_shift_cap >= cfg.dt:
            best_dep = depart_time
            best_sim = (arrivals, waits, starts, ret_time)

            def eval_day_f(st_list, w_list):
                z1_d = 0.0
                cond_diff = 0.0
                for idx in range(m):
                    v_exp = wm.experience_value(instance.poi_map[route_ids[idx]], day_idx, st_list[idx], durations[idx])
                    c_avg = wm.avg_cond(route_ids[idx], day_idx, st_list[idx], durations[idx])
                    z1_d += v_exp
                    cond_diff += v_exp * (c_avg - 1.0)
                z3_d = sum(w_list)
                l1, _, _ = cfg.normalized_lambdas()
                z1_ref = max(1e-6, cfg.z1_ref)
                return compute_f_score(instance, z1_d, 0.0, z3_d) + l1 * 0.50 * (cond_diff / z1_ref)

            best_f = eval_day_f(starts, waits)
            shift_step = max(15.0, cfg.dt)
            s_try = shift_step
            while s_try <= route_shift_cap + 1e-6:
                cand_dep = depart_time + min(s_try, route_shift_cap)
                sim_try = _forward_simulate(instance, day_idx, route_ids, durations, cand_dep, start_node=resume_node)
                if sim_try is not None:
                    f_try = eval_day_f(sim_try[2], sim_try[1])
                    if f_try > best_f + 1e-7:
                        best_f = f_try
                        best_dep = cand_dep
                        best_sim = sim_try
                s_try += shift_step

            depart_time = best_dep
            arrivals, waits, starts, ret_time = best_sim

    # Bước 6: Đóng gói DaySchedule
    visits: List[ScheduledVisit] = list(fixed_visits)
    d_mat = instance.dist_matrix
    t_mat = instance.time_matrix

    prev_node = resume_node
    for idx, pid in enumerate(route_ids):
        poi = instance.poi_map[pid]
        if idx == 0 and first_leg_dist is not None and pid in first_leg_dist:
            dist_leg = float(first_leg_dist[pid])
        else:
            dist_leg = float(d_mat[prev_node, pid])
        if idx == 0 and first_leg_time is not None and pid in first_leg_time:
            time_leg = float(first_leg_time[pid])
        else:
            time_leg = float(t_mat[prev_node, pid])
        avg_w = wm.avg_w(pid, day_idx, starts[idx], durations[idx])
        avg_c = wm.avg_cond(pid, day_idx, starts[idx], durations[idx])
        cond_lbl = wm.condition_label_at(pid, day_idx, starts[idx] + 0.5 * durations[idx])
        exp_val = wm.experience_value(poi, day_idx, starts[idx], durations[idx])
        visits.append(ScheduledVisit(
            poi_id=pid,
            poi_name=poi.name,
            environment=poi.environment,
            arrival_time=arrivals[idx],
            wait_time=waits[idx],
            start_time=starts[idx],
            duration=durations[idx],
            depart_time=starts[idx] + durations[idx],
            avg_weather=avg_w,
            experience=exp_val,
            travel_dist_from_prev=dist_leg,
            travel_time_from_prev=time_leg,
            avg_condition=avg_c,
            condition_label=cond_lbl,
        ))
        prev_node = pid

    ret_dist = float(d_mat[prev_node, 0])
    ret_time_dur = float(t_mat[prev_node, 0])

    z1 = sum(v.experience for v in visits)
    z2 = sum(v.travel_dist_from_prev for v in visits) + ret_dist
    z3 = sum(v.wait_time for v in visits)
    total_visit_t = sum(v.duration for v in visits)
    total_travel_t = sum(v.travel_time_from_prev for v in visits) + ret_time_dur

    first_dep = (
        fixed_visits[0].arrival_time - fixed_visits[0].travel_time_from_prev
        if fixed_visits
        else depart_time
    )

    return DaySchedule(
        day_idx=day_idx,
        day_date=day_date,
        depart_depot_time=first_dep,
        return_depot_time=ret_time,
        visits=visits,
        return_dist=ret_dist,
        return_time=ret_time_dur,
        z1=z1,
        z2=z2,
        z3=z3,
        total_visit_time=total_visit_t,
        total_travel_time=total_travel_t,
        feasible=True,
    )


def evaluate_routes(
    instance: ProblemInstance,
    routes: List[List[int]],
    algo_name: str = "Solver",
    weather_align: bool = True,
) -> Solution:
    """Đánh giá đầy đủ 1 bộ tuyến routes (mỗi ngày 1 list POI id)."""
    days: List[DaySchedule] = []
    feasible = True
    seen = set()

    for k in range(instance.config.num_days):
        r_ids = routes[k] if k < len(routes) else []
        for pid in r_ids:
            if pid in seen:
                feasible = False
            seen.add(pid)
        ds = solve_day_timing(instance, k, r_ids, weather_align=weather_align)
        if not ds.feasible:
            feasible = False
        days.append(ds)

    z1 = sum(d.z1 for d in days)
    z2 = sum(d.z2 for d in days)
    z3 = sum(d.z3 for d in days)
    total_visit_t = sum(d.total_visit_time for d in days)
    total_travel_t = sum(d.total_travel_time for d in days)
    visited_count = sum(len(d.visits) for d in days)

    all_visits = [v for d in days for v in d.visits]
    avg_w = (
        sum(v.avg_weather * v.duration for v in all_visits) / total_visit_t
        if total_visit_t > 1e-6
        else 1.0
    )

    f_score = (compute_f_score(instance, z1, z2, z3) + compute_condition_bonus(instance, all_visits)) if feasible else -1e9
    return Solution(
        algo_name=algo_name,
        days=days,
        z1=z1,
        z2=z2,
        z3=z3,
        f_score=f_score,
        feasible=feasible,
        avg_weather=avg_w,
        total_visit_time=total_visit_t,
        total_travel_time=total_travel_t,
        visited_count=visited_count,
    )


def compute_reference_values(instance: ProblemInstance) -> Tuple[float, float, float]:
    """
    Tính và cập nhật (Z1_ref, Z2_ref, Z3_ref) vào instance.config theo chế độ config.ref_mode:
      - 'manual': giữ nguyên giá trị người dùng nhập.
      - 'auto_analytical': cận giải tích (Fractional Knapsack cho Z1, ước lượng mạng lưới cho Z2, 15% quỹ thời gian cho Z3).
      - 'auto_nadir': chạy nhanh Greedy cực đại hóa riêng Z1 để lấy Ideal Z1 và Nadir Z2, Z3 (có ngưỡng sàn).
    """
    cfg = instance.config
    if cfg.ref_mode == "manual":
        cfg.z1_ref = max(1e-3, cfg.z1_ref)
        cfg.z2_ref = max(1e-3, cfg.z2_ref)
        cfg.z3_ref = max(1e-3, cfg.z3_ref)
        return cfg.z1_ref, cfg.z2_ref, cfg.z3_ref

    num_days = cfg.num_days
    daily_budget = max(60.0, cfg.day_end_min - cfg.day_start_min)
    total_budget = min(cfg.max_trip_time, num_days * daily_budget)

    # 1. Cận giải tích (ước lượng có tính cả thời gian di chuyển trung bình giữa các POI)
    n = instance.num_pois
    if n > 0:
        d_depot = float(np.mean(instance.dist_matrix[0, 1:]))
        d_pair = float(np.mean(instance.dist_matrix[1:, 1:])) if n > 1 else d_depot
        t_pair = float(np.mean(instance.time_matrix[1:, 1:])) if n > 1 else float(np.mean(instance.time_matrix[0, 1:]))
        avg_dur = float(np.mean([p.max_duration for p in instance.pois]))
    else:
        d_depot, d_pair, t_pair, avg_dur = 5.0, 3.0, 10.0, 60.0

    # Số POI ước lượng mỗi ngày có tính cả thời gian di chuyển (không chặn cứng ở 6 POI/ngày)
    avg_cycle = max(15.0, avg_dur + 0.5 * t_pair)
    est_pois_day = min(max(2.0, n / max(1, num_days)), max(2.0, daily_budget / avg_cycle))
    # Quỹ thời gian lưu trú thực dụng sau khi trừ ước lượng thời gian di chuyển
    est_travel_total = num_days * (2.0 * float(np.mean(instance.time_matrix[0, 1:])) if n > 0 else 0.0) + num_days * max(0.0, est_pois_day - 1.0) * 0.45 * t_pair
    usable_visit_budget = max(0.35 * total_budget, total_budget - est_travel_total)

    sorted_pois = sorted(instance.pois, key=lambda p: p.base_score, reverse=True)
    rem = usable_visit_budget
    z1_ana = 0.0
    for p in sorted_pois:
        if rem <= 0:
            break
        take = min(rem, p.max_duration)
        z1_ana += cfg.p_max * p.base_score * take
        rem -= take
    z1_ana = max(100.0, z1_ana)

    z2_ana = max(5.0, num_days * (2.0 * d_depot + max(0.0, est_pois_day - 1.0) * 0.55 * d_pair))
    z3_ana = max(30.0 * num_days, 0.15 * total_budget)

    if cfg.ref_mode == "auto_analytical" or n == 0:
        cfg.z1_ref = round(z1_ana, 2)
        cfg.z2_ref = round(z2_ana, 2)
        cfg.z3_ref = round(z3_ana, 2)
        return cfg.z1_ref, cfg.z2_ref, cfg.z3_ref

    # 2. Chế độ auto_nadir: chạy nhanh tham lam tối đa hóa riêng Z1
    routes: List[List[int]] = [[] for _ in range(num_days)]
    unvisited = {p.id for p in instance.pois}

    improved = True
    while improved and unvisited:
        improved = False
        best_gain = 1e-6
        best_move = None
        for k in range(num_days):
            cur_ds = solve_day_timing(instance, k, routes[k], weather_align=False)
            for pid in list(unvisited):
                for pos in range(len(routes[k]) + 1):
                    cand = routes[k][:pos] + [pid] + routes[k][pos:]
                    ds = solve_day_timing(instance, k, cand, weather_align=False)
                    if ds.feasible:
                        gain = ds.z1 - cur_ds.z1
                        if gain > best_gain:
                            best_gain = gain
                            best_move = (k, pos, pid)
        if best_move is not None:
            k, pos, pid = best_move
            routes[k].insert(pos, pid)
            unvisited.remove(pid)
            improved = True

    sol_z1 = evaluate_routes(instance, routes, algo_name="RefInit", weather_align=True)
    cfg.z1_ref = round(max(sol_z1.z1, z1_ana * 0.5, 100.0), 2)
    cfg.z2_ref = round(max(sol_z1.z2, z2_ana * 0.5, 5.0), 2)
    cfg.z3_ref = round(max(sol_z1.z3, 30.0 * num_days), 2)
    return cfg.z1_ref, cfg.z2_ref, cfg.z3_ref
