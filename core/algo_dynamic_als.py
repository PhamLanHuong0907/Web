"""
algo_dynamic_als.py
Phương án 5: Warm-Start Dynamic Adaptive Local Search (Tái tối ưu thời gian thực).
Thực hiện đúng Giả định 8 (Mục 3.5):
  - Khóa toàn bộ các POI đã tham quan trước thời điểm cập nhật (current_day_idx, current_time_min).
  - Cho phép cấu hình linh hoạt sự kiện thời tiết động: chọn Ngày, Khung thời gian [Từ giờ -> Đến giờ],
    Loại thời tiết (Mưa dông / Nắng nóng / Gió & Sương mù / Trời quang nắng đẹp) và cường độ.
  - Kích hoạt Weather-Triggered Destroy + Inter-Day Weather-Swap (đổi POI Outdoor ở khung giờ xấu
    sang ngày nắng và kéo POI Indoor vào lấp khung giờ mưa) + Warm-Start ALS trên phần lịch trình còn lại.
"""

from __future__ import annotations

import copy
import random
import time
from typing import Dict, Generator, List, Optional, Set, Tuple

from models import (
    DaySchedule,
    ProblemInstance,
    ScheduledVisit,
    Solution,
    WeatherModel,
    WeatherRecord,
    min_to_hhmm,
)
from timing_solver import compute_f_score, compute_reference_values, solve_day_timing
from spatial_clustering import distance_guided_2opt
import algo_alns


DYNAMIC_WEATHER_PRESETS = {
    "Mưa dông lớn (mưa + gió + sương mù)": {
        "rain_mm_h": 45.0,
        "feels_like_c": 24.0,
        "wind_ms": 15.0,
        "visibility_m": 450.0,
        "weather_main": "Thunderstorm",
    },
    "Nắng nóng cực đoan": {
        "rain_mm_h": 0.0,
        "feels_like_c": 46.0,
        "wind_ms": 2.5,
        "visibility_m": 10000.0,
        "weather_main": "Clear",
    },
    "Gió mạnh & Sương mù (tầm nhìn kém)": {
        "rain_mm_h": 5.0,
        "feels_like_c": 25.0,
        "wind_ms": 16.5,
        "visibility_m": 300.0,
        "weather_main": "Fog",
    },
    "Trời quang nắng đẹp (tạnh mưa đột xuất)": {
        "rain_mm_h": 0.0,
        "feels_like_c": 25.0,
        "wind_ms": 2.5,
        "visibility_m": 10000.0,
        "weather_main": "Clear",
    },
}


def inject_dynamic_weather_event(
    instance: ProblemInstance,
    event_day_idx: int,
    event_start_min: float,
    event_end_min: float,
    event_type: str = "Mưa dông lớn (mưa + gió + sương mù)",
    rain_mm_h: float = 45.0,
    feels_like_c: float = 24.0,
    wind_ms: float = 15.0,
    visibility_m: Optional[float] = None,
) -> ProblemInstance:
    """
    Tạo bản sao ProblemInstance với sự kiện thời tiết động diễn ra chính xác trong khung giờ
    [event_start_min, event_end_min] của ngày event_day_idx.
    Chèn các mốc biên ngay sát trước/sau khung giờ để nội suy tuyến tính không bị loang ra ngoài khung.
    """
    preset = DYNAMIC_WEATHER_PRESETS.get(event_type, DYNAMIC_WEATHER_PRESETS["Mưa dông lớn (mưa + gió + sương mù)"])
    vis_val = preset["visibility_m"] if visibility_m is None else float(visibility_m)
    w_main = preset["weather_main"]

    ev_s = max(0.0, min(1435.0, float(event_start_min)))
    ev_e = max(ev_s + 15.0, min(1440.0, float(event_end_min)))

    new_recs = copy.deepcopy(instance.weather_model.records_by_poi_day)
    for poi in instance.pois:
        key = (poi.id, event_day_idx)
        orig_recs = sorted(new_recs.get(key, []), key=lambda r: r.timestamp_min)
        if not orig_recs:
            orig_recs = [
                WeatherRecord(
                    timestamp_min=h * 60.0,
                    temp_c=27.0,
                    feels_like_c=28.0,
                    wind_speed=3.5,
                    rain_mm_h=0.0,
                    visibility_m=10000.0,
                    weather_main="Clear",
                    source="Simulated",
                )
                for h in range(0, 24, 3)
            ]

        def _nearest_orig(t_target: float) -> WeatherRecord:
            return min(orig_recs, key=lambda r: abs(r.timestamp_min - t_target))

        # Giữ nguyên các mốc nằm NGOÀI [ev_s, ev_e]
        updated = [copy.deepcopy(r) for r in orig_recs if r.timestamp_min < ev_s - 5.0 or r.timestamp_min > ev_e + 5.0]

        # Chèn 2 mốc neo biên sát ngoài khung giờ để nội suy sắc nét đúng [ev_s, ev_e]
        if ev_s >= 10.0:
            pre = copy.deepcopy(_nearest_orig(ev_s - 10.0))
            pre.timestamp_min = ev_s - 5.0
            updated.append(pre)
        if ev_e <= 1430.0:
            post = copy.deepcopy(_nearest_orig(ev_e + 10.0))
            post.timestamp_min = ev_e + 5.0
            updated.append(post)

        # Chèn các mốc thời tiết mới bên trong khung [ev_s, ev_e] mỗi 30 phút
        t_cur = ev_s
        while t_cur <= ev_e + 1e-6:
            updated.append(WeatherRecord(
                timestamp_min=min(t_cur, ev_e),
                temp_c=feels_like_c - 1.0,
                feels_like_c=feels_like_c,
                humidity=90.0 if rain_mm_h > 5 else 60.0,
                wind_speed=wind_ms,
                wind_gust=wind_ms + 3.0,
                rain_mm_h=rain_mm_h,
                visibility_m=vis_val,
                weather_main=w_main,
                weather_desc=f"{event_type} ({min_to_hhmm(ev_s)}-{min_to_hhmm(ev_e)})",
                clouds_pct=95.0 if rain_mm_h > 5 else 20.0,
                record_available=True,
                source="Dynamic Weather Event",
            ))
            t_cur += 30.0

        updated.sort(key=lambda r: r.timestamp_min)
        new_recs[key] = updated

    new_wm = WeatherModel(instance.pois, instance.config, new_recs)
    return ProblemInstance(
        depot=instance.depot,
        pois=instance.pois,
        dist_matrix=instance.dist_matrix,
        time_matrix=instance.time_matrix,
        weather_model=new_wm,
        config=instance.config,
        preferences=instance.preferences,
    )


def _eval_with_locked_prefix(
    instance: ProblemInstance,
    suffix_routes: List[List[int]],
    locked_days: Dict[int, DaySchedule],
    cur_day_idx: int,
    cur_fixed_visits: List[ScheduledVisit],
    resume_node: int,
    resume_time: float,
    algo_name: str = "PA5: Dynamic Warm-Start ALS",
    min_outdoor_w: float = 0.0,
) -> Solution:
    """
    Đánh giá lời giải khi các ngày trước cur_day_idx và tiền tố cur_fixed_visits đã bị khóa.
    Nếu min_outdoor_w > 0 (khi có sự cố thời tiết xấu), từ chối xếp POI Outdoor vào khung giờ
    có W_ik < min_outdoor_w để buộc hệ thống đổi sang Indoor / chuyển sang ngày nắng / về sớm an toàn.
    """
    days: List[DaySchedule] = []
    feasible = True

    for k in range(instance.config.num_days):
        if k < cur_day_idx:
            days.append(locked_days[k])
        elif k == cur_day_idx:
            ds = solve_day_timing(
                instance,
                day_idx=k,
                route_ids=suffix_routes[k],
                fixed_visits=cur_fixed_visits,
                resume_node=resume_node,
                resume_time=resume_time,
                weather_align=False,
            )
            if not ds.feasible:
                feasible = False
            days.append(ds)
        else:
            ds = solve_day_timing(instance, day_idx=k, route_ids=suffix_routes[k], weather_align=True)
            if not ds.feasible:
                feasible = False
            days.append(ds)

    # Kiểm tra ngưỡng an toàn thời tiết cho các POI Outdoor CHƯA KHÓA khi có cảnh báo thời tiết xấu
    if feasible and min_outdoor_w > 0.0:
        for k in range(cur_day_idx, instance.config.num_days):
            offset = len(cur_fixed_visits) if k == cur_day_idx else 0
            for v in days[k].visits[offset:]:
                if v.environment == "Outdoor" and v.avg_weather < min_outdoor_w:
                    feasible = False
                    break
            if not feasible:
                break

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
    f_score = compute_f_score(instance, z1, z2, z3) if feasible else -1e9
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


def solve(
    instance: ProblemInstance,
    time_limit: float | None = None,
    base_solution: Optional[Solution] = None,
    current_day_idx: int = 0,
    current_time_min: float = 690.0,
    simulate_storm: bool = False,
    event_day_idx: Optional[int] = None,
    event_start_min: Optional[float] = None,
    event_end_min: Optional[float] = None,
    event_type: str = "Mưa dông lớn (mưa + gió + sương mù)",
    storm_rain_mm_h: float = 45.0,
    event_feels_c: float = 24.0,
    event_wind_ms: float = 15.0,
) -> Solution:
    """
    Giải bài toán bằng Phương án 5: Warm-Start Dynamic ALS.
    - Khóa các POI đã bắt đầu trước (current_day_idx, current_time_min).
    - Nếu simulate_storm=True: áp dụng sự kiện thời tiết động vào đúng khung
      [event_start_min, event_end_min] của ngày event_day_idx.
    - Tái tối ưu phần lịch trình chưa thực hiện bằng Weather-Triggered Destroy +
      Inter-Day Weather-Swap (chủ động đổi POI Outdoor dính mưa/nóng sang ngày đẹp và kéo Indoor vào)
      + Warm-Start ALS.
    """
    t0 = time.perf_counter()
    cfg = instance.config
    compute_reference_values(instance)

    num_days = cfg.num_days
    cur_day = max(0, min(num_days - 1, int(current_day_idx)))
    ev_day = cur_day if event_day_idx is None else max(0, min(num_days - 1, int(event_day_idx)))
    ev_s = current_time_min if event_start_min is None else float(event_start_min)
    ev_e = min(cfg.day_end_min, ev_s + 180.0) if event_end_min is None else float(event_end_min)
    if ev_e <= ev_s + 15.0:
        ev_e = min(1440.0, ev_s + 60.0)

    # 1. Lấy nghiệm nền ban đầu (trước khi có thay đổi thời tiết)
    if base_solution is None or not base_solution.feasible:
        base_solution = algo_alns.solve(instance, time_limit=min(1.5, max(0.5, cfg.time_limit_sec * 0.4)))

    # 2. Cập nhật dữ liệu thời tiết mới theo khung giờ người dùng chọn
    work_instance = instance
    if simulate_storm:
        work_instance = inject_dynamic_weather_event(
            instance,
            event_day_idx=ev_day,
            event_start_min=ev_s,
            event_end_min=ev_e,
            event_type=event_type,
            rain_mm_h=storm_rain_mm_h,
            feels_like_c=event_feels_c,
            wind_ms=event_wind_ms,
        )

    # 3. Khóa tiền tố đã tham quan (Giả định 8, Mục 3.5)
    locked_days: Dict[int, DaySchedule] = {}
    locked_poi_ids: Set[int] = set()
    for k in range(cur_day):
        locked_days[k] = copy.deepcopy(base_solution.days[k])
        for v in locked_days[k].visits:
            locked_poi_ids.add(v.poi_id)

    cur_fixed_visits: List[ScheduledVisit] = []
    suffix_routes: List[List[int]] = [[] for _ in range(num_days)]

    for v in base_solution.days[cur_day].visits:
        if v.start_time <= current_time_min + 1e-6:
            cur_fixed_visits.append(copy.deepcopy(v))
            locked_poi_ids.add(v.poi_id)
        else:
            suffix_routes[cur_day].append(v.poi_id)

    for k in range(cur_day + 1, num_days):
        suffix_routes[k] = list(base_solution.days[k].route_ids)

    if cur_fixed_visits:
        resume_node = cur_fixed_visits[-1].poi_id
        resume_time = max(current_time_min, cur_fixed_visits[-1].depart_time)
    else:
        resume_node = 0
        resume_time = max(cfg.day_start_min, current_time_min)

    # Đánh giá lại lịch trình CŨ dưới điều kiện thời tiết MỚI (chưa áp ngưỡng loại) để đo mức phục hồi
    before_sol = _eval_with_locked_prefix(
        work_instance, suffix_routes, locked_days, cur_day, cur_fixed_visits, resume_node, resume_time,
        min_outdoor_w=0.0,
    )

    # Nếu sự kiện động là thời tiết xấu (mưa dông / nắng nóng / gió mạnh), áp ngưỡng an toàn W >= 0.70 cho POI Outdoor
    is_bad_weather_event = simulate_storm and ("quang" not in event_type.lower())
    min_out_w = 0.70 if is_bad_weather_event else 0.0

    def _eval(suf: List[List[int]]) -> Solution:
        return _eval_with_locked_prefix(
            work_instance, suf, locked_days, cur_day, cur_fixed_visits, resume_node, resume_time,
            min_outdoor_w=min_out_w,
        )

    rng = random.Random(cfg.random_seed)
    all_poi_ids = {p.id for p in work_instance.pois}
    reopt_budget = min(2.5, max(0.8, float(time_limit if time_limit is not None else cfg.time_limit_sec) * 0.65))
    deadline = time.perf_counter() + reopt_budget

    # 4. Pha ưu tiên: Nếu sự kiện xấu làm POI Outdoor trong lịch cũ vi phạm ngưỡng an toàn W < 0.70,
    # lập tức gỡ bỏ các POI Outdoor đó khỏi khung giờ bão để tìm phương án Indoor / đổi ngày nắng!
    cur_suf = copy.deepcopy(suffix_routes)
    removed_unsafe: List[str] = []
    if min_out_w > 0.0:
        for k in range(cur_day, num_days):
            ds_k = before_sol.days[k]
            offset = len(cur_fixed_visits) if k == cur_day else 0
            unsafe_ids = set()
            for v in ds_k.visits[offset:]:
                if v.environment == "Outdoor" and v.avg_weather < min_out_w:
                    unsafe_ids.add(v.poi_id)
                    removed_unsafe.append(v.poi_name)
            cur_suf[k] = [pid for pid in cur_suf[k] if pid not in unsafe_ids]

    cur_eval = _eval(cur_suf)

    def _inter_day_weather_swap_and_replace(suf: List[List[int]], ev_now: Solution) -> Tuple[List[List[int]], Solution]:
        improved_local = True
        while improved_local and time.perf_counter() < deadline:
            improved_local = False

            # 4a. Tìm các POI chưa khóa có độ phù hợp thời tiết kém (W < 0.82) để ưu tiên xử lý trước
            bad_targets: List[Tuple[float, int, int, int]] = []  # (avg_w, k, pos_in_suf, pid)
            for k in range(cur_day, num_days):
                ds_k = ev_now.days[k]
                offset = len(cur_fixed_visits) if k == cur_day else 0
                for idx_suf, pid in enumerate(suf[k]):
                    v_idx = offset + idx_suf
                    if v_idx < len(ds_k.visits):
                        w_val = ds_k.visits[v_idx].avg_weather
                        if w_val < 0.85:
                            bad_targets.append((w_val, k, idx_suf, pid))
            bad_targets.sort(key=lambda x: x[0])

            # 4b. Thử tráo từng POI thời tiết xấu với POI Indoor/Mixed ở ngày tương lai khác (hoặc ngày đẹp hơn)
            for _, k1, pos1, pid1 in bad_targets:
                best_suf_move = None
                best_ev_move = ev_now

                # Thử 1: Swap với POI ở ngày khác (k2 != k1, k2 >= cur_day)
                for k2 in range(cur_day, num_days):
                    if k2 == k1:
                        continue
                    for pos2, pid2 in enumerate(suf[k2]):
                        cand = copy.deepcopy(suf)
                        cand[k1][pos1], cand[k2][pos2] = pid2, pid1
                        ev_c = _eval(cand)
                        if ev_c.feasible and ev_c.f_score > best_ev_move.f_score + 1e-7:
                            best_ev_move = ev_c
                            best_suf_move = cand

                # Thử 2: Thay thế bằng POI chưa thăm (ưu tiên Indoor / Mixed)
                used_now = locked_poi_ids | {pid for dk in range(cur_day, num_days) for pid in suf[dk]}
                unvis = list(all_poi_ids - used_now)
                for new_pid in unvis:
                    cand = copy.deepcopy(suf)
                    cand[k1][pos1] = new_pid
                    ev_c = _eval(cand)
                    if ev_c.feasible and ev_c.f_score > best_ev_move.f_score + 1e-7:
                        best_ev_move = ev_c
                        best_suf_move = cand

                # Thử 3: Dời POI xấu sang ngày khác (Relocate) nếu ngày kia còn chỗ và trời đẹp hơn
                for k2 in range(cur_day, num_days):
                    if k2 == k1:
                        continue
                    for pos2 in range(len(suf[k2]) + 1):
                        cand = copy.deepcopy(suf)
                        moved = cand[k1].pop(pos1)
                        cand[k2].insert(pos2, moved)
                        ev_c = _eval(cand)
                        if ev_c.feasible and ev_c.f_score > best_ev_move.f_score + 1e-7:
                            best_ev_move = ev_c
                            best_suf_move = cand

                if best_suf_move is not None:
                    suf = best_suf_move
                    ev_now = best_ev_move
                    improved_local = True
                    break

        return suf, ev_now

    def _repair_suffix(suf: List[List[int]]) -> List[List[int]]:
        used_now = locked_poi_ids | {pid for k in range(cur_day, num_days) for pid in suf[k]}
        unvis = list(all_poi_ids - used_now)
        unvis.sort(key=lambda pid: work_instance.poi_map[pid].base_score, reverse=True)

        while unvis and time.perf_counter() < deadline:
            best_gain = 1e-7
            best_move = None
            base_eval = _eval(suf)
            for pid in list(unvis):
                for k in range(cur_day, num_days):
                    rk = suf[k]
                    for pos in range(len(rk) + 1):
                        cand_suf = copy.deepcopy(suf)
                        cand_suf[k].insert(pos, pid)
                        ev = _eval(cand_suf)
                        if ev.feasible:
                            gain = ev.f_score - base_eval.f_score
                            if gain > best_gain:
                                best_gain = gain
                                best_move = (k, pos, pid)
            if best_move is None:
                break
            k, pos, pid = best_move
            suf[k].insert(pos, pid)
            unvis.remove(pid)
        return suf

    # Chạy ngay Repair lấp chỗ trống (ưu tiên Indoor trong khung bão & dời Outdoor sang ngày nắng) + Weather-Swap
    if removed_unsafe:
        cur_suf = _repair_suffix(cur_suf)
        cur_eval = _eval(cur_suf)
    cur_suf, cur_eval = _inter_day_weather_swap_and_replace(cur_suf, cur_eval)

    # Nếu vẫn còn POI Outdoor bị thời tiết rất xấu (< 0.72), phá hủy và sửa lại bằng _repair_suffix
    cleaned_suffix = copy.deepcopy(cur_suf)
    dropped_bad = False
    for k in range(cur_day, num_days):
        ds_k = cur_eval.days[k]
        offset = len(cur_fixed_visits) if k == cur_day else 0
        bad_ids = {v.poi_id for v in ds_k.visits[offset:] if v.avg_weather < 0.72}
        if bad_ids:
            dropped_bad = True
            cleaned_suffix[k] = [pid for pid in cleaned_suffix[k] if pid not in bad_ids]

    if dropped_bad:
        cleaned_suffix = _repair_suffix(cleaned_suffix)
        ev_clean = _eval(cleaned_suffix)
        if ev_clean.feasible and ev_clean.f_score > cur_eval.f_score + 1e-7:
            cur_suf, cur_eval = cleaned_suffix, ev_clean

    best_sol = cur_eval
    best_suf = copy.deepcopy(cur_suf)
    history: List[Tuple[float, float]] = [(time.perf_counter() - t0, best_sol.f_score)]

    # 5. Vòng lặp Warm-Start ALS (Destroy-Repair + Weather-Swap + Distance-Guided 2-Opt trên phần hậu tố)
    iters = 0
    while time.perf_counter() < deadline:
        iters += 1
        cand_suf = copy.deepcopy(best_suf)

        unlocked_list = [(k, pid) for k in range(cur_day, num_days) for pid in cand_suf[k]]
        if unlocked_list:
            q = min(len(unlocked_list), rng.randint(1, max(1, min(3, len(unlocked_list)))))
            to_drop = {pid for _, pid in rng.sample(unlocked_list, q)}
            for k in range(cur_day, num_days):
                cand_suf[k] = [pid for pid in cand_suf[k] if pid not in to_drop]

        cand_suf = _repair_suffix(cand_suf)
        cand_ev = _eval(cand_suf)
        if cand_ev.feasible:
            cand_suf, cand_ev = _inter_day_weather_swap_and_replace(cand_suf, cand_ev)

        # Distance-Guided 2-Opt trên các ngày tương lai chưa khóa
        for k in range(cur_day + 1, num_days):
            if len(cand_suf[k]) >= 3:
                cand_suf[k], _ = distance_guided_2opt(work_instance, k, cand_suf[k])

        cand_sol = _eval(cand_suf)
        if cand_sol.feasible and cand_sol.f_score > best_sol.f_score + 1e-7:
            best_sol = cand_sol
            best_suf = copy.deepcopy(cand_suf)
            history.append((time.perf_counter() - t0, best_sol.f_score))

    best_sol.algo_name = "PA5: Dynamic Warm-Start ALS"
    best_sol.runtime_sec = time.perf_counter() - t0
    best_sol.history = history

    delta_z1 = best_sol.z1 - before_sol.z1
    delta_f = best_sol.f_score - before_sol.f_score
    ev_txt = (
        f" | Sự kiện: {event_type.split('(')[0].strip()} Ngày {ev_day + 1} ({min_to_hhmm(ev_s)}-{min_to_hhmm(ev_e)})"
        if simulate_storm
        else ""
    )
    best_sol.notes = (
        f"Khóa {len(locked_poi_ids)} POI đã thăm (tính đến Ngày {cur_day + 1}, {min_to_hhmm(current_time_min)}){ev_txt} | "
        f"Tái tối ưu {iters} vòng: ΔZ1={delta_z1:+.1f}, ΔF={delta_f:+.4f}"
    )
    return best_sol


def _fmt_delta_dyn(prev: Solution, curr: Solution) -> str:
    return (
        f"W̄: {prev.avg_weather:.2f}→{curr.avg_weather:.2f} ({curr.avg_weather - prev.avg_weather:+.2f}) | "
        f"Z1: {prev.z1:.1f}→{curr.z1:.1f} ({curr.z1 - prev.z1:+.1f}) | "
        f"Z2: {prev.z2:.1f}→{curr.z2:.1f}km ({curr.z2 - prev.z2:+.1f}) | "
        f"Z3: {prev.z3:.0f}→{curr.z3:.0f}p ({curr.z3 - prev.z3:+.0f}) | "
        f"F: {prev.f_score:.4f}→{curr.f_score:.4f} ({curr.f_score - prev.f_score:+.4f})"
    )


def solve_steps(
    instance: ProblemInstance,
    base_solution: Optional[Solution] = None,
    current_day_idx: int = 1,
    current_time_min: float = 1020.0,
    simulate_storm: bool = True,
    event_type: str = "Mưa dông lớn (mưa + gió + sương mù)",
    storm_rain_mm_h: float = 45.0,
    event_feels_c: float = 24.0,
    event_wind_ms: float = 15.0,
    max_iters: int = 12,
) -> Generator[Tuple[str, str, Solution, Solution], None, None]:
    """Generator phát từng bước tái tối ưu động của PA5 để trực quan hóa trên Tkinter."""
    cfg = instance.config
    compute_reference_values(instance)
    num_days = cfg.num_days
    cur_day = max(0, min(num_days - 1, int(current_day_idx)))

    if base_solution is None or not base_solution.feasible:
        base_solution = algo_alns.solve(instance, time_limit=1.2)

    yield (
        "1. Lịch trình nền (Trước sự cố)",
        f"Lịch trình ban đầu từ PA3 trước khi thời tiết thay đổi: "
        f"F={base_solution.f_score:.4f}, Z1={base_solution.z1:.1f}, Z2={base_solution.z2:.1f}km, "
        f"Z3={base_solution.z3:.0f}p, W̄={base_solution.avg_weather:.2f}.",
        base_solution,
        base_solution,
    )

    work_instance = instance
    if simulate_storm:
        work_instance = inject_dynamic_weather_event(
            instance,
            event_day_idx=cur_day,
            event_start_min=current_time_min,
            event_end_min=cfg.day_end_min,
            event_type=event_type,
            rain_mm_h=storm_rain_mm_h,
            feels_like_c=event_feels_c,
            wind_ms=event_wind_ms,
        )

    # Khóa tiền tố đã thăm
    locked_days: Dict[int, DaySchedule] = {}
    locked_poi_ids: Set[int] = set()
    for k in range(cur_day):
        locked_days[k] = copy.deepcopy(base_solution.days[k])
        for v in locked_days[k].visits:
            locked_poi_ids.add(v.poi_id)

    cur_fixed_visits: List[ScheduledVisit] = []
    suffix_routes: List[List[int]] = [[] for _ in range(num_days)]
    for v in base_solution.days[cur_day].visits:
        if v.start_time <= current_time_min + 1e-6:
            cur_fixed_visits.append(copy.deepcopy(v))
            locked_poi_ids.add(v.poi_id)
        else:
            suffix_routes[cur_day].append(v.poi_id)
    for k in range(cur_day + 1, num_days):
        suffix_routes[k] = list(base_solution.days[k].route_ids)

    resume_node = cur_fixed_visits[-1].poi_id if cur_fixed_visits else 0
    resume_time = max(current_time_min, cur_fixed_visits[-1].depart_time) if cur_fixed_visits else max(cfg.day_start_min, current_time_min)

    before_sol = _eval_with_locked_prefix(
        work_instance, suffix_routes, locked_days, cur_day, cur_fixed_visits, resume_node, resume_time, min_outdoor_w=0.0
    )
    yield (
        "2. Cập nhật thời tiết & Khóa tiền tố",
        f"Khóa {len(locked_poi_ids)} POI đã đi (tính đến Ngày {cur_day+1}, {min_to_hhmm(current_time_min)}). "
        f"Áp dụng '{event_type.split('(')[0].strip()}' -> Đánh giá lại lịch cũ: {_fmt_delta_dyn(base_solution, before_sol)}",
        before_sol,
        before_sol,
    )

    is_bad = simulate_storm and ("quang" not in event_type.lower())
    min_out_w = 0.70 if is_bad else 0.0

    def _eval(suf: List[List[int]]) -> Solution:
        return _eval_with_locked_prefix(
            work_instance, suf, locked_days, cur_day, cur_fixed_visits, resume_node, resume_time, min_outdoor_w=min_out_w
        )

    # Bước 3: Gỡ POI Outdoor vi phạm ngưỡng an toàn W < 0.70
    cur_suf = copy.deepcopy(suffix_routes)
    removed_unsafe: List[str] = []
    if min_out_w > 0.0:
        for k in range(cur_day, num_days):
            ds_k = before_sol.days[k]
            offset = len(cur_fixed_visits) if k == cur_day else 0
            bad_ids = set()
            for v in ds_k.visits[offset:]:
                if v.environment == "Outdoor" and v.avg_weather < min_out_w:
                    bad_ids.add(v.poi_id)
                    removed_unsafe.append(f"#{v.poi_id} {v.poi_name} (W={v.avg_weather:.2f})")
            cur_suf[k] = [pid for pid in cur_suf[k] if pid not in bad_ids]

    cur_sol = _eval(cur_suf)
    best_sol = copy.deepcopy(cur_sol)
    if removed_unsafe:
        yield (
            "3. Weather-Triggered Destroy (An toàn)",
            f"Gỡ {len(removed_unsafe)} POI Outdoor không an toàn (W < 0.70): [{', '.join(removed_unsafe)}]. "
            f"{_fmt_delta_dyn(before_sol, cur_sol)}",
            cur_sol,
            best_sol,
        )

    # Bước 4: Lấp chỗ trống & Inter-Day Weather-Swap
    all_poi_ids = {p.id for p in work_instance.pois}
    used_now = locked_poi_ids | {pid for k in range(cur_day, num_days) for pid in cur_suf[k]}
    unvis = sorted(list(all_poi_ids - used_now), key=lambda pid: work_instance.poi_map[pid].base_score, reverse=True)

    for pid in list(unvis):
        best_gain = 1e-7
        best_mv = None
        best_ev = None
        for k in range(cur_day, num_days):
            for pos in range(len(cur_suf[k]) + 1):
                cand = copy.deepcopy(cur_suf)
                cand[k].insert(pos, pid)
                ev = _eval(cand)
                if ev.feasible and (ev.f_score - cur_sol.f_score > best_gain):
                    best_gain = ev.f_score - cur_sol.f_score
                    best_mv = (k, pos, cand)
                    best_ev = ev
        if best_mv is not None:
            k, pos, cur_suf = best_mv
            prev_s = cur_sol
            cur_sol = best_ev
            if cur_sol.f_score > best_sol.f_score:
                best_sol = copy.deepcopy(cur_sol)
            poi = work_instance.poi_map[pid]
            yield (
                "4. Sửa chữa (Chèn Indoor/Ngày nắng)",
                f"Chèn #{pid} '{poi.name}' ({poi.environment}) vào Ngày {k+1} vị trí {pos+1}. {_fmt_delta_dyn(prev_s, cur_sol)}",
                cur_sol,
                best_sol,
            )

    # Bước 5: Tráo đổi liên ngày & Warm-Start ALS
    rng = random.Random(cfg.random_seed)
    for it in range(1, max_iters + 1):
        # Thử 2-Opt trên các ngày tương lai
        improved_2opt = False
        for k in range(cur_day + 1, num_days):
            if len(cur_suf[k]) >= 3:
                new_r, did = distance_guided_2opt(work_instance, k, cur_suf[k])
                if did:
                    cand = copy.deepcopy(cur_suf)
                    cand[k] = new_r
                    ev = _eval(cand)
                    if ev.feasible and ev.f_score > cur_sol.f_score + 1e-7:
                        prev_s = cur_sol
                        cur_suf, cur_sol = cand, ev
                        if cur_sol.f_score > best_sol.f_score:
                            best_sol = copy.deepcopy(cur_sol)
                        improved_2opt = True
                        yield (
                            f"5. Warm-Start ALS (Vòng {it} - 2-Opt)",
                            f"Rút ngắn đường thực tế Ngày {k+1}! {_fmt_delta_dyn(prev_s, cur_sol)}",
                            cur_sol,
                            best_sol,
                        )
        if not improved_2opt:
            # Thử Swap liên ngày giữa 2 ngày chưa khóa
            swapped = False
            for k1 in range(cur_day, num_days):
                for k2 in range(k1 + 1, num_days):
                    for i1, p1 in enumerate(cur_suf[k1]):
                        for i2, p2 in enumerate(cur_suf[k2]):
                            cand = copy.deepcopy(cur_suf)
                            cand[k1][i1], cand[k2][i2] = p2, p1
                            ev = _eval(cand)
                            if ev.feasible and ev.f_score > cur_sol.f_score + 1e-7:
                                prev_s = cur_sol
                                cur_suf, cur_sol = cand, ev
                                if cur_sol.f_score > best_sol.f_score:
                                    best_sol = copy.deepcopy(cur_sol)
                                swapped = True
                                yield (
                                    f"5. Inter-Day Weather-Swap (Vòng {it})",
                                    f"Đổi chỗ #{p1} '{work_instance.poi_map[p1].name[:18]}' (N{k1+1}) ↔ "
                                    f"#{p2} '{work_instance.poi_map[p2].name[:18]}' (N{k2+1})! {_fmt_delta_dyn(prev_s, cur_sol)}",
                                    cur_sol,
                                    best_sol,
                                )
                                break
                        if swapped:
                            break
                    if swapped:
                        break
                if swapped:
                    break
            if not swapped:
                break

    yield (
        "HOÀN THÀNH (PA5)",
        f"Tái tối ưu động hoàn tất! So với lịch cũ dưới thời tiết mới: {_fmt_delta_dyn(before_sol, best_sol)}",
        best_sol,
        best_sol,
    )
