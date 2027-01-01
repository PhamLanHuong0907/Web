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
from timing_solver import compute_condition_bonus, compute_f_score, compute_reference_values, solve_day_timing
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
    first_leg_time: Optional[Dict[int, float]] = None,
    first_leg_dist: Optional[Dict[int, float]] = None,
) -> Solution:
    """
    Đánh giá lời giải khi các ngày trước cur_day_idx và tiền tố cur_fixed_visits đã bị khóa.
    Hỗ trợ first_leg_time/first_leg_dist khi du khách đang di chuyển ngoài đường (từ GPS thực tế).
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
                first_leg_time=first_leg_time,
                first_leg_dist=first_leg_dist,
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
    visited_poi_ids: Optional[Set[int]] = None,
    visiting_poi_id: Optional[int] = None,
    skipped_poi_ids: Optional[Set[int]] = None,
    first_leg_time: Optional[Dict[int, float]] = None,
    first_leg_dist: Optional[Dict[int, float]] = None,
    reopt_mode: str = "full_gps",
    anchor_next_poi_id: Optional[int] = None,
) -> Solution:
    """
    Giải bài toán bằng Phương án 5: Warm-Start Dynamic ALS (mở rộng GPS & Xử lý vỡ kế hoạch).
    - Khóa các POI đã hoàn thành (completed) và POI đang tham quan (visiting).
    - Phát hiện và xử lý 3 tình huống lệch tiến độ (Schedule Drift):
        (1) Overstay (chơi lố giờ rời dự kiến tại POI đang thăm -> đẩy resume_time = current_time_min);
        (2) Late Arrival (đến muộn / chưa tới POI kế tiếp -> định tuyến từ vị trí GPS thực tế);
        (3) Early Finish (xong sớm -> tận dụng quỹ thời gian dư).
    - Khi lệch tiến độ làm hậu tố không còn khả thi, kích hoạt Drift-Triggered Feasibility Repair
      (loại POI không kịp giờ đóng cửa để dời sang ngày sau hoặc thay bằng POI gần GPS hơn).
    - Kết hợp Weather-Triggered Destroy + Inter-Day Weather-Swap + Warm-Start ALS.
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

    # 1. Lấy nghiệm nền ban đầu (trước khi có thay đổi thời tiết / lệch tiến độ)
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

    # 3. Khóa tiền tố đã tham quan & Phát hiện vỡ kế hoạch (Schedule Drift Detection)
    explicit_tracking = (visited_poi_ids is not None) or (visiting_poi_id is not None) or (skipped_poi_ids is not None)
    visited_set: Set[int] = set(visited_poi_ids or set())
    skipped_set: Set[int] = set(skipped_poi_ids or set())

    locked_days: Dict[int, DaySchedule] = {}
    locked_poi_ids: Set[int] = set()
    for k in range(cur_day):
        locked_days[k] = copy.deepcopy(base_solution.days[k])
        for v in locked_days[k].visits:
            locked_poi_ids.add(v.poi_id)

    cur_fixed_visits: List[ScheduledVisit] = []
    suffix_routes: List[List[int]] = [[] for _ in range(num_days)]

    drift_type = "on_track"
    drift_min = 0.0
    drift_poi_name: Optional[str] = None
    planned_visit_map = {v.poi_id: v for v in base_solution.days[cur_day].visits}

    if explicit_tracking:
        for v in base_solution.days[cur_day].visits:
            if v.poi_id in skipped_set:
                continue
            if v.poi_id in visited_set:
                vc = copy.deepcopy(v)
                # Nếu du khách hoàn thành sớm hơn kế hoạch -> cập nhật giờ rời thực tế để giải phóng thời gian dư
                if current_time_min < vc.depart_time - 3.0 and current_time_min >= vc.start_time:
                    drift_type = "early_finish"
                    drift_min = round(vc.depart_time - current_time_min, 1)
                    drift_poi_name = vc.poi_name
                    vc.depart_time = current_time_min
                    vc.duration = max(1.0, vc.depart_time - vc.start_time)
                cur_fixed_visits.append(vc)
                locked_poi_ids.add(vc.poi_id)
            elif visiting_poi_id is not None and v.poi_id == visiting_poi_id:
                vc = copy.deepcopy(v)
                # Kiểm tra Chơi lố giờ (Overstay): giờ hiện tại vượt quá giờ rời dự kiến
                if current_time_min > vc.depart_time + 1.0:
                    drift_type = "overstay"
                    drift_min = round(current_time_min - vc.depart_time, 1)
                    drift_poi_name = vc.poi_name
                    vc.depart_time = current_time_min
                    vc.duration = max(vc.duration, vc.depart_time - vc.start_time)
                cur_fixed_visits.append(vc)
                locked_poi_ids.add(vc.poi_id)
            else:
                suffix_routes[cur_day].append(v.poi_id)

        # Nếu người dùng đang tham quan một POI nằm ngoài lịch Ngày hiện tại (tự rẽ sang điểm khác)
        if visiting_poi_id is not None and visiting_poi_id not in locked_poi_ids and visiting_poi_id in work_instance.poi_map:
            poi_cur = work_instance.poi_map[visiting_poi_id]
            est_dur = min(poi_cur.min_duration, max(15.0, cfg.day_end_min - current_time_min))
            w_now = work_instance.weather_model.avg_w(poi_cur.id, cur_day, current_time_min, est_dur)
            exp_now = work_instance.weather_model.experience_value(poi_cur, cur_day, current_time_min, est_dur)
            cur_fixed_visits.append(ScheduledVisit(
                poi_id=poi_cur.id,
                poi_name=poi_cur.name,
                environment=poi_cur.environment,
                arrival_time=current_time_min,
                wait_time=0.0,
                start_time=current_time_min,
                duration=est_dur,
                depart_time=current_time_min + est_dur,
                avg_weather=w_now,
                experience=exp_now,
                travel_dist_from_prev=0.0,
                travel_time_from_prev=0.0,
            ))
            locked_poi_ids.add(poi_cur.id)

        for k in range(cur_day + 1, num_days):
            suffix_routes[k] = [
                pid for pid in base_solution.days[k].route_ids
                if pid not in locked_poi_ids and pid not in skipped_set
            ]
    else:
        for v in base_solution.days[cur_day].visits:
            if v.start_time <= current_time_min + 1e-6:
                cur_fixed_visits.append(copy.deepcopy(v))
                locked_poi_ids.add(v.poi_id)
            else:
                suffix_routes[cur_day].append(v.poi_id)

        for k in range(cur_day + 1, num_days):
            suffix_routes[k] = list(base_solution.days[k].route_ids)

    # Bảo vệ điểm A ĐANG tham quan: nếu điểm A (Outdoor/Mixed) dự kiến ở tới depart_time nhưng
    # dự báo mới cho thấy sắp có thời tiết xấu trong [current_time_min, depart_time], tự động rút ngắn
    # giờ rời A về ngay trước lúc thời tiết xấu ập tới để PA5 sớm chuyển sang điểm Indoor/an toàn tiếp theo!
    active_poi_shortened_note = ""
    if cur_fixed_visits:
        active_v = cur_fixed_visits[-1]
        if (
            active_v.environment != "Indoor"
            and active_v.start_time <= current_time_min < active_v.depart_time - 5.0
        ):
            wm_cur = work_instance.weather_model
            bad_t: Optional[float] = None
            t_probe = current_time_min
            while t_probe <= active_v.depart_time - 1e-6:
                wp = wm_cur.point_w(active_v.poi_id, cur_day, t_probe)
                cp = wm_cur.point_cond(active_v.poi_id, cur_day, t_probe)
                if wp < 0.75 or cp <= 0.82 or (active_v.avg_weather - wp >= 0.15):
                    bad_t = t_probe
                    break
                t_probe += 15.0
            if bad_t is not None and bad_t < active_v.depart_time - 5.0:
                old_dep = active_v.depart_time
                new_dep = max(current_time_min, bad_t)
                active_v.depart_time = new_dep
                active_v.duration = max(10.0, new_dep - active_v.start_time)
                active_v.avg_weather = wm_cur.avg_w(active_v.poi_id, cur_day, active_v.start_time, active_v.duration)
                active_v.avg_condition = wm_cur.avg_cond(active_v.poi_id, cur_day, active_v.start_time, active_v.duration)
                active_v.experience = wm_cur.experience_value(
                    work_instance.poi_map[active_v.poi_id], cur_day, active_v.start_time, active_v.duration
                )
                active_poi_shortened_note = (
                    f"Rút ngắn {active_v.poi_name} rời sớm {min_to_hhmm(new_dep)} (thay vì {min_to_hhmm(old_dep)}) tránh thời tiết xấu"
                )

    # Xác định điểm tiếp nối (resume_node, resume_time) và chế độ định tuyến từ GPS thực tế
    active_first_leg_time: Optional[Dict[int, float]] = None
    active_first_leg_dist: Optional[Dict[int, float]] = None

    if visiting_poi_id is not None and cur_fixed_visits and cur_fixed_visits[-1].poi_id == visiting_poi_id:
        resume_node = visiting_poi_id
        resume_time = max(current_time_min, cur_fixed_visits[-1].depart_time)
    else:
        resume_node = cur_fixed_visits[-1].poi_id if cur_fixed_visits else 0
        if explicit_tracking:
            resume_time = max(cfg.day_start_min, current_time_min)
            if first_leg_time is not None:
                active_first_leg_time = first_leg_time
                active_first_leg_dist = first_leg_dist
        else:
            resume_time = (
                max(current_time_min, cur_fixed_visits[-1].depart_time)
                if cur_fixed_visits
                else max(cfg.day_start_min, current_time_min)
            )

    # Kiểm tra Đến muộn (Late Arrival): chưa đến POI kế tiếp trong khi ETA vượt quá giờ bắt đầu dự kiến
    if explicit_tracking and drift_type == "on_track" and suffix_routes[cur_day]:
        next_pid = suffix_routes[cur_day][0]
        planned_next = planned_visit_map.get(next_pid)
        if planned_next is not None:
            if active_first_leg_time is not None and next_pid in active_first_leg_time:
                eta_next = resume_time + float(active_first_leg_time[next_pid])
            else:
                eta_next = resume_time + float(work_instance.time_matrix[resume_node, next_pid])
            if eta_next > planned_next.start_time + 5.0 or current_time_min >= planned_next.start_time + 1.0:
                drift_type = "late_arrival"
                drift_min = round(max(eta_next - planned_next.start_time, current_time_min - planned_next.start_time), 1)
                drift_poi_name = planned_next.poi_name

    # Đánh giá lại lịch trình CŨ dưới điều kiện thời tiết MỚI (chưa áp ngưỡng loại) để đo mức phục hồi
    before_sol = _eval_with_locked_prefix(
        work_instance, suffix_routes, locked_days, cur_day, cur_fixed_visits, resume_node, resume_time,
        min_outdoor_w=0.0,
        first_leg_time=active_first_leg_time,
        first_leg_dist=active_first_leg_dist,
    )

    # Nếu sự kiện động là thời tiết xấu (mưa dông / nắng nóng / gió mạnh), áp ngưỡng an toàn W >= 0.70 cho POI Outdoor
    is_bad_weather_event = simulate_storm and ("quang" not in event_type.lower())
    min_out_w = 0.70 if is_bad_weather_event else 0.0

    def _eval(suf: List[List[int]]) -> Solution:
        return _eval_with_locked_prefix(
            work_instance, suf, locked_days, cur_day, cur_fixed_visits, resume_node, resume_time,
            min_outdoor_w=min_out_w,
            first_leg_time=active_first_leg_time,
            first_leg_dist=active_first_leg_dist,
        )

    rng = random.Random(cfg.random_seed)
    all_poi_ids = {p.id for p in work_instance.pois if p.id not in skipped_set}
    reopt_budget = min(2.5, max(0.8, float(time_limit if time_limit is not None else cfg.time_limit_sec) * 0.65))
    deadline = time.perf_counter() + reopt_budget

    # 4a. Weather-Triggered Destroy: gỡ bỏ POI Outdoor vi phạm ngưỡng an toàn W < 0.70
    # Nếu reopt_mode == "keep_next" và có anchor_next_poi_id -> bảo vệ điểm kế tiếp ở vị trí đầu tiên của hậu tố ngày hiện tại
    keep_anchor_id: Optional[int] = None
    if reopt_mode == "keep_next":
        if anchor_next_poi_id is not None and anchor_next_poi_id in suffix_routes[cur_day]:
            keep_anchor_id = anchor_next_poi_id
        elif suffix_routes[cur_day]:
            keep_anchor_id = suffix_routes[cur_day][0]
        # Đưa keep_anchor_id lên đầu hậu tố ngày hiện tại
        if keep_anchor_id is not None and suffix_routes[cur_day] and suffix_routes[cur_day][0] != keep_anchor_id:
            suffix_routes[cur_day] = [keep_anchor_id] + [p for p in suffix_routes[cur_day] if p != keep_anchor_id]

    cur_suf = copy.deepcopy(suffix_routes)
    removed_unsafe: List[str] = []
    if min_out_w > 0.0 and before_sol.feasible:
        for k in range(cur_day, num_days):
            ds_k = before_sol.days[k]
            offset = len(cur_fixed_visits) if k == cur_day else 0
            unsafe_ids = set()
            for v in ds_k.visits[offset:]:
                if k == cur_day and keep_anchor_id is not None and v.poi_id == keep_anchor_id:
                    continue
                if v.environment == "Outdoor" and v.avg_weather < min_out_w:
                    unsafe_ids.add(v.poi_id)
                    removed_unsafe.append(v.poi_name)
            cur_suf[k] = [pid for pid in cur_suf[k] if pid not in unsafe_ids]

    # 4b. Drift-Triggered Feasibility Repair: nếu vỡ kế hoạch (lố giờ / đến muộn) làm ngày hiện tại
    # không còn khả thi, chủ động rút bớt POI vi phạm cửa sổ thời gian (ưu tiên bảo vệ keep_anchor_id nếu còn vào được)
    dropped_drift_ids: List[int] = []
    cur_eval = _eval(cur_suf)
    while not cur_eval.feasible and cur_suf[cur_day]:
        # Nếu đang giữ anchor và còn các điểm phía sau -> chỉ xét rút các điểm phía sau trước!
        droppable_indices = [
            idx_d for idx_d, pid_d in enumerate(cur_suf[cur_day])
            if not (keep_anchor_id is not None and pid_d == keep_anchor_id and len(cur_suf[cur_day]) > 1)
        ]
        best_drop_idx = None
        best_drop_f = -1e18
        for idx_d in droppable_indices:
            cand_suf = copy.deepcopy(cur_suf)
            cand_suf[cur_day].pop(idx_d)
            ev_d = _eval(cand_suf)
            if ev_d.feasible and ev_d.f_score > best_drop_f:
                best_drop_f = ev_d.f_score
                best_drop_idx = idx_d
        if best_drop_idx is not None:
            dropped_drift_ids.append(cur_suf[cur_day].pop(best_drop_idx))
            cur_eval = _eval(cur_suf)
            break
        drop_idx = -1
        for idx_d in droppable_indices:
            pid_d = cur_suf[cur_day][idx_d]
            poi_d = work_instance.poi_map[pid_d]
            if resume_time + poi_d.min_duration > poi_d.close_time + 1e-6:
                drop_idx = idx_d
                break
        if drop_idx == -1:
            drop_idx = min(
                droppable_indices,
                key=lambda ix: work_instance.poi_map[cur_suf[cur_day][ix]].base_score,
            )
        dropped_drift_ids.append(cur_suf[cur_day].pop(drop_idx))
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
                    if k == cur_day and keep_anchor_id is not None and pid == keep_anchor_id:
                        continue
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
                        if k2 == cur_day and keep_anchor_id is not None and pid2 == keep_anchor_id:
                            continue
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
                    start_pos = 1 if (k2 == cur_day and keep_anchor_id is not None and suf[k2] and suf[k2][0] == keep_anchor_id) else 0
                    for pos2 in range(start_pos, len(suf[k2]) + 1):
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
                    start_pos = 1 if (k == cur_day and keep_anchor_id is not None and rk and rk[0] == keep_anchor_id) else 0
                    for pos in range(start_pos, len(rk) + 1):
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

    # Chạy ngay Repair lấp chỗ trống (ưu tiên Indoor trong khung bão & dời POI bị trễ sang ngày sau) + Weather-Swap
    if removed_unsafe or dropped_drift_ids or drift_type != "on_track":
        cur_suf = _repair_suffix(cur_suf)
        cur_eval = _eval(cur_suf)
    cur_suf, cur_eval = _inter_day_weather_swap_and_replace(cur_suf, cur_eval)

    # Nếu vẫn còn POI Outdoor bị thời tiết rất xấu (< 0.72), phá hủy và sửa lại bằng _repair_suffix
    cleaned_suffix = copy.deepcopy(cur_suf)
    dropped_bad = False
    for k in range(cur_day, num_days):
        ds_k = cur_eval.days[k]
        offset = len(cur_fixed_visits) if k == cur_day else 0
        bad_ids = {
            v.poi_id for v in ds_k.visits[offset:]
            if v.avg_weather < 0.72 and not (k == cur_day and keep_anchor_id is not None and v.poi_id == keep_anchor_id)
        }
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

        unlocked_list = [
            (k, pid) for k in range(cur_day, num_days) for pid in cand_suf[k]
            if not (k == cur_day and keep_anchor_id is not None and pid == keep_anchor_id)
        ]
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

    # Tổng hợp báo cáo xử lý lệch tiến độ (Schedule Drift) để hiển thị cho người dùng
    final_future_ids = {
        v.poi_id for k in range(cur_day + 1, num_days) for v in best_sol.days[k].visits
    }
    rescheduled_next = [
        work_instance.poi_map[pid].name
        for pid in dropped_drift_ids
        if pid in final_future_ids and pid in work_instance.poi_map
    ]
    dropped_drift_names = [
        work_instance.poi_map[pid].name
        for pid in dropped_drift_ids
        if pid in work_instance.poi_map
    ]
    best_sol.drift_report = {
        "reopt_mode": reopt_mode,
        "anchored_next_poi": work_instance.poi_map[keep_anchor_id].name if (keep_anchor_id is not None and keep_anchor_id in work_instance.poi_map) else None,
        "drift_type": drift_type,
        "drift_min": drift_min,
        "drift_poi_name": drift_poi_name,
        "resume_time_str": min_to_hhmm(resume_time),
        "resume_from_gps": active_first_leg_time is not None,
        "dropped_infeasible_pois": dropped_drift_names,
        "rescheduled_to_next_days": rescheduled_next,
        "locked_poi_ids": sorted(list(locked_poi_ids)),
    }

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
