"""
app.py
Backend FastAPI cho ứng dụng Web Lập lịch Du lịch Thông minh (PA3 + PA5 + GPS Dynamic Update).
Tái sử dụng trực tiếp lõi tối ưu của Đồ án II tại thư mục `../Test method/`:
  - PA3 (`algo_alns.py`): ALNS + Adaptive Local Search (lập lịch ban đầu tối ưu đa mục tiêu & thời tiết).
  - PA5 (`algo_dynamic_als.py`): Warm-Start Dynamic ALS (cập nhật động theo vị trí GPS & biến động thời tiết).
"""

from __future__ import annotations

import copy
import sys
from datetime import date, datetime, timedelta, timezone

VN_TZ = timezone(timedelta(hours=7))


def _now_vn() -> datetime:
    """Trả về giờ hiện tại theo múi giờ Việt Nam (UTC+7), tránh lệch giờ UTC trên Vercel."""
    return datetime.now(VN_TZ)
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Ưu tiên thư mục `Web/core` độc lập (để deploy Vercel/GitHub riêng), fallback `../Test method`
WEB_DIR = Path(__file__).resolve().parent
CORE_DIR = (WEB_DIR / "core") if (WEB_DIR / "core").is_dir() else (WEB_DIR.parent / "Test method")
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

import config as web_cfg
import api_services
import algo_alns
import algo_dynamic_als
from models import (
    DEFAULT_CATEGORIES,
    POI,
    ProblemInstance,
    Solution,
    TripConfig,
    UserPreferences,
    WeatherModel,
    min_to_hhmm,
)
from timing_solver import compute_reference_values


app = FastAPI(
    title="SmartTrip AI — Lập lịch Du lịch Thông minh (PA3 + PA5 + GPS)",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = WEB_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Lưu phiên làm việc hiện tại để PA5 (Dynamic ALS) có thể Warm-Start ngay từ lịch trình PA3
SESSION_STATE: Dict[str, Any] = {
    "instance": None,
    "base_solution": None,
    "active_solution": None,
    "end_depot": None,
    "weather_source": "",
    "routing_source": "",
}


# =============================================================================
# PYDANTIC SCHEMAS
# =============================================================================
class POIInput(BaseModel):
    id: int = 0
    name: str
    lat: float
    lon: float
    open_time: float = 480.0
    close_time: float = 1080.0
    min_duration: float = 45.0
    max_duration: float = 120.0
    environment: str = "Outdoor"
    categories: List[str] = Field(default_factory=lambda: ["Cảnh quan / Check-in"])
    visibility_dependent: int = 0
    quality_score: float = 0.8
    gmaps_rating: float = 4.4
    gmaps_reviews: int = 1000
    shelter_count: int = 2
    address: str = ""


class PlanRequest(BaseModel):
    depot: POIInput
    end_depot: Optional[POIInput] = None
    pois: List[POIInput]
    start_date: str
    end_date: str
    day_start_hour: float = 8.0
    day_end_hour: float = 20.0
    category_scores: Dict[str, float] = Field(default_factory=dict)
    env_scores: Dict[str, float] = Field(default_factory=lambda: {"Outdoor": 8.0, "Indoor": 7.0, "Mixed": 7.5})
    lambda_1: float = 0.50
    lambda_2: float = 0.30
    lambda_3: float = 0.20
    time_limit_sec: float = web_cfg.DEFAULT_TIME_LIMIT_SEC
    allow_delayed_start: bool = True
    strict_close: bool = True
    client_date: Optional[str] = None
    client_time_min: Optional[float] = None


class PoiWeatherRequest(BaseModel):
    pois: List[POIInput]
    start_date: str
    end_date: str
    day_start_hour: float = 8.0
    day_end_hour: float = 20.0


class DynamicUpdateRequest(BaseModel):
    gps_lat: Optional[float] = None
    gps_lon: Optional[float] = None
    auto_trigger: bool = False  # True nếu gọi từ bộ hẹn giờ tự động
    time_limit_sec: float = 2.0
    visited_poi_ids: Optional[List[int]] = None   # Các POI đã hoàn thành (completed)
    visiting_poi_id: Optional[int] = None         # POI đang tham quan (visiting)
    skipped_poi_ids: Optional[List[int]] = None   # Các POI bỏ qua (skipped)
    sim_time_str: Optional[str] = None            # Tùy chọn giờ mô phỏng "HH:MM" (mặc định None = đồng hồ thực)
    sim_day_idx: Optional[int] = None             # Tùy chọn ngày mô phỏng 0..K-1 (mặc định None = ngày thực)
    reopt_mode: str = "full_gps"                  # "full_gps" (Có - tính lại toàn bộ từ GPS) | "keep_next" (Không - giữ điểm sắp tới, tính lại giờ & điểm sau)
    anchor_next_poi_id: Optional[int] = None      # POI sắp tới cần giữ cố định khi reopt_mode == "keep_next"
    client_date: Optional[str] = None             # Ngày thực tế trên trình duyệt người dùng "YYYY-MM-DD"
    client_time_min: Optional[float] = None       # Giờ thực tế trên trình duyệt (phút từ 00:00)


def _fetch_live_weather_owm_or_openmeteo(lat: float, lon: float) -> Dict[str, Any]:
    """
    Lấy thời tiết THỜI GIAN THỰC tại tọa độ (lat, lon):
      1. Ưu tiên OpenWeatherMap Current Weather API nếu đã cấu hình OWM_API_KEY trong Web/config.py.
      2. Tự động fallback sang Open-Meteo Live Current Weather (miễn phí, dữ liệu thật) nếu chưa có OWM key.
    """
    owm_key = web_cfg.OWM_API_KEY
    if owm_key:
        try:
            resp = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={
                    "lat": round(lat, 5),
                    "lon": round(lon, 5),
                    "appid": owm_key,
                    "units": "metric",
                    "lang": "vi",
                },
                timeout=10,
            )
            resp.raise_for_status()
            d = resp.json()
            main_obj = d.get("main", {})
            wind_obj = d.get("wind", {})
            rain_obj = d.get("rain", {})
            w_arr = d.get("weather", [{}])
            rain_1h = float(rain_obj.get("1h", rain_obj.get("3h", 0.0) / 3.0)) if rain_obj else 0.0
            return {
                "temp_c": float(main_obj.get("temp", 27.0)),
                "feels_like_c": float(main_obj.get("feels_like", main_obj.get("temp", 27.0))),
                "humidity": float(main_obj.get("humidity", 70.0)),
                "rain_mm_h": round(rain_1h, 2),
                "wind_ms": float(wind_obj.get("speed", 3.0)),
                "visibility_m": float(d.get("visibility", 10000.0)),
                "weather_main": w_arr[0].get("main", "Clear"),
                "weather_desc": w_arr[0].get("description", "Ổn định"),
                "source": "OpenWeatherMap (Live)",
                "fetched_at": _now_vn().strftime("%H:%M:%S %d/%m/%Y"),
            }
        except Exception:
            pass

    # Fallback: Open-Meteo Live Current Weather (dữ liệu thật thời gian thực, không cần API key)
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": round(lat, 5),
                "longitude": round(lon, 5),
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,rain,wind_speed_10m,cloud_cover",
                "wind_speed_unit": "ms",
                "timezone": "Asia/Ho_Chi_Minh",
            },
            timeout=10,
        )
        resp.raise_for_status()
        cur = resp.json().get("current", {})
        rain_v = float(cur.get("rain") or 0.0)
        temp_v = float(cur.get("temperature_2m") or 27.0)
        feels_v = float(cur.get("apparent_temperature") or temp_v)
        wind_v = float(cur.get("wind_speed_10m") or 3.0)
        hum_v = float(cur.get("relative_humidity_2m") or 70.0)
        w_main = "Rain" if rain_v > 0.2 else "Clear"
        w_desc = "Có mưa" if rain_v > 0.2 else "Trời quang / ít mây"
        return {
            "temp_c": round(temp_v, 1),
            "feels_like_c": round(feels_v, 1),
            "humidity": round(hum_v, 0),
            "rain_mm_h": round(rain_v, 2),
            "wind_ms": round(wind_v, 1),
            "visibility_m": 10000.0,
            "weather_main": w_main,
            "weather_desc": w_desc,
            "source": "Open-Meteo (Live — chưa có OWM Key)",
            "fetched_at": _now_vn().strftime("%H:%M:%S %d/%m/%Y"),
        }
    except Exception:
        return {
            "temp_c": 27.0,
            "feels_like_c": 28.0,
            "humidity": 70.0,
            "rain_mm_h": 0.0,
            "wind_ms": 3.0,
            "visibility_m": 10000.0,
            "weather_main": "Clear",
            "weather_desc": "Ngoại tuyến (mặc định ổn định)",
            "source": "Offline Fallback",
            "fetched_at": _now_vn().strftime("%H:%M:%S %d/%m/%Y"),
        }


def _classify_live_weather(live: Dict[str, Any]) -> Tuple[str, bool]:
    """Phân loại tình huống thời tiết thực tế & xác định có bất lợi cho hoạt động ngoài trời không."""
    rain = float(live.get("rain_mm_h", 0.0))
    feels = float(live.get("feels_like_c", 27.0))
    wind = float(live.get("wind_ms", 3.0))
    vis = float(live.get("visibility_m", 10000.0))

    if rain >= 10.0:
        return "Mưa dông lớn (mưa + gió + sương mù)", True
    if rain >= 2.0:
        return f"Mưa thực tế ({rain:.1f} mm/h)", True
    if feels >= 38.0:
        return "Nắng nóng cực đoan", True
    if wind >= 11.0 or vis < 1000.0:
        return "Gió mạnh & Sương mù (tầm nhìn kém)", True
    return "Trời quang nắng đẹp (ổn định)", False


# =============================================================================
# HELPERS CHUYỂN ĐỔI DỮ LIỆU
# =============================================================================
def _poi_to_dict(p: POI) -> Dict[str, Any]:
    return {
        "id": p.id,
        "name": p.name,
        "lat": p.lat,
        "lon": p.lon,
        "open_time": p.open_time,
        "close_time": p.close_time,
        "min_duration": p.min_duration,
        "max_duration": p.max_duration,
        "environment": p.environment,
        "categories": list(p.categories),
        "visibility_dependent": p.visibility_dependent,
        "quality_score": round(p.quality_score, 3),
        "gmaps_rating": p.gmaps_rating,
        "gmaps_reviews": p.gmaps_reviews,
        "shelter_count": p.shelter_count,
        "address": p.address,
    }


def _dict_to_poi(d: POIInput, pid: int) -> POI:
    return POI(
        id=pid,
        name=d.name.strip() or f"POI {pid}",
        lat=float(d.lat),
        lon=float(d.lon),
        open_time=float(d.open_time),
        close_time=float(d.close_time),
        min_duration=float(d.min_duration),
        max_duration=float(d.max_duration),
        environment=d.environment if d.environment in ("Outdoor", "Indoor", "Mixed") else "Outdoor",
        categories=list(d.categories) if d.categories else ["Cảnh quan / Check-in"],
        visibility_dependent=int(d.visibility_dependent),
        quality_score=float(d.quality_score),
        gmaps_rating=float(d.gmaps_rating),
        gmaps_reviews=int(d.gmaps_reviews),
        shelter_count=int(d.shelter_count),
        address=d.address,
    )


def _interp_field(recs_sorted: List[Any], attr: str, t_min: float, default: Optional[float] = None) -> Optional[float]:
    """Nội suy tuyến tính một trường thời tiết theo mốc t_min (phút) từ danh sách WeatherRecord đã sắp xếp."""
    valid = [(r.timestamp_min, getattr(r, attr)) for r in recs_sorted if getattr(r, attr) is not None]
    if not valid:
        return default
    if t_min <= valid[0][0]:
        return float(valid[0][1])
    if t_min >= valid[-1][0]:
        return float(valid[-1][1])
    for (t0, v0), (t1, v1) in zip(valid, valid[1:]):
        if t0 <= t_min <= t1:
            if t1 - t0 < 1e-6:
                return float(v0)
            ratio = (t_min - t0) / (t1 - t0)
            return float(v0 + ratio * (v1 - v0))
    return float(valid[-1][1])


def _build_hourly_slots(
    wm: WeatherModel,
    p: POI,
    day_idx: int,
    recs: List[Any],
    day_start_min: float,
    day_end_min: float,
    visit_start: Optional[float] = None,
    visit_end: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Tạo danh sách dự báo thời tiết theo TỪNG GIỜ (cách nhau đúng 1 tiếng: 08:00, 09:00, ..., 20:00),
    nội suy mượt từ bản ghi OpenWeatherMap / mô phỏng.
    """
    recs_sorted = sorted(recs, key=lambda x: x.timestamp_min)
    h_start = max(0, int(day_start_min // 60))
    h_end = min(23, int(day_end_min // 60))
    if h_end < h_start:
        h_end = h_start

    slots: List[Dict[str, Any]] = []
    mid_v = 0.5 * (visit_start + visit_end) if (visit_start is not None and visit_end is not None) else None
    closest_h = int(round(mid_v / 60.0)) if mid_v is not None else None

    for h in range(h_start, h_end + 1):
        t_min = float(h * 60)
        nearest = min(recs_sorted, key=lambda r: abs(r.timestamp_min - t_min)) if recs_sorted else None
        temp_v = _interp_field(recs_sorted, "temp_c", t_min)
        feels_v = _interp_field(recs_sorted, "feels_like_c", t_min)
        hum_v = _interp_field(recs_sorted, "humidity", t_min)
        rain_v = _interp_field(recs_sorted, "rain_mm_h", t_min, 0.0)
        wind_v = _interp_field(recs_sorted, "wind_speed", t_min)
        w_poi = float(wm.point_w(p.id, day_idx, t_min)) if recs_sorted else 1.0
        c_poi = float(wm.point_cond(p.id, day_idx, t_min)) if recs_sorted else 1.0
        cond_lbl = wm.condition_label_at(p.id, day_idx, t_min) if recs_sorted else "Trời quang / Nắng đẹp"
        w_main = nearest.weather_main if nearest else "Clear"
        w_desc = (nearest.weather_desc or nearest.weather_main) if nearest else "Ổn định"
        src = nearest.source if nearest else "Simulated"

        is_active = False
        if visit_start is not None and visit_end is not None:
            if (t_min <= visit_end and t_min + 60.0 > visit_start) or (closest_h is not None and h == closest_h):
                is_active = True

        slots.append({
            "time_str": f"{h:02d}:00",
            "timestamp_min": t_min,
            "temp_c": round(temp_v, 1) if temp_v is not None else None,
            "feels_like_c": round(feels_v, 1) if feels_v is not None else None,
            "humidity": round(hum_v, 0) if hum_v is not None else None,
            "rain_mm_h": round(max(0.0, rain_v), 2) if rain_v is not None else 0.0,
            "wind_ms": round(max(0.0, wind_v), 1) if wind_v is not None else None,
            "weather_main": w_main,
            "weather_desc": w_desc,
            "w_val": round(w_poi, 2),
            "c_val": round(c_poi, 2),
            "condition_label": cond_lbl,
            "source": src,
            "is_visit_slot": is_active,
        })
    return slots


def _build_poi_weather_forecast(inst: ProblemInstance) -> List[Dict[str, Any]]:
    """
    Tổng hợp dự báo thời tiết theo TỪNG GIỜ (cách nhau 1 tiếng) RIÊNG CHO TỪNG POI
    trên từng ngày của chuyến đi, tính W_{i,t} theo đúng môi trường của từng POI.
    """
    wm = inst.weather_model
    cfg = inst.config
    trip_dates = cfg.trip_dates()
    days_forecast: List[Dict[str, Any]] = []

    for k in range(cfg.num_days):
        pois_out = []
        for p in inst.pois:
            recs = wm.records_by_poi_day.get((p.id, k), [])
            slots = _build_hourly_slots(wm, p, k, recs, cfg.day_start_min, cfg.day_end_min)
            pois_out.append({
                "poi_id": p.id,
                "poi_name": p.name,
                "environment": p.environment,
                "lat": round(p.lat, 4),
                "lon": round(p.lon, 4),
                "slots": slots,
            })

        days_forecast.append({
            "day_idx": k,
            "day_number": k + 1,
            "day_date": trip_dates[k].strftime("%d/%m/%Y"),
            "pois": pois_out,
        })

    return days_forecast


def _build_schedule_weather_forecast(inst: ProblemInstance, sol: Solution) -> List[Dict[str, Any]]:
    """
    Dự báo thời tiết THEO LỊCH TRÌNH: hiển thị ĐẦY ĐỦ từng POI đã xếp theo đúng thứ tự (#1 -> #m)
    trong mỗi ngày, kèm thời tiết tại đúng khung giờ tham quan và dải dự báo cách nhau 1 tiếng.
    """
    wm = inst.weather_model
    cfg = inst.config
    days_out: List[Dict[str, Any]] = []

    for ds in sol.days:
        k = ds.day_idx
        visits_weather = []
        for idx, v in enumerate(ds.visits, start=1):
            p = inst.poi_map.get(v.poi_id)
            if p is None:
                continue
            recs = sorted(wm.records_by_poi_day.get((p.id, k), []), key=lambda x: x.timestamp_min)
            mid_t = 0.5 * (v.start_time + v.depart_time)
            nearest_rec = min(recs, key=lambda x: abs(x.timestamp_min - mid_t)) if recs else None
            slots = _build_hourly_slots(
                wm, p, k, recs, cfg.day_start_min, cfg.day_end_min,
                visit_start=v.start_time, visit_end=v.depart_time,
            )

            visits_weather.append({
                "order": idx,
                "poi_id": v.poi_id,
                "poi_name": v.poi_name,
                "environment": v.environment,
                "lat": round(p.lat, 4),
                "lon": round(p.lon, 4),
                "start_str": min_to_hhmm(v.start_time),
                "depart_str": min_to_hhmm(v.depart_time),
                "duration_min": round(v.duration, 0),
                "avg_weather": round(v.avg_weather, 2),
                "avg_condition": round(getattr(v, "avg_condition", 1.0), 2),
                "condition_label": getattr(v, "condition_label", "Trời quang / Nắng đẹp"),
                "visit_temp_c": round(nearest_rec.temp_c, 1) if (nearest_rec and nearest_rec.temp_c is not None) else None,
                "visit_rain_mm_h": round(nearest_rec.rain_mm_h, 2) if (nearest_rec and nearest_rec.rain_mm_h is not None) else 0.0,
                "visit_wind_ms": round(nearest_rec.wind_speed, 1) if (nearest_rec and nearest_rec.wind_speed is not None) else None,
                "visit_weather_main": nearest_rec.weather_main if nearest_rec else "Clear",
                "visit_desc": (nearest_rec.weather_desc or nearest_rec.weather_main) if nearest_rec else "Ổn định",
                "slots": slots,
            })

        days_out.append({
            "day_idx": k,
            "day_number": k + 1,
            "day_date": ds.day_date.strftime("%d/%m/%Y"),
            "visits": visits_weather,
        })

    return days_out


def _serialize_solution(
    inst: ProblemInstance,
    sol: Solution,
    weather_source: str,
    routing_source: str,
    locked_poi_ids: Optional[set] = None,
    gps_info: Optional[Dict[str, Any]] = None,
    diff_info: Optional[Dict[str, Any]] = None,
    end_depot: Optional[POI] = None,
    visited_poi_ids: Optional[set] = None,
    visiting_poi_id: Optional[int] = None,
) -> Dict[str, Any]:
    locked_poi_ids = locked_poi_ids or set()
    visited_poi_ids = visited_poi_ids or set()
    ret_depot = end_depot if end_depot is not None else inst.depot
    days_out: List[Dict[str, Any]] = []

    for ds in sol.days:
        visits_out = []
        waypoints: List[Tuple[float, float]] = [(inst.depot.lat, inst.depot.lon)]
        for v in ds.visits:
            poi = inst.poi_map.get(v.poi_id)
            lat = poi.lat if poi else inst.depot.lat
            lon = poi.lon if poi else inst.depot.lon
            waypoints.append((lat, lon))
            if v.poi_id in visited_poi_ids:
                v_status = "completed"
            elif visiting_poi_id is not None and v.poi_id == visiting_poi_id:
                v_status = "visiting"
            elif v.poi_id in locked_poi_ids:
                v_status = "completed"
            else:
                v_status = "pending"
            recs_v = inst.weather_model.records_by_poi_day.get((v.poi_id, ds.day_idx), [])
            mid_v = 0.5 * (v.start_time + v.depart_time)
            near_v = min(recs_v, key=lambda r: abs(r.timestamp_min - mid_v)) if recs_v else None
            visits_out.append({
                "poi_id": v.poi_id,
                "poi_name": v.poi_name,
                "environment": v.environment,
                "lat": lat,
                "lon": lon,
                "arrival_min": round(v.arrival_time, 1),
                "arrival_str": min_to_hhmm(v.arrival_time),
                "wait_min": round(v.wait_time, 1),
                "start_min": round(v.start_time, 1),
                "start_str": min_to_hhmm(v.start_time),
                "duration_min": round(v.duration, 1),
                "depart_min": round(v.depart_time, 1),
                "depart_str": min_to_hhmm(v.depart_time),
                "avg_weather": round(v.avg_weather, 3),
                "avg_condition": round(getattr(v, "avg_condition", 1.0), 2),
                "condition_label": getattr(v, "condition_label", "Trời quang / Nắng đẹp"),
                "weather_main": near_v.weather_main if near_v else "Clear",
                "weather_desc": (near_v.weather_desc or near_v.weather_main) if near_v else "",
                "weather_rain_mm_h": round(near_v.rain_mm_h, 2) if (near_v and near_v.rain_mm_h is not None) else 0.0,
                "experience": round(v.experience, 2),
                "travel_dist_km": round(v.travel_dist_from_prev, 2),
                "travel_time_min": round(v.travel_time_from_prev, 1),
                "locked": v.poi_id in locked_poi_ids,
                "status": v_status,
            })

        road_coords: List[List[float]] = []
        ret_dist_km = ds.return_dist
        ret_time_min = ds.return_time
        ret_time_str = min_to_hhmm(ds.return_depot_time)
        if ds.visits:
            waypoints.append((ret_depot.lat, ret_depot.lon))
            if end_depot is not None:
                last_v = ds.visits[-1]
                last_p = inst.poi_map.get(last_v.poi_id)
                if last_p:
                    ret_dist_km = api_services.haversine_km(last_p.lat, last_p.lon, ret_depot.lat, ret_depot.lon) * 1.25
                    ret_time_min = max(5.0, (ret_dist_km / 28.0) * 60.0)
                    ret_time_str = min_to_hhmm(last_v.depart_time + ret_time_min)
            try:
                poly = api_services.fetch_full_day_road_geometry(waypoints)
                road_coords = [[round(pt[0], 6), round(pt[1], 6)] for pt in poly]
            except Exception:
                road_coords = [[round(pt[0], 6), round(pt[1], 6)] for pt in waypoints]

        days_out.append({
            "day_idx": ds.day_idx,
            "day_number": ds.day_idx + 1,
            "day_date": ds.day_date.strftime("%d/%m/%Y"),
            "day_date_iso": ds.day_date.isoformat(),
            "depart_str": min_to_hhmm(ds.depart_depot_time),
            "return_str": ret_time_str,
            "return_dist_km": round(ret_dist_km, 2),
            "return_time_min": round(ret_time_min, 1),
            "z1": round(ds.z1, 2),
            "z2": round(ds.z2, 2),
            "z3": round(ds.z3, 1),
            "visits": visits_out,
            "road_coords": road_coords,
        })

    visited_ids = {v.poi_id for d in sol.days for v in d.visits}
    unvisited_pois = [
        {"id": p.id, "name": p.name, "environment": p.environment, "lat": p.lat, "lon": p.lon}
        for p in inst.pois
        if p.id not in visited_ids
    ]

    return {
        "algo_name": sol.algo_name,
        "feasible": sol.feasible,
        "summary": {
            "z1": round(sol.z1, 2),
            "z2": round(sol.z2, 2),
            "z3": round(sol.z3, 1),
            "f_score": round(sol.f_score, 4),
            "avg_weather": round(sol.avg_weather, 3),
            "visited_count": sol.visited_count,
            "total_pois": len(inst.pois),
            "runtime_sec": round(sol.runtime_sec, 2),
            "notes": sol.notes,
        },
        "depot": _poi_to_dict(inst.depot),
        "end_depot": _poi_to_dict(ret_depot),
        "days": days_out,
        "unvisited_pois": unvisited_pois,
        "weather_source": weather_source,
        "routing_source": routing_source,
        "schedule_weather": _build_schedule_weather_forecast(inst, sol),
        "poi_weather": _build_poi_weather_forecast(inst),
        "gps_info": gps_info,
        "diff_info": diff_info,
    }


# =============================================================================
# ENDPOINTS
# =============================================================================
@app.get("/")
def serve_home():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/presets")
def get_presets():
    h_depot, h_pois = api_services.get_default_hanoi_dataset()
    d_depot, d_pois = api_services.get_danang_quangnam_30_dataset()
    today = date.today()
    return {
        "categories": DEFAULT_CATEGORIES,
        "weather_events": algo_dynamic_als.DYNAMIC_WEATHER_PRESETS,
        "default_start_date": today.isoformat(),
        "default_end_date": (today + timedelta(days=2)).isoformat(),
        "presets": {
            "hanoi": {
                "label": "Hà Nội (14 điểm nổi bật)",
                "depot": _poi_to_dict(h_depot),
                "pois": [_poi_to_dict(p) for p in h_pois],
            },
            "danang": {
                "label": "Đà Nẵng – Hội An (30 điểm)",
                "depot": _poi_to_dict(d_depot),
                "pois": [_poi_to_dict(p) for p in d_pois],
            },
        },
    }


@app.get("/api/search-poi")
def search_poi(
    q: str = Query(..., min_length=2),
    lat: Optional[float] = Query(None),
    lon: Optional[float] = Query(None),
):
    q_clean = q.strip()
    raw: List[Dict[str, Any]] = []

    # Ưu tiên tìm kiếm quanh tọa độ khu vực đang chọn (tránh ra quán tên "Hanoi..." ở Đức/châu Âu!)
    in_vn = (lat is None or lon is None) or (8.0 <= lat <= 24.5 and 101.5 <= lon <= 110.5)
    try:
        nom_params: Dict[str, Any] = {
            "q": q_clean,
            "format": "json",
            "limit": 8,
            "addressdetails": 1,
            "accept-language": "vi,en",
        }
        if in_vn:
            nom_params["countrycodes"] = "vn"
        if lat is not None and lon is not None:
            nom_params["viewbox"] = f"{lon - 0.5:.4f},{lat + 0.5:.4f},{lon + 0.5:.4f},{lat - 0.5:.4f}"
        resp = requests.get(
            "https://nominatim.openstreetmap.org/search",
            params=nom_params,
            headers=api_services.OSM_HEADERS,
            timeout=10,
        )
        resp.raise_for_status()
        for item in resp.json():
            display = item.get("display_name", "")
            short_name = item.get("name") or display.split(",")[0].strip()
            raw.append({
                "name": short_name,
                "display_name": display,
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "category": item.get("class", ""),
                "type": item.get("type", ""),
            })
    except Exception:
        pass

    # Fallback 1: Photon (Komoot OSM) kèm User-Agent hợp lệ & ưu tiên khoảng cách gần (lat, lon)
    ua_headers = {"User-Agent": "SmartTripAI/1.0 (+https://smarttrip-ai-seven.vercel.app)"}
    if not raw:
        try:
            ph_params: Dict[str, Any] = {"q": q_clean, "limit": 8}
            if lat is not None and lon is not None:
                ph_params["lat"] = round(lat, 4)
                ph_params["lon"] = round(lon, 4)
            resp = requests.get("https://photon.komoot.io/api/", params=ph_params, headers=ua_headers, timeout=8)
            resp.raise_for_status()
            feats = resp.json().get("features", [])
            for ft in feats:
                props = ft.get("properties", {})
                coords = ft.get("geometry", {}).get("coordinates", [])
                if len(coords) < 2:
                    continue
                if in_vn and props.get("countrycode", "").upper() not in ("", "VN"):
                    continue
                name = props.get("name") or props.get("street") or q_clean
                addr_parts = [
                    props.get("name"),
                    props.get("street"),
                    props.get("district"),
                    props.get("city"),
                    props.get("state"),
                    props.get("country"),
                ]
                raw.append({
                    "name": name,
                    "display_name": ", ".join([str(x) for x in addr_parts if x]),
                    "lat": float(coords[1]),
                    "lon": float(coords[0]),
                    "category": props.get("osm_key", ""),
                    "type": props.get("osm_value", ""),
                })
        except Exception:
            pass

    # Fallback 2: ArcGIS World Geocoder (hỗ trợ tìm kiếm tiếng Việt rất tốt)
    if not raw:
        try:
            arc_params: Dict[str, Any] = {
                "SingleLine": q_clean,
                "f": "json",
                "maxLocations": 8,
                "outFields": "PlaceName,Place_addr,Type",
            }
            if in_vn:
                arc_params["countryCode"] = "VNM"
            if lat is not None and lon is not None:
                arc_params["location"] = f"{lon:.4f},{lat:.4f}"
            resp = requests.get(
                "https://geocode.arcgis.com/arcgis/rest/services/World/GeocodeServer/findAddressCandidates",
                params=arc_params,
                headers=ua_headers,
                timeout=8,
            )
            resp.raise_for_status()
            for cand in resp.json().get("candidates", []):
                loc = cand.get("location", {})
                attrs = cand.get("attributes", {})
                if "x" not in loc or "y" not in loc:
                    continue
                raw.append({
                    "name": attrs.get("PlaceName") or cand.get("address") or q_clean,
                    "display_name": attrs.get("Place_addr") or cand.get("address") or q_clean,
                    "lat": float(loc["y"]),
                    "lon": float(loc["x"]),
                    "category": "amenity",
                    "type": (attrs.get("Type") or "").lower(),
                })
        except Exception:
            pass

    if lat is not None and lon is not None and raw:
        raw.sort(key=lambda it: api_services.haversine_km(lat, lon, it["lat"], it["lon"]))

    results = []
    for item in raw:
        env, cats, vis_dep = api_services.infer_poi_defaults_from_osm(
            item.get("category", item.get("osm_class", "")),
            item.get("type", item.get("osm_type", "")),
        )
        results.append({
            "name": item.get("name", q_clean),
            "lat": float(item["lat"]),
            "lon": float(item["lon"]),
            "address": item.get("display_name", ""),
            "environment": env,
            "categories": cats,
            "visibility_dependent": vis_dep,
            "open_time": 480.0,
            "close_time": 1080.0,
            "min_duration": 45.0,
            "max_duration": 120.0,
            "quality_score": 0.80,
            "gmaps_rating": 4.4,
            "gmaps_reviews": 500,
            "shelter_count": 2,
        })
    return {"results": results}


@app.get("/api/route-nav")
def route_nav(
    from_lat: float = Query(...),
    from_lon: float = Query(...),
    to_lat: float = Query(...),
    to_lon: float = Query(...),
):
    """Lấy tuyến dẫn đường thực tế (OSRM) từ vị trí GPS hiện tại tới điểm POI tiếp theo."""
    try:
        url = (
            f"https://router.project-osrm.org/route/v1/driving/"
            f"{from_lon:.6f},{from_lat:.6f};{to_lon:.6f},{to_lat:.6f}"
        )
        resp = requests.get(
            url,
            params={"overview": "full", "geometries": "geojson", "steps": "false"},
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
        routes = data.get("routes", [])
        if routes:
            rt = routes[0]
            coords = [[round(c[1], 6), round(c[0], 6)] for c in rt["geometry"]["coordinates"]]
            return {
                "coords": coords,
                "distance_km": round(rt["distance"] / 1000.0, 2),
                "duration_min": round(rt["duration"] / 60.0, 1),
                "source": "OSRM",
            }
    except Exception:
        pass

    dist_km = api_services.haversine_km(from_lat, from_lon, to_lat, to_lon) * 1.25
    return {
        "coords": [[from_lat, from_lon], [to_lat, to_lon]],
        "distance_km": round(dist_km, 2),
        "duration_min": round(max(2.0, (dist_km / 28.0) * 60.0), 1),
        "source": "Haversine",
    }


@app.post("/api/poi-enrich")
def enrich_poi(poi: POIInput):
    """
    Lấy đánh giá Google Maps thật (Q_i, rating, reviews) qua SerpAPI (nếu đã cấu hình SERPAPI_KEY)
    và đếm số điểm trú tránh (shelter_count) từ OpenStreetMap cho 1 POI người dùng vừa thêm.
    """
    qi, rating, reviews, rating_src = api_services.fetch_serpapi_qi(
        name=poi.name,
        lat=poi.lat,
        lon=poi.lon,
        api_key=web_cfg.SERPAPI_KEY,
        address=poi.address,
    )
    shelter_cnt, shelter_src = api_services.fetch_shelter_count_osm(poi.lat, poi.lon, radius_m=200.0)
    return {
        "quality_score": round(qi, 3),
        "gmaps_rating": round(rating, 2),
        "gmaps_reviews": int(reviews),
        "rating_source": rating_src,
        "shelter_count": int(shelter_cnt),
        "shelter_source": shelter_src,
    }


@app.post("/api/poi-weather")
def preview_poi_weather(req: PoiWeatherRequest):
    """Lấy ngay dự báo thời tiết theo khung giờ cho danh sách POI (hoặc POI vừa tìm/thêm) trong các ngày du lịch."""
    if not req.pois:
        return {"weather_forecast": [], "weather_source": ""}

    today = date.today()
    try:
        s_date = max(today, date.fromisoformat(req.start_date))
        e_date = max(s_date, date.fromisoformat(req.end_date))
    except ValueError:
        s_date = today
        e_date = today + timedelta(days=2)
    if (e_date - s_date).days > 14:
        e_date = s_date + timedelta(days=14)

    pois = [_dict_to_poi(p, idx) for idx, p in enumerate(req.pois, start=1)]
    cfg = TripConfig(
        start_date=s_date,
        end_date=e_date,
        day_start_min=float(req.day_start_hour) * 60.0,
        day_end_min=float(req.day_end_hour) * 60.0,
        dt=web_cfg.DEFAULT_DT_MIN,
    )
    weather_recs, weather_src = api_services.fetch_weather_for_pois(pois, cfg, web_cfg.OWM_API_KEY)
    wm = WeatherModel(pois, cfg, weather_recs)
    dummy_inst = ProblemInstance(
        depot=pois[0],
        pois=pois,
        dist_matrix=None,
        time_matrix=None,
        weather_model=wm,
        config=cfg,
        preferences=UserPreferences(),
    )
    return {
        "poi_weather": _build_poi_weather_forecast(dummy_inst),
        "weather_source": weather_src,
    }


@app.post("/api/plan")
def create_plan(req: PlanRequest):
    if not req.pois:
        raise HTTPException(status_code=400, detail="Vui lòng chọn ít nhất 1 địa điểm tham quan (POI).")

    try:
        s_date = date.fromisoformat(req.start_date)
        e_date = date.fromisoformat(req.end_date)
    except ValueError:
        raise HTTPException(status_code=400, detail="Định dạng ngày không hợp lệ (YYYY-MM-DD).")

    now_dt = _now_vn()
    today = now_dt.date()
    if req.client_date:
        try:
            today = date.fromisoformat(req.client_date)
        except ValueError:
            pass
    real_now_min = float(req.client_time_min) if req.client_time_min is not None else float(now_dt.hour * 60 + now_dt.minute)

    # Không cho phép lập lịch trình cho ngày trong quá khứ
    if s_date < today:
        raise HTTPException(
            status_code=400,
            detail=f"Không thể lập lịch trình cho ngày trong quá khứ ({s_date.strftime('%d/%m/%Y')} < hôm nay {today.strftime('%d/%m/%Y')}).",
        )

    if e_date < s_date:
        e_date = s_date
    if (e_date - s_date).days > 14:
        e_date = s_date + timedelta(days=14)

    day_start_min = float(req.day_start_hour) * 60.0
    day_end_min = float(req.day_end_hour) * 60.0
    if day_end_min <= day_start_min + 30.0:
        raise HTTPException(status_code=400, detail="Giờ kết thúc phải lớn hơn giờ bắt đầu ít nhất 30 phút.")

    # Nếu bắt đầu từ hôm nay và hiện tại đã quá giờ kết thúc của chuyến 1 ngày -> báo lỗi rõ ràng
    if s_date == today and e_date == today and real_now_min >= day_end_min - 20.0:
        raise HTTPException(
            status_code=400,
            detail=f"Hiện tại ({min_to_hhmm(real_now_min)}) đã gần hết khung giờ kết thúc ({min_to_hhmm(day_end_min)}). Vui lòng chọn từ ngày mai hoặc tăng giờ kết thúc.",
        )

    depot = _dict_to_poi(req.depot, 0)
    end_depot = _dict_to_poi(req.end_depot, 0) if req.end_depot is not None else None
    pois = [_dict_to_poi(p, idx) for idx, p in enumerate(req.pois, start=1)]

    prefs = UserPreferences(
        category_scores=req.category_scores or UserPreferences().category_scores,
        env_scores=req.env_scores or {"Outdoor": 8.0, "Indoor": 7.0, "Mixed": 7.5},
    )

    # Nếu chỉ đi 1 ngày hôm nay, nâng trực tiếp day_start_min lên >= giờ hiện tại
    eff_day_start = day_start_min
    if s_date == today and e_date == today and real_now_min > day_start_min:
        eff_day_start = min(day_end_min - 20.0, float(((int(real_now_min) + 4) // 5) * 5))

    cfg = TripConfig(
        start_date=s_date,
        end_date=e_date,
        day_start_min=eff_day_start,
        day_end_min=day_end_min,
        dt=web_cfg.DEFAULT_DT_MIN,
        strict_close=req.strict_close,
        allow_delayed_start=req.allow_delayed_start,
        lambda_1=max(0.0, float(req.lambda_1)),
        lambda_2=max(0.0, float(req.lambda_2)),
        lambda_3=max(0.0, float(req.lambda_3)),
        ref_mode="auto_nadir",
        time_limit_sec=max(1.0, min(20.0, float(req.time_limit_sec))),
        random_seed=web_cfg.DEFAULT_SEED,
    )

    # Áp dụng đánh giá Google Maps đã cache hoặc gọi SerpAPI (nếu đã cấu hình SERPAPI_KEY)
    api_services.apply_cached_ratings_to_pois(pois)
    if web_cfg.SERPAPI_KEY:
        for p in pois:
            if p.gmaps_reviews == 500:
                qi, rating, reviews, _ = api_services.fetch_serpapi_qi(
                    p.name, p.lat, p.lon, web_cfg.SERPAPI_KEY, address=p.address
                )
                p.quality_score = qi
                p.gmaps_rating = rating
                p.gmaps_reviews = reviews

    for p in pois:
        p.user_pref_score = prefs.compute_ui(p)
        p.base_score = cfg.p_max * (cfg.lambda_u * p.user_pref_score + cfg.lambda_q * p.quality_score)

    nodes = [depot] + pois
    dist_mat, time_mat, routing_src = api_services.fetch_distance_time_matrix(nodes)
    weather_recs, weather_src = api_services.fetch_weather_for_pois(pois, cfg, web_cfg.OWM_API_KEY)
    wm = WeatherModel(pois, cfg, weather_recs)

    inst = ProblemInstance(
        depot=depot,
        pois=pois,
        dist_matrix=dist_mat,
        time_matrix=time_mat,
        weather_model=wm,
        config=cfg,
        preferences=prefs,
    )
    z1_r, z2_r, z3_r = compute_reference_values(inst)
    # Đảm bảo khi GPS/Khách sạn ở ngoại thành xa trung tâm, chi phí chặng đầu không chặn mất việc chèn POI
    avg_depot_rt = float(sum(dist_mat[0, i] + dist_mat[i, 0] for i in range(1, len(nodes))) / max(1, len(pois)))
    min_safe_z2_ref = max(z2_r, avg_depot_rt * cfg.num_days * 3.0, 40.0)
    if min_safe_z2_ref > z2_r:
        inst.config.z2_ref = round(min_safe_z2_ref, 2)
        inst.config.ref_mode = "manual"

    # Chạy Phương án 3 (ALNS + Adaptive Local Search)
    sol = algo_alns.solve(inst, time_limit=cfg.time_limit_sec)

    # Nếu là chuyến nhiều ngày bắt đầu từ HÔM NAY và giờ thực tế đã qua day_start_min:
    # Đảm bảo Ngày 1 KHÔNG có điểm nào xếp trước thời điểm hiện tại (real_now_min)
    if s_date == today and cfg.num_days > 1 and real_now_min > day_start_min:
        start_from_now = float(((int(real_now_min) + 4) // 5) * 5)
        has_past_visit = any(v.start_time < start_from_now - 1e-6 for v in sol.days[0].visits)
        if has_past_visit:
            # Gỡ các điểm quá khứ ở Ngày 1 và tái tối ưu nhanh từ start_from_now (Ngày 2..K giữ nguyên 08:00)
            from timing_solver import solve_day_timing
            sol_clean = copy.deepcopy(sol)
            sol_clean.days[0] = solve_day_timing(
                inst, day_idx=0, route_ids=[], resume_node=0, resume_time=start_from_now, weather_align=False
            )
            sol = algo_dynamic_als.solve(
                instance=inst,
                base_solution=sol_clean,
                current_day_idx=0,
                current_time_min=start_from_now,
                simulate_storm=False,
                time_limit=min(1.5, cfg.time_limit_sec * 0.5),
            )
            sol.algo_name = "PA3: ALNS + ALS"

    SESSION_STATE["instance"] = inst
    SESSION_STATE["base_solution"] = copy.deepcopy(sol)
    SESSION_STATE["active_solution"] = copy.deepcopy(sol)
    SESSION_STATE["end_depot"] = end_depot
    SESSION_STATE["weather_source"] = weather_src
    SESSION_STATE["routing_source"] = routing_src

    return _serialize_solution(inst, sol, weather_src, routing_src, end_depot=end_depot)


def _detect_future_forecast_degradation(
    inst: ProblemInstance,
    base_sol: Solution,
    fresh_wm: WeatherModel,
    cur_day_idx: int,
    cur_time_min: float,
    visited_set: set,
    visiting_poi_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Quét TẤT CẢ các POI chưa kết thúc — bao gồm:
      1. Điểm A ĐANG tham quan (start_time <= cur_time_min < depart_time, hoặc poi_id == visiting_poi_id):
         kiểm tra phần thời gian CÒN LẠI [cur_time_min, depart_time] từng mốc 15p để phát hiện sớm
         nếu 30p-1 tiếng nữa tại chính điểm A thời tiết chuyển xấu!
      2. Các điểm phía sau chưa đi ở ngày hiện tại và các ngày kế tiếp (kể cả khi chuyến đi chưa bắt đầu).
    """
    affected: List[Dict[str, Any]] = []
    for ds in base_sol.days:
        k = ds.day_idx
        if k < cur_day_idx:
            continue
        for v in ds.visits:
            if v.poi_id in visited_set:
                continue
            if v.environment == "Indoor":
                continue

            is_in_progress = (
                (visiting_poi_id is not None and v.poi_id == visiting_poi_id and k == cur_day_idx)
                or (k == cur_day_idx and cur_time_min >= 0.0 and v.start_time <= cur_time_min < v.depart_time - 5.0)
            )
            # Bỏ qua điểm đã kết thúc hoàn toàn trong ngày hiện tại
            if not is_in_progress and k == cur_day_idx and cur_time_min >= 0.0 and v.depart_time <= cur_time_min + 1e-6:
                continue

            w_old = float(v.avg_weather)
            c_old = float(getattr(v, "avg_condition", 1.0))

            check_start = max(v.start_time, cur_time_min) if is_in_progress else v.start_time
            check_dur = max(15.0, v.depart_time - check_start)
            w_new = float(fresh_wm.avg_w(v.poi_id, k, check_start, check_dur))
            c_new = float(fresh_wm.avg_cond(v.poi_id, k, check_start, check_dur))

            # Với điểm đang tham quan A, soi thêm từng mốc 15p trong phần thời gian còn lại
            # để bắt đúng tình huống "đang ở A, 1 tiếng nữa A mới mưa"!
            bad_at_min: Optional[float] = None
            min_w_rem = w_new
            min_c_rem = c_new
            if is_in_progress:
                t_probe = check_start
                while t_probe <= v.depart_time - 1e-6:
                    wp = float(fresh_wm.point_w(v.poi_id, k, t_probe))
                    cp = float(fresh_wm.point_cond(v.poi_id, k, t_probe))
                    if wp < min_w_rem:
                        min_w_rem = wp
                    if cp < min_c_rem:
                        min_c_rem = cp
                    if bad_at_min is None and (wp < 0.75 or cp <= 0.82 or (w_old - wp >= 0.15)):
                        bad_at_min = t_probe
                    t_probe += 15.0

            degraded = (
                (w_new < 0.75 and (w_old - w_new >= 0.08 or w_old >= 0.75))
                or (w_old - w_new >= 0.15)
                or (c_old - c_new >= 0.15)
                or (is_in_progress and bad_at_min is not None and (min_w_rem < 0.75 or (c_old - min_c_rem >= 0.15)))
            )
            if degraded:
                probe_t = bad_at_min if bad_at_min is not None else (check_start + 0.5 * check_dur)
                recs = fresh_wm.records_by_poi_day.get((v.poi_id, k), [])
                near = min(recs, key=lambda r: abs(r.timestamp_min - probe_t)) if recs else None
                cond_lbl = fresh_wm.condition_label_at(v.poi_id, k, probe_t)
                affected.append({
                    "poi_id": v.poi_id,
                    "poi_name": v.poi_name,
                    "environment": v.environment,
                    "day_number": k + 1,
                    "day_date": ds.day_date.strftime("%d/%m/%Y"),
                    "time_range": f"{min_to_hhmm(v.start_time)}–{min_to_hhmm(v.depart_time)}",
                    "in_progress": is_in_progress,
                    "bad_at_str": min_to_hhmm(bad_at_min) if bad_at_min is not None else None,
                    "w_old": round(w_old, 2),
                    "w_new": round(min(w_new, min_w_rem), 2),
                    "c_old": round(c_old, 2),
                    "c_new": round(min(c_new, min_c_rem), 2),
                    "new_desc": (near.weather_desc or cond_lbl) if near else cond_lbl,
                    "new_rain_mm_h": round(float(near.rain_mm_h or 0.0), 2) if near else 0.0,
                })
    return affected


@app.post("/api/check-alerts")
def check_live_alerts(req: DynamicUpdateRequest):
    """
    Kiểm tra nhanh biến động thời tiết trực tuyến & độ lệch GPS so với lịch trình hiện tại
    để giao diện hiện hộp thoại hỏi người dùng (Có / Không) trước khi chạy PA5.
    """
    inst: Optional[ProblemInstance] = SESSION_STATE.get("instance")
    base_sol: Optional[Solution] = SESSION_STATE.get("active_solution") or SESSION_STATE.get("base_solution")
    if inst is None or base_sol is None:
        return {"has_alert": False, "weather_changed": False, "gps_mismatch": False}

    q_lat = float(req.gps_lat) if req.gps_lat is not None else inst.depot.lat
    q_lon = float(req.gps_lon) if req.gps_lon is not None else inst.depot.lon
    live_weather = _fetch_live_weather_owm_or_openmeteo(q_lat, q_lon)
    event_label, is_adverse = _classify_live_weather(live_weather)

    now_dt = _now_vn()
    today_d = now_dt.date()
    if req.client_date:
        try:
            today_d = date.fromisoformat(req.client_date)
        except ValueError:
            pass
    delta_days = (today_d - inst.config.start_date).days
    real_now_min = float(req.client_time_min) if req.client_time_min is not None else float(now_dt.hour * 60 + now_dt.minute)
    if req.sim_time_str:
        try:
            hh, mm = req.sim_time_str.strip().split(":")
            real_now_min = float(int(hh) * 60 + int(mm))
        except Exception:
            pass

    # Nếu chuyến đi đã KẾT THÚC (delta_days >= num_days) -> không cảnh báo.
    # Nếu chuyến đi CHƯA BẮT ĐẦU (delta_days < 0, VD hôm nay 2/1, đi 5/1->10/1):
    #   KHÔNG báo trễ GPS, KHÔNG kiểm tra live hôm nay, NHƯNG VẪN cập nhật dự báo mới nhất cho toàn bộ các ngày 5/1->10/1!
    is_before_trip = req.sim_day_idx is None and delta_days < 0
    if req.sim_day_idx is None and delta_days >= inst.config.num_days:
        return {
            "has_alert": False,
            "trip_phase": "after",
            "weather_changed": False,
            "forecast_changed": False,
            "affected_future_pois": [],
            "weather_event": event_label,
            "live_weather": live_weather,
            "gps_mismatch": False,
            "mismatch_type": None,
            "mismatch_poi_id": None,
            "mismatch_poi_name": None,
            "mismatch_detail": "",
            "effective_time_str": min_to_hhmm(real_now_min),
        }

    cur_day_idx = 0 if is_before_trip else (
        max(0, min(inst.config.num_days - 1, int(req.sim_day_idx))) if req.sim_day_idx is not None else delta_days
    )
    scan_time_min = -1.0 if is_before_trip else real_now_min

    visited_set = set(req.visited_poi_ids or [])
    visiting_id = None if is_before_trip else req.visiting_poi_id
    day_visits = base_sol.days[cur_day_idx].visits if cur_day_idx < len(base_sol.days) else []

    # Chỉ xét thời tiết live tức thời khi đang trong chuyến đi
    has_outdoor_remaining = (not is_before_trip) and any(
        v.environment == "Outdoor" and v.poi_id not in visited_set
        for v in day_visits
    )
    weather_changed = bool(is_adverse and has_outdoor_remaining)

    # Làm mới dự báo thời tiết theo thời gian thực cho TẤT CẢ các POI từ OpenWeatherMap
    # - Trước chuyến đi (VD 2/1 kiểm tra cho 5/1->10/1): quét tất cả các ngày Ngày 1..K
    # - Trong chuyến đi (VD 5/1 đang ở điểm A): quét cả phần giờ còn lại của điểm A lẫn các điểm phía sau!
    affected_future_pois: List[Dict[str, Any]] = []
    if web_cfg.OWM_API_KEY:
        try:
            fresh_recs, fresh_src = api_services.fetch_weather_for_pois(
                inst.pois, inst.config, web_cfg.OWM_API_KEY, ttl_minutes=0.0, force_refresh=True
            )
            fresh_wm = WeatherModel(inst.pois, inst.config, fresh_recs)
            affected_future_pois = _detect_future_forecast_degradation(
                inst, base_sol, fresh_wm, cur_day_idx, scan_time_min, visited_set, visiting_poi_id=visiting_id
            )
            SESSION_STATE["pending_fresh_weather"] = (fresh_recs, fresh_src)
        except Exception:
            pass
    forecast_changed = len(affected_future_pois) > 0

    # Kiểm tra GPS chưa khớp với lịch trình (chỉ chạy khi ĐANG trong chuyến đi, không chạy khi before_trip)
    gps_mismatch = False
    mismatch_type = None
    mismatch_poi_id = None
    mismatch_poi_name = None
    mismatch_detail = ""

    if not is_before_trip and visiting_id is not None:
        v_cur = next((v for v in day_visits if v.poi_id == visiting_id), None)
        if v_cur and real_now_min > v_cur.depart_time + 2.0:
            over_m = int(round(real_now_min - v_cur.depart_time))
            gps_mismatch = True
            mismatch_type = "overstay"
            mismatch_poi_id = v_cur.poi_id
            mismatch_poi_name = v_cur.poi_name
            mismatch_detail = (
                f"Theo lịch bạn rời {v_cur.poi_name} lúc {min_to_hhmm(v_cur.depart_time)}, "
                f"hiện tại {min_to_hhmm(real_now_min)} đã lố +{over_m} phút."
            )
    elif not is_before_trip:
        next_v = next((v for v in day_visits if v.poi_id not in visited_set), None)
        if next_v is not None:
            dist_km = api_services.haversine_km(q_lat, q_lon, inst.poi_map[next_v.poi_id].lat, inst.poi_map[next_v.poi_id].lon) if next_v.poi_id in inst.poi_map else 0.0
            travel_m = int(round((dist_km * 1.28 / 28.0) * 60.0))
            eta_m = real_now_min + travel_m
            if dist_km > 0.25 and (eta_m > next_v.start_time + 5.0 or real_now_min >= next_v.start_time + 2.0):
                late_m = int(round(max(eta_m - next_v.start_time, real_now_min - next_v.start_time)))
                gps_mismatch = True
                mismatch_type = "late_arrival"
                mismatch_poi_id = next_v.poi_id
                mismatch_poi_name = next_v.poi_name
                mismatch_detail = (
                    f"Theo lịch {min_to_hhmm(next_v.start_time)} đến {next_v.poi_name}, "
                    f"nhưng lúc {min_to_hhmm(real_now_min)} bạn đang cách {dist_km:.1f} km (đi ~{travel_m}p, trễ ~{late_m}p)."
                )

    return {
        "has_alert": weather_changed or gps_mismatch or forecast_changed,
        "weather_changed": weather_changed,
        "forecast_changed": forecast_changed,
        "affected_future_pois": affected_future_pois,
        "forecast_checked_at": _now_vn().strftime("%H:%M:%S %d/%m/%Y"),
        "forecast_pois_checked": len(inst.pois),
        "weather_event": event_label,
        "live_weather": live_weather,
        "gps_mismatch": gps_mismatch,
        "mismatch_type": mismatch_type,
        "mismatch_poi_id": mismatch_poi_id,
        "mismatch_poi_name": mismatch_poi_name,
        "mismatch_detail": mismatch_detail,
        "effective_time_str": min_to_hhmm(real_now_min),
    }


@app.post("/api/dynamic-update")
def dynamic_update(req: DynamicUpdateRequest):
    inst: Optional[ProblemInstance] = SESSION_STATE.get("instance")
    base_sol: Optional[Solution] = SESSION_STATE.get("active_solution") or SESSION_STATE.get("base_solution")
    if inst is None or base_sol is None:
        raise HTTPException(
            status_code=400,
            detail="Chưa có lịch trình nền. Vui lòng tạo lịch trình (PA3) trước khi cập nhật động (PA5).",
        )

    # 1. Xác định Ngày & Giờ hiện tại (ưu tiên giờ trình duyệt / UTC+7 Việt Nam, hoặc giờ mô phỏng nếu bật test)
    now_dt = _now_vn()
    today_d = now_dt.date()
    if req.client_date:
        try:
            today_d = date.fromisoformat(req.client_date)
        except ValueError:
            pass
    delta_days = (today_d - inst.config.start_date).days
    is_before_trip = req.sim_day_idx is None and delta_days < 0
    if req.sim_day_idx is not None:
        cur_day_idx = max(0, min(inst.config.num_days - 1, int(req.sim_day_idx)))
    else:
        cur_day_idx = max(0, min(inst.config.num_days - 1, delta_days))

    real_now_min = float(req.client_time_min) if req.client_time_min is not None else float(now_dt.hour * 60 + now_dt.minute)
    if req.sim_time_str:
        try:
            parts = req.sim_time_str.strip().split(":")
            real_now_min = float(int(parts[0]) * 60 + int(parts[1]))
        except Exception:
            pass
    # Nếu chuyến đi chưa bắt đầu (ngày khởi hành ở tương lai), tái tối ưu từ đầu Ngày 1 (day_start_min),
    # không lấy giờ hiện tại của hôm nay để khóa/đẩy lịch ngày mai.
    if is_before_trip and not req.sim_time_str:
        cur_time = inst.config.day_start_min
    else:
        cur_time = max(inst.config.day_start_min, min(inst.config.day_end_min - 10.0, real_now_min))

    # 2. Xác định tọa độ GPS, trạng thái tham quan và ma trận chặng đầu từ GPS thực tế
    q_lat = float(req.gps_lat) if req.gps_lat is not None else inst.depot.lat
    q_lon = float(req.gps_lon) if req.gps_lon is not None else inst.depot.lon

    visited_set = set(req.visited_poi_ids or [])
    skipped_set = set(req.skipped_poi_ids or [])
    visiting_id = req.visiting_poi_id

    first_leg_dist: Optional[Dict[int, float]] = None
    first_leg_time: Optional[Dict[int, float]] = None
    gps_info: Optional[Dict[str, Any]] = None

    if req.gps_lat is not None and req.gps_lon is not None:
        nearest_poi = None
        nearest_dist_km = 1e9
        first_leg_dist = {}
        first_leg_time = {}
        for p in inst.pois:
            d_km = api_services.haversine_km(q_lat, q_lon, p.lat, p.lon)
            road_km = round(d_km * 1.28, 3)
            # Tốc độ đô thị trung bình ~28 km/h + 2 phút chuyển tiếp
            travel_min = round((road_km / 28.0) * 60.0 + (2.0 if road_km > 0.25 else 0.0), 1)
            first_leg_dist[p.id] = road_km
            first_leg_time[p.id] = travel_min
            if d_km < nearest_dist_km:
                nearest_dist_km = d_km
                nearest_poi = p

        auto_matched = None
        if nearest_poi is not None and nearest_dist_km <= 0.25:
            auto_matched = nearest_poi.name
            if visiting_id is None and nearest_poi.id not in visited_set and nearest_poi.id not in skipped_set:
                visiting_id = nearest_poi.id

        gps_info = {
            "lat": round(q_lat, 6),
            "lon": round(q_lon, 6),
            "nearest_poi": nearest_poi.name if nearest_poi else None,
            "nearest_dist_m": round(nearest_dist_km * 1000.0, 0) if nearest_poi else None,
            "arrived_at_poi": auto_matched,
            "visiting_poi_id": visiting_id,
            "effective_time_str": min_to_hhmm(cur_time),
        }

    # 3. Lấy dữ liệu thời tiết THỜI GIAN THỰC từ OpenWeatherMap (hoặc Open-Meteo Live fallback)
    live_weather = _fetch_live_weather_owm_or_openmeteo(q_lat, q_lon)
    event_label, is_adverse = _classify_live_weather(live_weather)

    # Làm mới toàn bộ dự báo thời tiết cho TẤT CẢ các POI từ OWM (force_refresh=True)
    if web_cfg.OWM_API_KEY:
        try:
            fresh_recs, fresh_src = api_services.fetch_weather_for_pois(
                inst.pois, inst.config, web_cfg.OWM_API_KEY, ttl_minutes=0.0, force_refresh=True
            )
            inst.weather_model = WeatherModel(inst.pois, inst.config, fresh_recs)
            SESSION_STATE["weather_source"] = fresh_src
        except Exception:
            pass

    # 4. Chạy Phương án 5 (Warm-Start Dynamic ALS — hỗ trợ GPS & xử lý vỡ kế hoạch)
    # Nếu trời hiện tại tại GPS đang xấu (is_adverse=True), chỉ áp thời tiết live trong cửa sổ 90p gần nhất
    # để giữ nguyên dự báo mới nhất của OWM cho các khung giờ phía sau (11h, 12h, 15h...).
    has_explicit_state = (
        req.visited_poi_ids is not None
        or req.visiting_poi_id is not None
        or req.skipped_poi_ids is not None
        or (req.gps_lat is not None and req.gps_lon is not None)
    )
    dyn_sol = algo_dynamic_als.solve(
        instance=inst,
        base_solution=base_sol,
        current_day_idx=cur_day_idx,
        current_time_min=cur_time,
        simulate_storm=bool(is_adverse),
        event_day_idx=cur_day_idx,
        event_start_min=cur_time,
        event_end_min=min(inst.config.day_end_min, cur_time + 90.0),
        event_type=event_label,
        storm_rain_mm_h=float(live_weather["rain_mm_h"]),
        event_feels_c=float(live_weather["feels_like_c"]),
        event_wind_ms=float(live_weather["wind_ms"]),
        time_limit=max(0.8, min(5.0, float(req.time_limit_sec))),
        visited_poi_ids=visited_set if has_explicit_state else None,
        visiting_poi_id=visiting_id if has_explicit_state else None,
        skipped_poi_ids=skipped_set if has_explicit_state else None,
        first_leg_time=first_leg_time,
        first_leg_dist=first_leg_dist,
        reopt_mode=req.reopt_mode or "full_gps",
        anchor_next_poi_id=req.anchor_next_poi_id,
    )

    drift_report = getattr(dyn_sol, "drift_report", {}) or {}
    locked_ids = set(drift_report.get("locked_poi_ids", []))
    if not locked_ids:
        for k in range(cur_day_idx):
            for v in base_sol.days[k].visits:
                locked_ids.add(v.poi_id)
        for v in base_sol.days[cur_day_idx].visits:
            if v.poi_id in visited_set or (visiting_id is not None and v.poi_id == visiting_id):
                locked_ids.add(v.poi_id)

    old_ids = {v.poi_id for d in base_sol.days for v in d.visits}
    new_ids = {v.poi_id for d in dyn_sol.days for v in d.visits}
    removed_names = [inst.poi_map[pid].name for pid in sorted(old_ids - new_ids) if pid in inst.poi_map]
    added_names = [inst.poi_map[pid].name for pid in sorted(new_ids - old_ids) if pid in inst.poi_map]

    diff_info = {
        "locked_count": len(locked_ids),
        "removed_pois": removed_names,
        "added_pois": added_names,
        "delta_z1": round(dyn_sol.z1 - base_sol.z1, 2),
        "delta_z2": round(dyn_sol.z2 - base_sol.z2, 2),
        "delta_z3": round(dyn_sol.z3 - base_sol.z3, 1),
        "delta_f": round(dyn_sol.f_score - base_sol.f_score, 4),
        "delta_w": round(dyn_sol.avg_weather - base_sol.avg_weather, 3),
        "is_adverse": is_adverse,
        "live_weather": live_weather,
        "drift_report": drift_report,
        "trigger_mode": "Tự động thời gian thực" if req.auto_trigger else "Người dùng làm mới / GPS",
        "event_summary": (
            f"{event_label} — Ngày {cur_day_idx + 1} (từ {min_to_hhmm(cur_time)} • {live_weather['source']})"
        ),
    }

    SESSION_STATE["active_solution"] = copy.deepcopy(dyn_sol)
    return _serialize_solution(
        inst,
        dyn_sol,
        live_weather["source"],
        SESSION_STATE["routing_source"],
        locked_poi_ids=locked_ids,
        gps_info=gps_info,
        diff_info=diff_info,
        end_depot=SESSION_STATE.get("end_depot"),
        visited_poi_ids=visited_set,
        visiting_poi_id=visiting_id,
    )
