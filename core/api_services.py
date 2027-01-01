"""
api_services.py
Tích hợp dữ liệu thực tế cho Đồ án II:
  - OpenStreetMap Nominatim: Tìm kiếm địa điểm (POI / Khách sạn)
  - OpenStreetMap Overpass API: Đếm số địa điểm trú tránh N_i^H trong bán kính a
  - OSRM (OpenStreetMap Routing): Ma trận khoảng cách (km) và thời gian di chuyển (phút)
  - OpenWeatherMap API (5 Day / 3 Hour Forecast & Current): Dữ liệu thời tiết thật
  - Google Maps Places API: Lấy rating & lượt đánh giá để tính Q_i ∈ [0, 1]
Kèm cơ chế fallback thông minh và bộ dữ liệu mẫu thực tế tại Hà Nội.
"""

from __future__ import annotations

import json
import math
import os
from datetime import date, datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np
import requests

from models import POI, TripConfig, WeatherRecord, clip01


OSM_HEADERS = {"User-Agent": "TTDP-TOPTWVP-DoAnII/1.0 (academic-project)"}
_CACHE_DIR = "/tmp" if os.getenv("VERCEL") else os.path.dirname(os.path.abspath(__file__))
RATINGS_CACHE_PATH = os.path.join(_CACHE_DIR, "poi_ratings_cache.json")
WEATHER_CACHE_PATH = os.path.join(_CACHE_DIR, "weather_cache.json")


# =============================================================================
# 1. OpenStreetMap Nominatim — Tìm kiếm địa điểm
# =============================================================================
def search_osm_places(query: str, limit: int = 8) -> List[Dict]:
    """
    Tìm kiếm địa điểm trên OpenStreetMap Nominatim.
    Trả về danh sách dict: {name, display_name, lat, lon, osm_type, category, address}.
    """
    if not query.strip():
        return []
    url = "https://nominatim.openstreetmap.org/search"
    params = {
        "q": query.strip(),
        "format": "json",
        "limit": limit,
        "addressdetails": 1,
        "accept-language": "vi,en",
    }
    try:
        resp = requests.get(url, params=params, headers=OSM_HEADERS, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        results = []
        for item in data:
            display = item.get("display_name", "")
            short_name = item.get("name") or display.split(",")[0].strip()
            results.append({
                "name": short_name,
                "display_name": display,
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "category": item.get("class", ""),
                "type": item.get("type", ""),
            })
        return results
    except Exception:
        return []


def infer_poi_defaults_from_osm(osm_class: str, osm_type: str) -> Tuple[str, List[str], int]:
    """Suy đoán môi trường (Indoor/Outdoor/Mixed), thể loại và visibility từ tag OSM."""
    c = (osm_class or "").lower()
    t = (osm_type or "").lower()
    if t in ("museum", "gallery", "mall", "department_store", "cinema", "theatre"):
        return "Indoor", ["Bảo tàng / Di tích" if "museum" in t or "gallery" in t else "Mua sắm / TTTM"], 0
    if t in ("restaurant", "cafe", "fast_food", "food_court"):
        return "Indoor", ["Nhà hàng / Ẩm thực"], 0
    if t in ("park", "garden", "nature_reserve", "water", "lake", "beach", "viewpoint"):
        vis = 1 if t in ("viewpoint", "lake", "beach") else 0
        return "Outdoor", ["Công viên / Thiên nhiên", "Cảnh quan / Check-in"], vis
    if t in ("place_of_worship", "temple", "pagoda", "church"):
        return "Mixed", ["Tôn giáo / Đền chùa", "Bảo tàng / Di tích"], 0
    if t in ("theme_park", "zoo", "attraction", "monument", "memorial"):
        return "Outdoor", ["Cảnh quan / Check-in", "Giải trí / Vui chơi"], 1
    if c == "amenity":
        return "Indoor", ["Nhà hàng / Ẩm thực"], 0
    return "Mixed", ["Cảnh quan / Check-in"], 0


# =============================================================================
# 2. SerpAPI (Google Maps Engine) + Cache ra file JSON — Lấy chất lượng / độ hấp dẫn Q_i
# =============================================================================
def normalize_google_rating_to_qi(rating: float, review_count: int, m: float = 50.0) -> float:
    """
    Chuẩn hóa rating (1..5) và số lượt đánh giá thành Q_i ∈ [0, 1]
    theo công thức Bayesian average (tránh điểm 5.0 nhưng chỉ có 2 review).
    """
    r_norm = clip01(rating / 5.0)
    v = max(0.0, float(review_count))
    prior = 0.72  # Tương đương 3.6/5 sao
    qi = (v * r_norm + m * prior) / (v + m)
    return round(clip01(qi), 4)


def _rating_cache_key(name: str, lat: float, lon: float) -> str:
    return f"{name.strip().lower()}|{lat:.4f}|{lon:.4f}"


def load_ratings_cache(cache_path: str = RATINGS_CACHE_PATH) -> Dict[str, Dict]:
    """Đọc file cache ratings đã lưu (poi_ratings_cache.json)."""
    if not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_ratings_cache(cache: Dict[str, Dict], cache_path: str = RATINGS_CACHE_PATH) -> None:
    """Lưu bảng ratings & Q_i ra file JSON để đối chiếu và tránh gọi lặp tốn bản ghi SerpAPI."""
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def apply_cached_ratings_to_pois(pois: List[POI], cache_path: str = RATINGS_CACHE_PATH) -> int:
    """Tự động nạp lại rating/reviews/Q_i từ file cache cho các POI đã từng tra cứu."""
    cache = load_ratings_cache(cache_path)
    if not cache:
        return 0
    hits = 0
    for p in pois:
        key = _rating_cache_key(p.name, p.lat, p.lon)
        entry = cache.get(key)
        if entry and "qi" in entry:
            p.quality_score = float(entry["qi"])
            p.gmaps_rating = float(entry.get("rating", p.gmaps_rating))
            p.gmaps_reviews = int(entry.get("reviews", p.gmaps_reviews))
            hits += 1
    return hits


def fetch_serpapi_qi(
    name: str,
    lat: float,
    lon: float,
    api_key: str,
    address: str = "",
    force_refresh: bool = False,
    cache_path: str = RATINGS_CACHE_PATH,
) -> Tuple[float, float, int, str]:
    """
    Lấy rating & số lượt đánh giá Google Maps thông qua SerpAPI (https://serpapi.com/search.json,
    engine='google_maps'), chuẩn hóa thành Q_i ∈ [0, 1] và tự động lưu cache vào poi_ratings_cache.json.
    Trả về: (Q_i, rating, review_count, source_status).
    """
    cache = load_ratings_cache(cache_path)
    ckey = _rating_cache_key(name, lat, lon)

    # 1. Kiểm tra file cache trước để không tốn lượt gọi SerpAPI
    if not force_refresh and ckey in cache:
        entry = cache[ckey]
        return (
            float(entry["qi"]),
            float(entry.get("rating", 4.2)),
            int(entry.get("reviews", 0)),
            "Cache (poi_ratings_cache.json)",
        )

    key = (api_key or "").strip()
    if not key:
        return 0.80, 4.2, 500, "Mặc định (chưa nhập SerpAPI Key)"

    # 2. Gọi SerpAPI Google Maps engine
    url = "https://serpapi.com/search.json"
    query_str = f"{name}, {address}" if address else name
    params = {
        "engine": "google_maps",
        "q": query_str,
        "ll": f"@{lat:.6f},{lon:.6f},15z",
        "type": "search",
        "hl": "vi",
        "api_key": key,
    }
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        data = resp.json()

        if "error" in data:
            return 0.78, 4.0, 200, f"SerpAPI lỗi: {data['error']}"

        # SerpAPI trả về 'place_results' (nếu khớp 1 địa điểm duy nhất) hoặc 'local_results' (danh sách)
        place = data.get("place_results")
        if not place:
            local_res = data.get("local_results", [])
            if local_res:
                # Ưu tiên kết quả có rating và gần tọa độ (lat, lon) nhất
                def _dist_score(item):
                    gps = item.get("gps_coordinates") or {}
                    ilat = gps.get("latitude")
                    ilon = gps.get("longitude")
                    d = haversine_km(lat, lon, float(ilat), float(ilon)) if (ilat is not None and ilon is not None) else 99.0
                    has_r = 0 if item.get("rating") is not None else 1
                    return (has_r, d)
                place = min(local_res, key=_dist_score)

        if place and place.get("rating") is not None:
            rating = float(place.get("rating", 4.2))
            reviews = int(place.get("reviews", 0) or 0)
            qi = normalize_google_rating_to_qi(rating, reviews)

            # Lưu ngay vào file JSON để đối chiếu & tái sử dụng
            cache[ckey] = {
                "name": name,
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "serpapi_title": place.get("title", name),
                "serpapi_address": place.get("address", address),
                "place_id": place.get("place_id", ""),
                "rating": rating,
                "reviews": reviews,
                "qi": qi,
                "fetched_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source": "SerpAPI (Google Maps)",
            }
            save_ratings_cache(cache, cache_path)
            return qi, rating, reviews, "SerpAPI (đã lưu cache)"

        return 0.78, 4.0, 200, "SerpAPI: Không tìm thấy rating"
    except Exception as ex:
        return 0.78, 4.0, 200, f"Lỗi SerpAPI ({type(ex).__name__})"


# Giữ alias tương thích ngược nếu có module gọi tên cũ
fetch_google_maps_qi = fetch_serpapi_qi


# =============================================================================
# 3. OpenStreetMap Overpass API — Đếm địa điểm trú tránh N_i^H trong bán kính a
# =============================================================================
OVERPASS_MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.openstreetmap.fr/api/interpreter",
]

_SHELTER_AMENITY_REGEX = "cafe|restaurant|fast_food|shelter|library|community_centre|marketplace"
_SHELTER_SHOP_REGEX = "mall|supermarket|convenience|department_store"


def fetch_shelter_count_osm(lat: float, lon: float, radius_m: float = 200.0) -> Tuple[int, str]:
    """
    Đếm số lượng địa điểm trú tránh quanh 1 POI qua Overpass API (fail-fast, có máy chủ dự phòng).
    Trả về (-1, thông báo) nếu Overpass đang quá tải (HTTP 502/429) để không ghi đè dữ liệu sẵn có.
    """
    r = max(50, int(round(radius_m)))
    query = f"""
    [out:json][timeout:8];
    (
      node(around:{r},{lat:.6f},{lon:.6f})["amenity"~"{_SHELTER_AMENITY_REGEX}"];
      node(around:{r},{lat:.6f},{lon:.6f})["shop"~"{_SHELTER_SHOP_REGEX}"];
    );
    out count;
    """
    for url in OVERPASS_MIRRORS:
        try:
            resp = requests.post(url, data={"data": query}, headers=OSM_HEADERS, timeout=(3, 8))
            resp.raise_for_status()
            data = resp.json()
            elements = data.get("elements", [])
            if elements and "tags" in elements[0]:
                total = int(elements[0]["tags"].get("total", 0))
                return total, "OSM Overpass"
            return len(elements), "OSM Overpass"
        except Exception:
            continue
    return -1, "Overpass quá tải (HTTP 502/Timeout)"


def fetch_shelters_batch_osm(
    pois: List[POI],
    radius_m: float = 200.0,
    batch_size: int = 30,
    progress_cb=None,
) -> Tuple[Dict[int, int], str]:
    """
    Gom toàn bộ POI vào 1 truy vấn Overpass duy nhất (thay vì gọi lẻ 30 lần).
    Nếu Overpass đang quá tải (HTTP 502/429), fail-fast trong ~6-10s và GIỮ NGUYÊN
    số điểm trú tránh hiện có thay vì ghi đè bằng số 2.
    """
    r = max(50, int(round(radius_m)))
    results: Dict[int, int] = {p.id: p.shelter_count for p in pois}
    if not pois:
        return results, "Trống"

    ok_batches = 0
    total_batches = (len(pois) + batch_size - 1) // batch_size

    for b_idx in range(total_batches):
        chunk = pois[b_idx * batch_size : (b_idx + 1) * batch_size]
        if progress_cb:
            progress_cb(f"Đang tải trú tránh OSM (nhóm {b_idx + 1}/{total_batches})...")

        lines = []
        for p in chunk:
            lines.append(f'node(around:{r},{p.lat:.6f},{p.lon:.6f})["amenity"~"{_SHELTER_AMENITY_REGEX}"];')
            lines.append(f'node(around:{r},{p.lat:.6f},{p.lon:.6f})["shop"~"{_SHELTER_SHOP_REGEX}"];')
        query = "[out:json][timeout:10];\n(\n" + "\n".join(lines) + "\n);\nout skel;"

        batch_elements = None
        for url in OVERPASS_MIRRORS:
            try:
                resp = requests.post(url, data={"data": query}, headers=OSM_HEADERS, timeout=(3, 10))
                resp.raise_for_status()
                data = resp.json()
                batch_elements = data.get("elements", [])
                break
            except Exception:
                continue

        if batch_elements is None:
            continue

        ok_batches += 1
        shelter_coords = [
            (float(el["lat"]), float(el["lon"]))
            for el in batch_elements
            if "lat" in el and "lon" in el
        ]
        r_km = r / 1000.0
        for p in chunk:
            cnt = 0
            for slat, slon in shelter_coords:
                if abs(p.lat - slat) <= r_km / 90.0 and abs(p.lon - slon) <= r_km / 90.0:
                    if haversine_km(p.lat, p.lon, slat, slon) <= r_km:
                        cnt += 1
            results[p.id] = cnt

    if ok_batches == total_batches:
        return results, f"OSM Overpass Batch ({total_batches} truy vấn)"
    if ok_batches > 0:
        return results, f"OSM Overpass ({ok_batches}/{total_batches} nhóm thành công)"
    return results, "Overpass quá tải (HTTP 502) — giữ nguyên giá trị hiện có"


# =============================================================================
# 4. Ma trận khoảng cách (km), thời gian di chuyển (phút) & Hình học đường đi THỰC TẾ (OSRM)
# =============================================================================
OSRM_MIRRORS = [
    ("OSRM Public (OSM)", "https://router.project-osrm.org"),
    ("OSM.de Car Router", "https://routing.openstreetmap.de/routed-car"),
]

# Cache hình học từng chặng đường thực tế: (lat1, lon1, lat2, lon2) -> [(lat, lon), ...]
_LEG_GEOMETRY_CACHE: Dict[Tuple[float, float, float, float], List[Tuple[float, float]]] = {}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * R * math.asin(math.sqrt(min(1.0, a)))


def fetch_distance_time_matrix(nodes: List[POI]) -> Tuple[np.ndarray, np.ndarray, str]:
    """
    Tính ma trận khoảng cách đường bộ thực tế (km) và thời gian di chuyển (phút)
    cho danh sách nodes [depot, poi1, ...].
    Thử lần lượt các máy chủ OSRM OpenStreetMap (router.project-osrm.org, routing.openstreetmap.de).
    Nếu mất mạng hoàn toàn mới fallback sang Haversine * 1.35.
    """
    n = len(nodes)
    dist_mat = np.zeros((n, n), dtype=np.float64)
    time_mat = np.zeros((n, n), dtype=np.float64)
    if n <= 1:
        return dist_mat, time_mat, "Trống"

    if n <= 90:
        coords_str = ";".join(f"{p.lon:.6f},{p.lat:.6f}" for p in nodes)
        params = {"annotations": "distance,duration"}
        for mirror_name, base_url in OSRM_MIRRORS:
            url = f"{base_url}/table/v1/driving/{coords_str}"
            try:
                resp = requests.get(url, params=params, headers=OSM_HEADERS, timeout=12)
                resp.raise_for_status()
                data = resp.json()
                if data.get("code") == "Ok" and "distances" in data and "durations" in data:
                    d_raw = data["distances"]
                    t_raw = data["durations"]
                    for i in range(n):
                        for j in range(n):
                            if i == j:
                                continue
                            d_m = d_raw[i][j]
                            t_s = t_raw[i][j]
                            if d_m is not None and t_s is not None and d_m > 0:
                                dist_mat[i, j] = float(d_m) / 1000.0
                                # Tốc độ đô thị thực tế (có đèn đỏ / giao thông) ~ 1.15x OSRM free-flow
                                time_mat[i, j] = max(2.0, float(t_s) / 60.0 * 1.15)
                            else:
                                hk = haversine_km(nodes[i].lat, nodes[i].lon, nodes[j].lat, nodes[j].lon) * 1.35
                                dist_mat[i, j] = hk
                                time_mat[i, j] = max(2.0, hk / 24.0 * 60.0)
                    return dist_mat, time_mat, f"{mirror_name} (Đường thực tế)"
            except Exception:
                continue

    # Fallback khi hoàn toàn offline
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            hk = haversine_km(nodes[i].lat, nodes[i].lon, nodes[j].lat, nodes[j].lon) * 1.35
            dist_mat[i, j] = hk
            time_mat[i, j] = max(3.0, hk / 24.0 * 60.0)
    return dist_mat, time_mat, "Haversine x1.35 (Offline fallback)"


def fetch_leg_road_geometry(
    lat1: float, lon1: float, lat2: float, lon2: float
) -> List[Tuple[float, float]]:
    """
    Lấy danh sách tọa độ (lat, lon) bám sát đường đi thực tế trên bản đồ giữa 2 điểm
    qua OSRM Route API (overview=full, geometries=geojson), có cache theo từng chặng.
    """
    key = (round(lat1, 5), round(lon1, 5), round(lat2, 5), round(lon2, 5))
    if key in _LEG_GEOMETRY_CACHE:
        return _LEG_GEOMETRY_CACHE[key]

    coords_str = f"{lon1:.6f},{lat1:.6f};{lon2:.6f},{lat2:.6f}"
    params = {"overview": "full", "geometries": "geojson"}

    for _, base_url in OSRM_MIRRORS:
        url = f"{base_url}/route/v1/driving/{coords_str}"
        try:
            resp = requests.get(url, params=params, headers=OSM_HEADERS, timeout=8)
            resp.raise_for_status()
            data = resp.json()
            routes = data.get("routes", [])
            if data.get("code") == "Ok" and routes:
                # GeoJSON trả về [lon, lat] -> đổi sang (lat, lon) cho tkintermapview
                geo_coords = routes[0]["geometry"]["coordinates"]
                path = [(float(pt[1]), float(pt[0])) for pt in geo_coords]
                if len(path) >= 2:
                    _LEG_GEOMETRY_CACHE[key] = path
                    return path
        except Exception:
            continue

    # Fallback nếu mất mạng
    return [(lat1, lon1), (lat2, lon2)]


def fetch_full_day_road_geometry(waypoints: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """
    Lấy toàn bộ chuỗi tọa độ bám sát đường đi thực tế cho 1 ngày (từ Khách sạn -> các POI -> Khách sạn).
    Gọi 1 request OSRM Route cho cả tuyến ngày (nhanh hơn gọi từng chặng lẻ); nếu lỗi mới tách từng chặng.
    """
    if len(waypoints) < 2:
        return waypoints

    # Kiểm tra nếu tất cả các chặng đã có trong cache
    all_cached = True
    cached_full: List[Tuple[float, float]] = []
    for i in range(len(waypoints) - 1):
        p1, p2 = waypoints[i], waypoints[i + 1]
        k = (round(p1[0], 5), round(p1[1], 5), round(p2[0], 5), round(p2[1], 5))
        if k not in _LEG_GEOMETRY_CACHE:
            all_cached = False
            break
        leg = _LEG_GEOMETRY_CACHE[k]
        cached_full.extend(leg if i == 0 else leg[1:])
    if all_cached and len(cached_full) >= 2:
        return cached_full

    # Gọi 1 request OSRM Route cho cả chuỗi waypoints của ngày
    coords_str = ";".join(f"{lon:.6f},{lat:.6f}" for lat, lon in waypoints)
    params = {"overview": "full", "geometries": "geojson"}
    for _, base_url in OSRM_MIRRORS:
        url = f"{base_url}/route/v1/driving/{coords_str}"
        try:
            resp = requests.get(url, params=params, headers=OSM_HEADERS, timeout=10)
            resp.raise_for_status()
            data = resp.json()
            routes = data.get("routes", [])
            if data.get("code") == "Ok" and routes:
                geo_coords = routes[0]["geometry"]["coordinates"]
                path = [(float(pt[1]), float(pt[0])) for pt in geo_coords]
                if len(path) >= 2:
                    return path
        except Exception:
            continue

    # Fallback: gọi từng chặng lẻ (tận dụng cache từng chặng)
    full_path: List[Tuple[float, float]] = []
    for i in range(len(waypoints) - 1):
        leg = fetch_leg_road_geometry(waypoints[i][0], waypoints[i][1], waypoints[i + 1][0], waypoints[i + 1][1])
        full_path.extend(leg if i == 0 else leg[1:])
    return full_path if len(full_path) >= 2 else waypoints


# =============================================================================
# 5. Dữ liệu thời tiết thật: Open-Meteo Historical (Quá khứ) + OpenWeatherMap (5 ngày tới) + Cache JSON
# =============================================================================
def _load_weather_cache(cache_path: str = WEATHER_CACHE_PATH) -> Dict[str, List[Dict]]:
    if not os.path.exists(cache_path):
        return {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_weather_cache(cache: Dict[str, List[Dict]], cache_path: str = WEATHER_CACHE_PATH) -> None:
    try:
        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def _records_to_dicts(recs: List[WeatherRecord]) -> List[Dict]:
    return [
        {
            "timestamp_min": r.timestamp_min,
            "temp_c": r.temp_c,
            "feels_like_c": r.feels_like_c,
            "humidity": r.humidity,
            "wind_speed": r.wind_speed,
            "wind_gust": r.wind_gust,
            "rain_mm_h": r.rain_mm_h,
            "visibility_m": r.visibility_m,
            "weather_main": r.weather_main,
            "weather_desc": r.weather_desc,
            "clouds_pct": r.clouds_pct,
            "record_available": r.record_available,
            "source": r.source,
        }
        for r in recs
    ]


def _dicts_to_records(items: List[Dict]) -> List[WeatherRecord]:
    return [
        WeatherRecord(
            timestamp_min=float(it["timestamp_min"]),
            temp_c=it.get("temp_c"),
            feels_like_c=it.get("feels_like_c"),
            humidity=it.get("humidity"),
            wind_speed=it.get("wind_speed"),
            wind_gust=it.get("wind_gust"),
            rain_mm_h=it.get("rain_mm_h"),
            visibility_m=it.get("visibility_m"),
            weather_main=str(it.get("weather_main", "Unknown")),
            weather_desc=str(it.get("weather_desc", "")),
            clouds_pct=it.get("clouds_pct"),
            record_available=bool(it.get("record_available", True)),
            source=str(it.get("source", "Cache")),
        )
        for it in items
    ]


def _fetch_open_meteo_historical_for_grid(
    lat: float,
    lon: float,
    past_dates: List[date],
) -> Dict[date, List[WeatherRecord]]:
    """
    Lấy dữ liệu thời tiết lịch sử thật theo từng giờ từ Open-Meteo Archive API
    (https://archive-api.open-meteo.com/v1/archive) — miễn phí, không cần API key.
    Gom tất cả các ngày quá khứ của 1 ô tọa độ vào 1 request duy nhất.
    """
    if not past_dates:
        return {}
    s_date = min(past_dates).isoformat()
    e_date = max(past_dates).isoformat()
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": round(lat, 5),
        "longitude": round(lon, 5),
        "start_date": s_date,
        "end_date": e_date,
        "hourly": "temperature_2m,apparent_temperature,relative_humidity_2m,rain,wind_speed_10m,wind_gusts_10m,cloud_cover",
        "wind_speed_unit": "ms",
        "timezone": "Asia/Ho_Chi_Minh",
    }
    try:
        resp = requests.get(url, params=params, headers=OSM_HEADERS, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        hourly = data.get("hourly", {})
        times = hourly.get("time", [])
        if not times:
            return {}

        temps = hourly.get("temperature_2m", [])
        feels = hourly.get("apparent_temperature", [])
        hums = hourly.get("relative_humidity_2m", [])
        rains = hourly.get("rain", [])
        winds = hourly.get("wind_speed_10m", [])
        gusts = hourly.get("wind_gusts_10m", [])
        clouds = hourly.get("cloud_cover", [])

        by_date: Dict[date, List[WeatherRecord]] = {}
        wanted = set(past_dates)
        for idx, t_str in enumerate(times):
            # Format: "YYYY-MM-DDTHH:MM"
            d_obj = date.fromisoformat(t_str[:10])
            if d_obj not in wanted:
                continue
            hh = int(t_str[11:13])
            mm = int(t_str[14:16])
            rain_v = rains[idx] if idx < len(rains) else None
            w_main = "Rain" if (rain_v is not None and float(rain_v) > 0.2) else "Clear"
            by_date.setdefault(d_obj, []).append(WeatherRecord(
                timestamp_min=hh * 60.0 + mm,
                temp_c=float(temps[idx]) if idx < len(temps) and temps[idx] is not None else None,
                feels_like_c=float(feels[idx]) if idx < len(feels) and feels[idx] is not None else None,
                humidity=float(hums[idx]) if idx < len(hums) and hums[idx] is not None else None,
                wind_speed=float(winds[idx]) if idx < len(winds) and winds[idx] is not None else None,
                wind_gust=float(gusts[idx]) if idx < len(gusts) and gusts[idx] is not None else None,
                rain_mm_h=float(rain_v) if rain_v is not None else None,
                visibility_m=None,  # Open-Meteo Archive không cung cấp visibility -> giữ None theo Mục 2.2.1
                weather_main=w_main,
                weather_desc="Open-Meteo Historical",
                clouds_pct=float(clouds[idx]) if idx < len(clouds) and clouds[idx] is not None else None,
                record_available=True,
                source="Open-Meteo Historical",
            ))
        return by_date
    except Exception:
        return {}


def _generate_simulated_day_weather(poi_id: int, day_idx: int, trip_date: date) -> List[WeatherRecord]:
    """
    Sinh dữ liệu thời tiết mô phỏng sát thực tế (có khung nắng nhẹ, nóng trưa, mưa rào chiều)
    khi người dùng chưa nhập OpenWeatherMap API key hoặc ngày đi vượt quá 5 ngày dự báo.
    """
    records: List[WeatherRecord] = []
    seed = (trip_date.toordinal() * 31 + day_idx * 17 + poi_id * 3) % 100
    rain_day = (day_idx % 2 == 1)
    for hour in range(0, 24, 3):
        t_min = hour * 60.0
        base_temp = 24.5 + 8.5 * math.sin(max(0.0, (hour - 6) / 14.0 * math.pi))
        feels = base_temp + (2.5 if not rain_day else 0.5) + ((seed % 5) - 2) * 0.4
        wind = 3.5 + (4.0 if rain_day and 12 <= hour <= 18 else 1.5) + (seed % 3) * 0.5
        if rain_day and hour in (12, 15):
            rain = 18.0 + (seed % 15)
            vis = 1200.0 if rain < 25 else 750.0
            w_main = "Rain"
            w_desc = "mưa rào buổi chiều (mô phỏng)"
        elif (not rain_day) and hour == 9 and (poi_id % 4 == 0):
            rain = 8.0
            vis = 3000.0
            w_main = "Rain"
            w_desc = "mưa nhẹ buổi sáng (mô phỏng)"
        else:
            rain = 0.0
            vis = 10000.0
            w_main = "Clear" if hour < 15 else "Clouds"
            w_desc = "trời quang / ít mây (mô phỏng)"

        records.append(WeatherRecord(
            timestamp_min=t_min,
            temp_c=round(base_temp, 1),
            feels_like_c=round(feels, 1),
            humidity=75.0 if rain > 0 else 62.0,
            wind_speed=round(wind, 1),
            wind_gust=round(wind + 2.0, 1),
            rain_mm_h=round(rain, 2),
            visibility_m=vis,
            weather_main=w_main,
            weather_desc=w_desc,
            clouds_pct=80.0 if rain > 0 else 25.0,
            record_available=True,
            source="Simulated",
        ))
    return records


def fetch_weather_for_pois(
    pois: List[POI],
    config: TripConfig,
    owm_api_key: str,
    cache_path: str = WEATHER_CACHE_PATH,
    ttl_minutes: float = 15.0,
    force_refresh: bool = False,
) -> Tuple[Dict[Tuple[int, int], List[WeatherRecord]], str]:
    """
    Lấy dữ liệu thời tiết tự động phân luồng theo ngày + lưu cache JSON (weather_cache.json):
      - Ngày quá khứ (< hôm nay): Open-Meteo Historical Archive API (dữ liệu thật miễn phí).
      - Hôm nay -> +5 ngày tới: OpenWeatherMap 5 Day / 3 Hour Forecast (dùng owm_api_key).
      - Xa hơn +5 ngày tới hoặc chưa có key tương lai: Dữ liệu mô phỏng có gắn nhãn rõ.
    """
    key = (owm_api_key or "").strip()
    today = date.today()
    today_iso = today.isoformat()
    trip_dates = config.trip_dates()
    records_by_poi_day: Dict[Tuple[int, int], List[WeatherRecord]] = {}

    w_cache = _load_weather_cache(cache_path)
    cache_dirty = False

    # Gom các POI theo lưới ~3 km (0.03 độ) để giảm số lượng request API
    grid_to_pois: Dict[Tuple[float, float], List[POI]] = {}
    for p in pois:
        gk = (round(p.lat / 0.03) * 0.03, round(p.lon / 0.03) * 0.03)
        grid_to_pois.setdefault(gk, []).append(p)

    past_dates = [d for d in trip_dates if d < today]
    future_dates = [d for d in trip_dates if d >= today]

    hist_count = 0
    owm_count = 0
    sim_count = 0
    cache_hits = 0

    for (glat, glon), g_pois in grid_to_pois.items():
        # --- 1. Xử lý các ngày QUÁ KHỨ bằng Open-Meteo Historical Archive (có cache vĩnh viễn) ---
        missing_past: List[date] = []
        grid_day_recs: Dict[date, List[WeatherRecord]] = {}

        for d in past_dates:
            ckey = f"hist|{glat:.2f}|{glon:.2f}|{d.isoformat()}"
            if ckey in w_cache:
                grid_day_recs[d] = _dicts_to_records(w_cache[ckey])
                cache_hits += len(g_pois)
            else:
                missing_past.append(d)

        if missing_past:
            fetched_hist = _fetch_open_meteo_historical_for_grid(glat, glon, missing_past)
            for d, recs in fetched_hist.items():
                grid_day_recs[d] = recs
                ckey = f"hist|{glat:.2f}|{glon:.2f}|{d.isoformat()}"
                w_cache[ckey] = _records_to_dicts(recs)
                cache_dirty = True

        # --- 2. Xử lý các ngày HIỆN TẠI / TƯƠNG LAI bằng OpenWeatherMap (có TTL làm mới theo thời gian thực) ---
        if future_dates and key:
            import time as _time
            now_ts = _time.time()
            ttl_sec = max(60.0, float(ttl_minutes) * 60.0)
            missing_future: List[date] = []
            for d in future_dates:
                ckey = f"owm|{glat:.2f}|{glon:.2f}|{d.isoformat()}|{today_iso}"
                cached_entry = w_cache.get(ckey)
                is_fresh = False
                if not force_refresh and cached_entry is not None:
                    if isinstance(cached_entry, dict) and "records" in cached_entry:
                        fetched_at = float(cached_entry.get("fetched_at", 0.0))
                        if (now_ts - fetched_at) <= ttl_sec:
                            grid_day_recs[d] = _dicts_to_records(cached_entry["records"])
                            cache_hits += len(g_pois)
                            is_fresh = True
                if not is_fresh:
                    missing_future.append(d)

            if missing_future:
                url = "https://api.openweathermap.org/data/2.5/forecast"
                params = {
                    "lat": glat,
                    "lon": glon,
                    "appid": key,
                    "units": "metric",
                    "lang": "vi",
                }
                try:
                    resp = requests.get(url, params=params, timeout=10)
                    resp.raise_for_status()
                    raw = resp.json()
                    tz_offset_sec = int(raw.get("city", {}).get("timezone", 25200))
                    by_date: Dict[date, List[WeatherRecord]] = {}
                    for item in raw.get("list", []):
                        dt_utc = int(item.get("dt", 0))
                        local_dt = datetime.fromtimestamp(dt_utc + tz_offset_sec, tz=timezone.utc)
                        item_date = local_dt.date()
                        t_min = local_dt.hour * 60.0 + local_dt.minute
                        main_obj = item.get("main", {})
                        wind_obj = item.get("wind", {})
                        rain_obj = item.get("rain")
                        clouds_obj = item.get("clouds", {})
                        weather_list = item.get("weather", [{}])
                        w_first = weather_list[0] if weather_list else {}

                        rain_mm_h: Optional[float] = None
                        if isinstance(rain_obj, dict):
                            if "1h" in rain_obj:
                                rain_mm_h = float(rain_obj["1h"])
                            elif "3h" in rain_obj:
                                rain_mm_h = float(rain_obj["3h"]) / 3.0

                        by_date.setdefault(item_date, []).append(WeatherRecord(
                            timestamp_min=t_min,
                            temp_c=float(main_obj["temp"]) if "temp" in main_obj else None,
                            feels_like_c=float(main_obj["feels_like"]) if "feels_like" in main_obj else None,
                            humidity=float(main_obj["humidity"]) if "humidity" in main_obj else None,
                            wind_speed=float(wind_obj["speed"]) if "speed" in wind_obj else None,
                            wind_gust=float(wind_obj["gust"]) if "gust" in wind_obj else None,
                            rain_mm_h=rain_mm_h,
                            visibility_m=float(item["visibility"]) if "visibility" in item else None,
                            weather_main=str(w_first.get("main", "Unknown")),
                            weather_desc=str(w_first.get("description", "")),
                            clouds_pct=float(clouds_obj["all"]) if "all" in clouds_obj else None,
                            record_available=True,
                            source="OpenWeatherMap",
                        ))

                    for d in missing_future:
                        if d in by_date and by_date[d]:
                            grid_day_recs[d] = by_date[d]
                            ckey = f"owm|{glat:.2f}|{glon:.2f}|{d.isoformat()}|{today_iso}"
                            w_cache[ckey] = {
                                "fetched_at": now_ts,
                                "records": _records_to_dicts(by_date[d]),
                            }
                            cache_dirty = True
                except Exception:
                    pass

        # --- 3. Gán kết quả cho từng POI trong ô lưới (fallback mô phỏng nếu thiếu) ---
        for p in g_pois:
            for k, d in enumerate(trip_dates):
                if d in grid_day_recs and grid_day_recs[d]:
                    recs = grid_day_recs[d]
                    records_by_poi_day[(p.id, k)] = recs
                    if recs[0].source == "Open-Meteo Historical":
                        hist_count += 1
                    else:
                        owm_count += 1
                else:
                    records_by_poi_day[(p.id, k)] = _generate_simulated_day_weather(p.id, k, d)
                    sim_count += 1

    if cache_dirty:
        _save_weather_cache(w_cache, cache_path)

    parts = []
    if hist_count > 0:
        parts.append(f"Open-Meteo Quá khứ ({hist_count} cặp POI-ngày)")
    if owm_count > 0:
        parts.append(f"OpenWeatherMap ({owm_count} cặp POI-ngày)")
    if sim_count > 0:
        parts.append(f"Mô phỏng ({sim_count})")
    if cache_hits > 0:
        parts.append(f"Cache hit: {cache_hits}")

    status = " | ".join(parts) if parts else "Trống"
    return records_by_poi_day, status


# =============================================================================
# 6. Bộ dữ liệu mẫu thực tế tại Hà Nội (tọa độ thật, giờ mở cửa thật)
# =============================================================================
def get_default_hanoi_dataset() -> Tuple[POI, List[POI]]:
    """
    Trả về (Depot khách sạn khu vực Hoàn Kiếm, danh sách 14 POI thật tại Hà Nội)
    để người dùng có thể chạy thử & kiểm chứng độ nhạy tham số ngay lập tức.
    """
    depot = POI(
        id=0,
        name="Khách sạn Hoàn Kiếm (Điểm xuất phát)",
        lat=21.028511,
        lon=105.852000,
        open_time=0.0,
        close_time=1440.0,
        min_duration=0.0,
        max_duration=0.0,
        environment="Indoor",
        categories=[],
        quality_score=1.0,
        address="Quận Hoàn Kiếm, Hà Nội",
    )

    raw_pois = [
        # (name, lat, lon, open, close, dmin, dmax, env, cats, vis, rating, reviews, shelters)
        ("Hồ Hoàn Kiếm & Đền Ngọc Sơn", 21.0307, 105.8525, 450, 1260, 45, 120, "Outdoor",
         ["Cảnh quan / Check-in", "Tôn giáo / Đền chùa"], 1, 4.7, 32000, 6),
        ("Văn Miếu - Quốc Tử Giám", 21.0276, 105.8355, 480, 1020, 60, 130, "Mixed",
         ["Bảo tàng / Di tích", "Tôn giáo / Đền chùa"], 0, 4.6, 26000, 3),
        ("Lăng Chủ tịch Hồ Chí Minh", 21.0368, 105.8347, 480, 660, 45, 90, "Mixed",
         ["Bảo tàng / Di tích"], 0, 4.7, 29000, 2),
        ("Hoàng Thành Thăng Long", 21.0352, 105.8403, 480, 1020, 60, 140, "Outdoor",
         ["Bảo tàng / Di tích", "Cảnh quan / Check-in"], 0, 4.5, 14000, 2),
        ("Bảo tàng Dân tộc học Việt Nam", 21.0403, 105.7988, 510, 1050, 75, 160, "Indoor",
         ["Bảo tàng / Di tích"], 0, 4.6, 9800, 4),
        ("Nhà tù Hỏa Lò", 21.0253, 105.8465, 480, 1020, 60, 120, "Indoor",
         ["Bảo tàng / Di tích"], 0, 4.7, 21000, 5),
        ("Chùa Trấn Quốc & Hồ Tây", 21.0478, 105.8369, 480, 960, 45, 100, "Outdoor",
         ["Tôn giáo / Đền chùa", "Cảnh quan / Check-in"], 1, 4.6, 18500, 2),
        ("Phố cổ & Chợ Đồng Xuân", 21.0381, 105.8495, 510, 1140, 60, 130, "Mixed",
         ["Mua sắm / TTTM", "Nhà hàng / Ẩm thực"], 0, 4.3, 15000, 8),
        ("Công viên Thống Nhất", 21.0155, 105.8430, 360, 1260, 45, 110, "Outdoor",
         ["Công viên / Thiên nhiên"], 0, 4.4, 8200, 1),
        ("Lotte Observation Deck (Tầng 65)", 21.0319, 105.8129, 570, 1320, 60, 120, "Indoor",
         ["Cảnh quan / Check-in", "Mua sắm / TTTM"], 1, 4.6, 11200, 10),
        ("Bảo tàng Mỹ thuật Việt Nam", 21.0306, 105.8371, 510, 1020, 60, 120, "Indoor",
         ["Bảo tàng / Di tích"], 0, 4.6, 5400, 4),
        ("Phố Ẩm thực Tống Duy Tân", 21.0297, 105.8434, 600, 1350, 45, 90, "Indoor",
         ["Nhà hàng / Ẩm thực"], 0, 4.4, 6100, 7),
        ("Công viên Thủ Lệ (Vườn thú)", 21.0309, 105.8058, 480, 1080, 60, 140, "Outdoor",
         ["Công viên / Thiên nhiên", "Giải trí / Vui chơi"], 0, 4.2, 9500, 1),
        ("Vincom Mega Mall Royal City", 21.0029, 105.8153, 570, 1320, 75, 150, "Indoor",
         ["Mua sắm / TTTM", "Giải trí / Vui chơi", "Nhà hàng / Ẩm thực"], 0, 4.5, 22000, 12),
    ]

    pois: List[POI] = []
    for idx, row in enumerate(raw_pois, start=1):
        name, lat, lon, o, c, dmin, dmax, env, cats, vis, rating, revs, sh = row
        qi = normalize_google_rating_to_qi(rating, revs)
        pois.append(POI(
            id=idx,
            name=name,
            lat=lat,
            lon=lon,
            open_time=float(o),
            close_time=float(c),
            min_duration=float(dmin),
            max_duration=float(dmax),
            environment=env,
            categories=list(cats),
            visibility_dependent=vis,
            quality_score=qi,
            gmaps_rating=rating,
            gmaps_reviews=revs,
            shelter_count=sh,
            address="Hà Nội, Việt Nam",
        ))
    return depot, pois


def get_danang_quangnam_30_dataset() -> Tuple[POI, List[POI]]:
    """
    Kịch bản liên tỉnh quy mô lớn: 30 POI thực tế trải dài 2 tỉnh/thành phố
    Đà Nẵng & Quảng Nam (khoảng cách thực tế từ 1 km đến ~70 km).
    Phù hợp để kiểm thử khả năng gom cụm không gian, tối ưu quãng đường dài (Z2)
    và phân tích độ nhạy tham số ở quy mô 30 POI.
    """
    depot = POI(
        id=0,
        name="Khách sạn Sông Hàn Đà Nẵng (Điểm xuất phát)",
        lat=16.0678,
        lon=108.2208,
        open_time=0.0,
        close_time=1440.0,
        min_duration=0.0,
        max_duration=0.0,
        environment="Indoor",
        categories=[],
        quality_score=1.0,
        address="Quận Hải Châu, TP. Đà Nẵng",
    )

    raw_pois = [
        # --- KHU VỰC TRUNG TÂM & BÁN ĐẢO SƠN TRÀ (ĐÀ NẴNG) ---
        ("Cầu Rồng Đà Nẵng", 16.0611, 108.2275, 360, 1380, 30, 75, "Outdoor",
         ["Cảnh quan / Check-in"], 1, 4.7, 34000, 6, "Đà Nẵng"),
        ("Bảo tàng Điêu khắc Chăm", 16.0607, 108.2235, 420, 1050, 60, 120, "Indoor",
         ["Bảo tàng / Di tích"], 0, 4.5, 9200, 5, "Đà Nẵng"),
        ("Chợ Hàn Đà Nẵng", 16.0680, 108.2244, 360, 1140, 45, 105, "Indoor",
         ["Mua sắm / TTTM", "Nhà hàng / Ẩm thực"], 0, 4.2, 24000, 10, "Đà Nẵng"),
        ("Nhà thờ Chính tòa Đà Nẵng", 16.0665, 108.2229, 480, 1020, 30, 70, "Mixed",
         ["Tôn giáo / Đền chùa", "Cảnh quan / Check-in"], 0, 4.4, 15000, 7, "Đà Nẵng"),
        ("Bảo tàng Đà Nẵng", 16.0772, 108.2227, 480, 1020, 60, 110, "Indoor",
         ["Bảo tàng / Di tích"], 0, 4.4, 2800, 4, "Đà Nẵng"),
        ("Công viên Châu Á (Da Nang Downtown)", 16.0402, 108.2274, 900, 1320, 90, 180, "Outdoor",
         ["Giải trí / Vui chơi", "Cảnh quan / Check-in"], 1, 4.5, 19500, 4, "Đà Nẵng"),
        ("Bãi biển Mỹ Khê", 16.0596, 108.2465, 360, 1200, 60, 150, "Outdoor",
         ["Công viên / Thiên nhiên", "Cảnh quan / Check-in"], 1, 4.7, 27000, 5, "Đà Nẵng"),
        ("Cầu Tình Yêu & Cá Chép Hóa Rồng", 16.0626, 108.2302, 360, 1380, 30, 70, "Outdoor",
         ["Cảnh quan / Check-in"], 1, 4.5, 16000, 6, "Đà Nẵng"),
        ("Vincom Plaza Ngô Quyền", 16.0717, 108.2304, 570, 1320, 60, 130, "Indoor",
         ["Mua sắm / TTTM", "Nhà hàng / Ẩm thực"], 0, 4.4, 12500, 12, "Đà Nẵng"),
        ("Chùa Linh Ứng Bãi Bụt (Sơn Trà)", 16.1003, 108.2776, 360, 1260, 60, 120, "Mixed",
         ["Tôn giáo / Đền chùa", "Cảnh quan / Check-in"], 1, 4.8, 31000, 3, "Đà Nẵng"),
        ("Đỉnh Bàn Cờ (Bán đảo Sơn Trà)", 16.1185, 108.2683, 420, 1050, 45, 90, "Outdoor",
         ["Cảnh quan / Check-in", "Công viên / Thiên nhiên"], 1, 4.6, 5400, 0, "Đà Nẵng"),
        ("Bảo tàng Mỹ thuật Đà Nẵng", 16.0713, 108.2166, 480, 1020, 45, 100, "Indoor",
         ["Bảo tàng / Di tích"], 0, 4.5, 1800, 5, "Đà Nẵng"),
        # --- KHU VỰC TÂY & BẮC ĐÀ NẴNG (ĐƯỜNG DÀI 20-35 KM) ---
        ("Sun World Bà Nà Hills & Cầu Vàng", 15.9959, 107.9881, 480, 1080, 150, 270, "Mixed",
         ["Giải trí / Vui chơi", "Cảnh quan / Check-in"], 1, 4.6, 45000, 5, "Hòa Vang, Đà Nẵng"),
        ("Suối khoáng nóng Núi Thần Tài", 15.9675, 108.0218, 510, 1050, 120, 210, "Outdoor",
         ["Giải trí / Vui chơi", "Công viên / Thiên nhiên"], 0, 4.4, 8600, 4, "Hòa Vang, Đà Nẵng"),
        ("Đèo Hải Vân (Hải Vân Quan)", 16.1886, 108.1306, 420, 1080, 45, 90, "Outdoor",
         ["Cảnh quan / Check-in", "Bảo tàng / Di tích"], 1, 4.7, 11400, 1, "Liên Chiểu, Đà Nẵng"),
        ("Rạn Nam Ô (Ghềnh đá rêu xanh)", 16.1229, 108.1319, 360, 1080, 45, 90, "Outdoor",
         ["Công viên / Thiên nhiên", "Cảnh quan / Check-in"], 1, 4.4, 3200, 2, "Liên Chiểu, Đà Nẵng"),
        ("Danh thắng Ngũ Hành Sơn", 16.0029, 108.2633, 420, 1050, 75, 150, "Mixed",
         ["Bảo tàng / Di tích", "Tôn giáo / Đền chùa"], 1, 4.6, 28000, 3, "Ngũ Hành Sơn, Đà Nẵng"),
        ("Làng đá mỹ nghệ Non Nước", 16.0044, 108.2649, 450, 1080, 40, 80, "Indoor",
         ["Mua sắm / TTTM", "Bảo tàng / Di tích"], 0, 4.3, 4100, 6, "Ngũ Hành Sơn, Đà Nẵng"),
        # --- TỈNH QUẢNG NAM: HỘI AN, DUY XUYÊN, THĂNG BÌNH, TAM KỲ (28-70 KM) ---
        ("Phố cổ Hội An & Chùa Cầu", 15.8772, 108.3261, 480, 1320, 90, 180, "Mixed",
         ["Bảo tàng / Di tích", "Cảnh quan / Check-in", "Nhà hàng / Ẩm thực"], 0, 4.7, 52000, 10, "Hội An, Quảng Nam"),
        ("Chợ Hội An & Ẩm thực Cao Lầu", 15.8775, 108.3304, 390, 1200, 45, 100, "Indoor",
         ["Nhà hàng / Ẩm thực", "Mua sắm / TTTM"], 0, 4.4, 18000, 9, "Hội An, Quảng Nam"),
        ("Hội quán Phúc Kiến (Hội An)", 15.8778, 108.3289, 480, 1050, 40, 80, "Indoor",
         ["Bảo tàng / Di tích", "Tôn giáo / Đền chùa"], 0, 4.5, 7600, 6, "Hội An, Quảng Nam"),
        ("Nhà cổ Tấn Ký (Hội An)", 15.8767, 108.3270, 510, 1050, 40, 75, "Indoor",
         ["Bảo tàng / Di tích"], 0, 4.4, 5200, 6, "Hội An, Quảng Nam"),
        ("Rừng Dừa Bảy Mẫu Cẩm Thanh", 15.8732, 108.3666, 450, 1050, 60, 120, "Outdoor",
         ["Công viên / Thiên nhiên", "Giải trí / Vui chơi"], 0, 4.5, 11200, 3, "Hội An, Quảng Nam"),
        ("Làng gốm Thanh Hà", 15.8773, 108.3037, 480, 1050, 45, 95, "Mixed",
         ["Bảo tàng / Di tích", "Mua sắm / TTTM"], 0, 4.3, 4900, 4, "Hội An, Quảng Nam"),
        ("Làng rau Trà Quế", 15.9046, 108.3396, 450, 1050, 60, 110, "Outdoor",
         ["Công viên / Thiên nhiên", "Nhà hàng / Ẩm thực"], 0, 4.4, 3800, 3, "Hội An, Quảng Nam"),
        ("Bãi biển An Bàng (Hội An)", 15.9136, 108.3398, 360, 1200, 60, 130, "Outdoor",
         ["Công viên / Thiên nhiên", "Cảnh quan / Check-in"], 1, 4.5, 14500, 5, "Hội An, Quảng Nam"),
        ("VinWonders Nam Hội An", 15.7924, 108.4090, 540, 1200, 120, 240, "Outdoor",
         ["Giải trí / Vui chơi"], 0, 4.6, 13500, 5, "Thăng Bình, Quảng Nam"),
        ("Thánh địa Mỹ Sơn (Di sản UNESCO)", 15.7640, 108.1243, 390, 1020, 90, 160, "Outdoor",
         ["Bảo tàng / Di tích", "Công viên / Thiên nhiên"], 0, 4.5, 17500, 2, "Duy Xuyên, Quảng Nam"),
        ("Tượng đài Mẹ Việt Nam Anh hùng", 15.5736, 108.5040, 450, 1050, 45, 90, "Outdoor",
         ["Bảo tàng / Di tích", "Cảnh quan / Check-in"], 1, 4.6, 4200, 1, "Tam Kỳ, Quảng Nam"),
        ("Làng Bích Họa Tam Thanh", 15.6114, 108.5322, 420, 1080, 60, 110, "Outdoor",
         ["Cảnh quan / Check-in", "Công viên / Thiên nhiên"], 1, 4.3, 3600, 3, "Tam Kỳ, Quảng Nam"),
    ]

    pois: List[POI] = []
    for idx, row in enumerate(raw_pois, start=1):
        name, lat, lon, o, c, dmin, dmax, env, cats, vis, rating, revs, sh, addr = row
        qi = normalize_google_rating_to_qi(rating, revs)
        pois.append(POI(
            id=idx,
            name=name,
            lat=lat,
            lon=lon,
            open_time=float(o),
            close_time=float(c),
            min_duration=float(dmin),
            max_duration=float(dmax),
            environment=env,
            categories=list(cats),
            visibility_dependent=vis,
            quality_score=qi,
            gmaps_rating=rating,
            gmaps_reviews=revs,
            shelter_count=sh,
            address=addr,
        ))
    return depot, pois
