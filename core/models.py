"""
models.py
Mô hình dữ liệu và các công thức toán học cho bài toán TOPTWVP mở rộng (Đồ án II).
Bám sát các công thức (9)-(87) trong tài liệu Đồ án II.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Optional, Tuple
import numpy as np


# Danh sách thể loại POI và môi trường chuẩn
DEFAULT_CATEGORIES = [
    "Nhà hàng / Ẩm thực",
    "Công viên / Thiên nhiên",
    "Bảo tàng / Di tích",
    "Mua sắm / TTTM",
    "Giải trí / Vui chơi",
    "Cảnh quan / Check-in",
    "Tôn giáo / Đền chùa",
]

ENVIRONMENTS = ["Outdoor", "Indoor", "Mixed"]


def clip01(x: float) -> float:
    """Hàm chặn clip(x, 0, 1) theo phương trình (13)."""
    return min(1.0, max(0.0, float(x)))


@dataclass
class UserPreferences:
    """
    Sở thích người dùng theo thể loại POI và loại môi trường (thang 0..10).
    Dùng để tính điểm phù hợp sở thích Ui ∈ [0, 1] cho từng POI.
    """
    category_scores: Dict[str, float] = field(default_factory=lambda: {
        "Nhà hàng / Ẩm thực": 7.0,
        "Công viên / Thiên nhiên": 8.0,
        "Bảo tàng / Di tích": 7.5,
        "Mua sắm / TTTM": 5.5,
        "Giải trí / Vui chơi": 7.0,
        "Cảnh quan / Check-in": 8.5,
        "Tôn giáo / Đền chùa": 6.5,
    })
    env_scores: Dict[str, float] = field(default_factory=lambda: {
        "Outdoor": 8.0,
        "Indoor": 7.0,
        "Mixed": 7.5,
    })
    category_weight: float = 0.7  # Trọng số phần thể loại trong Ui
    env_weight: float = 0.3       # Trọng số phần môi trường trong Ui

    def compute_ui(self, poi: "POI") -> float:
        """
        Tổng kết điểm Ui ∈ [0, 1] của POI dựa trên các thể loại và môi trường của POI.
        """
        # 1. Điểm trung bình các thể loại mà POI thuộc về
        if poi.categories:
            matched = [self.category_scores.get(c, 5.0) for c in poi.categories]
            cat_avg = sum(matched) / len(matched) / 10.0
        else:
            cat_avg = 0.5

        # 2. Điểm môi trường (Outdoor / Indoor / Mixed)
        env_val = self.env_scores.get(poi.environment, 5.0) / 10.0

        w_sum = self.category_weight + self.env_weight
        if w_sum <= 0:
            return clip01(cat_avg)
        ui = (self.category_weight * cat_avg + self.env_weight * env_val) / w_sum
        return clip01(ui)


@dataclass
class POI:
    """Thông tin một điểm tham quan (hoặc Depot id=0)."""
    id: int
    name: str
    lat: float
    lon: float
    open_time: float = 480.0          # O_i (phút từ 00:00), mặc định 08:00
    close_time: float = 1080.0        # C_i (phút từ 00:00), mặc định 18:00
    min_duration: float = 30.0        # D_i^min (phút)
    max_duration: float = 120.0       # D_i^max (phút)
    environment: str = "Outdoor"      # Indoor | Outdoor | Mixed
    categories: List[str] = field(default_factory=lambda: ["Cảnh quan / Check-in"])
    visibility_dependent: int = 0     # chi_i^visibility ∈ {0, 1}
    quality_score: float = 0.8        # Q_i ∈ [0, 1] (chuẩn hóa từ Google Maps)
    gmaps_rating: float = 4.4         # Điểm sao gốc Google Maps (1..5)
    gmaps_reviews: int = 1000         # Số lượng đánh giá Google Maps
    shelter_count: int = 2            # N_i^H: số địa điểm trú tránh trong bán kính a
    user_pref_score: float = 0.75     # U_i ∈ [0, 1]
    base_score: float = 0.775         # P_i^0 = lambda_u * U_i + lambda_q * Q_i
    address: str = ""

    def rho(self, rho_mix: float = 0.5) -> float:
        """Hệ số nhạy cảm thời tiết rho_i theo phương trình (19)."""
        if self.environment == "Indoor":
            return 0.0
        if self.environment == "Outdoor":
            return 1.0
        return clip01(rho_mix)

    def shelter_factor(self) -> float:
        """Hệ số hỗ trợ trú tránh S_i = N_i^H / (N_i^H + 1) theo phương trình (22)."""
        n_h = max(0, int(self.shelter_count))
        return n_h / (n_h + 1.0)


@dataclass
class WeatherRecord:
    """
    Bản ghi thời tiết rời rạc theo Mục 2.2.1 (Bảng 2).
    Phân biệt rõ: giá trị float (kể cả 0.0) vs None (trường không xuất hiện / không khả dụng).
    """
    timestamp_min: float                       # Phút từ 00:00 của ngày đó
    temp_c: Optional[float] = None             # main.temp (°C)
    feels_like_c: Optional[float] = None       # main.feels_like (°C)
    humidity: Optional[float] = None           # main.humidity (%)
    wind_speed: Optional[float] = None         # wind.speed (m/s)
    wind_gust: Optional[float] = None          # wind.gust (m/s)
    rain_mm_h: Optional[float] = None          # rain.1h hoặc rain.3h/3 (mm/h)
    visibility_m: Optional[float] = None       # visibility (m)
    weather_main: str = "Unknown"              # weather.main
    weather_desc: str = ""                     # weather.description
    clouds_pct: Optional[float] = None         # clouds.all (%)
    record_available: bool = True              # False nếu trạng thái (iii): không lấy được bản ghi
    source: str = "Simulated"                  # "OpenWeatherMap" hoặc "Simulated"


@dataclass
class TripConfig:
    """Tất cả tham số mô hình và siêu tham số thuật toán (cho phép chỉnh để xét độ nhạy)."""
    # Thời gian chuyến đi (Bảng 6)
    start_date: date = field(default_factory=date.today)
    end_date: date = field(default_factory=lambda: date.today() + timedelta(days=2))
    day_start_min: float = 480.0      # T_k^s (08:00)
    day_end_min: float = 1200.0       # T_k^e (20:00)
    max_trip_time: float = 3600.0     # T_max^trip (phút)
    dt: float = 15.0                  # Delta t (phút)
    strict_close: bool = True         # True: t_ik + d_ik <= C_i (56); False: t_ik <= C_i (53)
    allow_delayed_start: bool = True  # Cho phép rời khách sạn sau T_k^s để giảm chờ & đón thời tiết tốt

    # Tham số POI & Thời tiết (Bảng 8 & 9)
    lambda_u: float = 0.5             # Trọng số sở thích người dùng U_i
    lambda_q: float = 0.5             # Trọng số chất lượng Google Maps Q_i
    p_max: float = 1.0                # P_max (điểm/phút)
    rho_mix: float = 0.5              # Hệ số nhạy cảm môi trường Mixed
    shelter_radius_m: float = 200.0   # Bán kính tìm địa điểm trú tránh a (mét)

    # Tham số hàm mục tiêu (Bảng 10)
    lambda_1: float = 0.50            # Trọng số Z1 (tối đa trải nghiệm)
    lambda_2: float = 0.30            # Trọng số Z2 (tối thiểu quãng đường)
    lambda_3: float = 0.20            # Trọng số Z3 (tối thiểu thời gian chờ)
    ref_mode: str = "auto_nadir"      # "auto_nadir" | "auto_analytical" | "manual"
    z1_ref: float = 1000.0
    z2_ref: float = 40.0
    z3_ref: float = 90.0

    # Siêu tham số thuật toán
    time_limit_sec: float = 4.0       # Giới hạn thời gian chạy (giây)
    random_seed: int = 42
    # ALNS
    alns_destroy_min: float = 0.15
    alns_destroy_max: float = 0.35
    alns_reaction: float = 0.20
    alns_sa_cooling: float = 0.996
    # NSGA-II
    nsga_pop_size: int = 36
    nsga_generations: int = 45

    @property
    def num_days(self) -> int:
        delta = (self.end_date - self.start_date).days + 1
        return max(1, delta)

    def trip_dates(self) -> List[date]:
        return [self.start_date + timedelta(days=k) for k in range(self.num_days)]

    def normalized_lambdas(self) -> Tuple[float, float, float]:
        s = self.lambda_1 + self.lambda_2 + self.lambda_3
        if s <= 1e-12:
            return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
        return (self.lambda_1 / s, self.lambda_2 / s, self.lambda_3 / s)


class WeatherModel:
    """
    Tính toán mức phạt thời tiết, hệ số phù hợp W_{i,t} và mảng Prefix Sum I_{i,k}(t)
    để truy vấn tích phân trải nghiệm V_{ik} trong O(1).
    """

    def __init__(self, pois: List[POI], config: TripConfig,
                 records_by_poi_day: Dict[Tuple[int, int], List[WeatherRecord]]):
        self.pois = {p.id: p for p in pois}
        self.config = config
        self.records_by_poi_day = records_by_poi_day
        self.dt = max(5.0, float(config.dt))
        self.horizon_min = max(1440.0, float(config.day_end_min))
        self.num_slots = int(math.ceil(self.horizon_min / self.dt))

        # w_grid[(poi_id, day_idx)] -> np.ndarray shape (num_slots,)
        self.w_grid: Dict[Tuple[int, int], np.ndarray] = {}
        # prefix_grid[(poi_id, day_idx)] -> np.ndarray shape (num_slots + 1,) đơn vị: phút hiệu dụng
        self.prefix_grid: Dict[Tuple[int, int], np.ndarray] = {}
        # cond_grid / cond_prefix_grid: hệ số dạng thời tiết C_{i,t} ∈ [0, 1] (phân biệt nắng đẹp vs u ám vs mưa nhẹ cho Outdoor)
        self.cond_grid: Dict[Tuple[int, int], np.ndarray] = {}
        self.cond_prefix_grid: Dict[Tuple[int, int], np.ndarray] = {}
        # quality_flags[(poi_id, day_idx)] -> str ("FULL" | "PARTIAL" | "UNAVAILABLE")
        self.quality_flags: Dict[Tuple[int, int], str] = {}

        self._build_grids()

    @staticmethod
    def classify_condition(rec: WeatherRecord) -> Tuple[str, float]:
        """
        Phân loại dạng thời tiết (condition_label, alpha_cond ∈ [0.60, 1.00]) để cân nhắc ưu tiên
        cho điểm Outdoor (VD: Trời quang 1.00 > Mây u ám 0.90 > Mưa nhẹ/phùn 0.78 > Mưa rào 0.70 > Dông 0.60).
        """
        if not rec.record_available:
            return "Không rõ", 1.0
        txt = f"{rec.weather_desc or ''} {rec.weather_main or ''}".lower()
        rain = float(rec.rain_mm_h or 0.0)
        if "thunder" in txt or "dông" in txt or "bão" in txt or "storm" in txt or rain >= 10.0:
            return "Mưa dông / Bão", 0.60
        if rain >= 0.5 or "heavy rain" in txt or "mưa to" in txt or "mưa lớn" in txt or "mưa vừa" in txt or "mưa rào" in txt:
            return "Mưa vừa / Mưa rào", 0.70
        if rain > 0.0 or "rain" in txt or "drizzle" in txt or "mưa" in txt or "phùn" in txt:
            return "Mưa nhẹ / Mưa phùn", 0.78
        if "fog" in txt or "mist" in txt or "haze" in txt or "sương" in txt:
            return "Sương mù", 0.85
        if "u ám" in txt or "mây đen" in txt or "overcast" in txt or "nhiều mây" in txt or "broken clouds" in txt:
            return "Mây u ám / Nhiều mây", 0.90
        if "cloud" in txt or "mây" in txt:
            return "Ít mây / Mây rải rác", 0.96
        return "Trời quang / Nắng đẹp", 1.00

    def compute_condition_factor(self, poi: POI, rec: WeatherRecord) -> Tuple[float, str]:
        """
        Tính hệ số dạng thời tiết C_{i,t} = 1 - rho_i * (1 - alpha_cond) lưu song song với W_{i,t}.
        - Indoor (rho_i = 0): C_{i,t} = 1.00
        - Mixed (rho_i = 0.5): giảm một nửa mức ảnh hưởng
        - Outdoor (rho_i = 1.0): phản ánh đầy đủ hạn chế trải nghiệm khi u ám / mưa nhẹ / sắp mưa.
        """
        label, alpha = self.classify_condition(rec)
        rho_i = poi.rho(self.config.rho_mix)
        if rho_i == 0.0:
            return 1.0, label
        return clip01(1.0 - rho_i * (1.0 - alpha)), label

    @staticmethod
    def compute_penalties(rec: WeatherRecord) -> Dict[str, Optional[float]]:
        """
        Tính các mức phạt chuẩn hóa pi^r_{i,t} ∈ [0, 1] theo phương trình (14)-(17).
        Nếu trường bị thiếu (None), trả về None (không tự gán 0 theo Mục 2.2.1).
        """
        if not rec.record_available:
            return {"rain": None, "heat": None, "wind": None, "visibility": None}

        pi_rain = clip01(rec.rain_mm_h / 50.0) if rec.rain_mm_h is not None else None
        pi_heat = (
            clip01((rec.feels_like_c - 26.7) / (51.7 - 26.7))
            if rec.feels_like_c is not None
            else None
        )
        pi_wind = (
            clip01((rec.wind_speed - 8.0) / (17.2 - 8.0))
            if rec.wind_speed is not None
            else None
        )
        pi_vis = (
            clip01((1000.0 - rec.visibility_m) / 1000.0)
            if rec.visibility_m is not None
            else None
        )
        return {"rain": pi_rain, "heat": pi_heat, "wind": pi_wind, "visibility": pi_vis}

    def compute_suitability(self, poi: POI, rec: WeatherRecord) -> Tuple[float, str]:
        """
        Tính hệ số phù hợp thời tiết W_{i,t} theo phương trình (23)-(26).
        Trả về (W_{i,t}, quality_flag).
        """
        rho_i = poi.rho(self.config.rho_mix)
        if rho_i == 0.0:
            # Tính chất a (trang 13): POI Indoor có rho_i = 0 => W_{i,t} = 1
            return 1.0, "FULL"

        if not rec.record_available:
            return 1.0, "UNAVAILABLE"

        s_i = poi.shelter_factor()
        pens = self.compute_penalties(rec)

        w_val = 1.0
        missing_any = False

        # Nhóm Omega_s = {rain, heat, wind} chịu ảnh hưởng địa điểm trú tránh (23)
        for key in ("rain", "heat", "wind"):
            pi_r = pens[key]
            if pi_r is None:
                missing_any = True
                continue
            p_eff = rho_i * pi_r * (1.0 - s_i)
            w_val *= (1.0 - clip01(p_eff))

        # Yếu tố visibility (25) - không chịu ảnh hưởng bởi địa điểm trú tránh
        if poi.visibility_dependent == 1:
            pi_vis = pens["visibility"]
            if pi_vis is None:
                missing_any = True
            else:
                p_vis = rho_i * 1.0 * pi_vis
                w_val *= (1.0 - clip01(p_vis))

        flag = "PARTIAL" if missing_any else "FULL"
        return clip01(w_val), flag

    def _build_grids(self) -> None:
        """Xây dựng bảng W_{i,t} và mảng cộng dồn Prefix Sum cho tất cả POI và các ngày."""
        num_days = self.config.num_days
        for poi_id, poi in self.pois.items():
            if poi_id == 0:
                continue
            for day_idx in range(num_days):
                recs = self.records_by_poi_day.get((poi_id, day_idx), [])
                w_arr = np.ones(self.num_slots, dtype=np.float64)
                c_arr = np.ones(self.num_slots, dtype=np.float64)
                flag = "UNAVAILABLE" if not recs else "FULL"

                if recs:
                    recs_sorted = sorted(recs, key=lambda r: r.timestamp_min)
                    ts = np.array([r.timestamp_min for r in recs_sorted], dtype=np.float64)
                    ws = []
                    cs = []
                    for r in recs_sorted:
                        w_val, r_flag = self.compute_suitability(poi, r)
                        c_val, _ = self.compute_condition_factor(poi, r)
                        ws.append(w_val)
                        cs.append(c_val)
                        if r_flag == "UNAVAILABLE":
                            flag = "UNAVAILABLE"
                        elif r_flag == "PARTIAL" and flag == "FULL":
                            flag = "PARTIAL"
                    ws_arr = np.array(ws, dtype=np.float64)
                    cs_arr = np.array(cs, dtype=np.float64)

                    # Nội suy tuyến tính cho tâm mỗi ô thời gian dt
                    centers = (np.arange(self.num_slots) + 0.5) * self.dt
                    w_arr = np.clip(np.interp(centers, ts, ws_arr), 0.0, 1.0)
                    c_arr = np.clip(np.interp(centers, ts, cs_arr), 0.0, 1.0)

                prefix = np.zeros(self.num_slots + 1, dtype=np.float64)
                prefix[1:] = np.cumsum(w_arr) * self.dt
                c_prefix = np.zeros(self.num_slots + 1, dtype=np.float64)
                c_prefix[1:] = np.cumsum(c_arr) * self.dt

                self.w_grid[(poi_id, day_idx)] = w_arr
                self.prefix_grid[(poi_id, day_idx)] = prefix
                self.cond_grid[(poi_id, day_idx)] = c_arr
                self.cond_prefix_grid[(poi_id, day_idx)] = c_prefix
                self.quality_flags[(poi_id, day_idx)] = flag

    def integral_w(self, poi_id: int, day_idx: int, t_start: float, duration: float) -> float:
        r"""
        Tính chính xác tích phân \int_{t_start}^{t_start + duration} W_{i,t} dt trong O(1)
        bằng mảng Prefix Sum + nội suy tuyến tính phần lẻ trong ô dt.
        """
        if duration <= 1e-9 or poi_id == 0:
            return 0.0
        prefix = self.prefix_grid.get((poi_id, day_idx))
        w_arr = self.w_grid.get((poi_id, day_idx))
        if prefix is None or w_arr is None:
            return duration

        def eval_prefix(t: float) -> float:
            t_clamped = min(self.horizon_min, max(0.0, t))
            idx = int(t_clamped // self.dt)
            if idx >= self.num_slots:
                return float(prefix[self.num_slots])
            rem = t_clamped - idx * self.dt
            return float(prefix[idx] + rem * w_arr[idx])

        return max(0.0, eval_prefix(t_start + duration) - eval_prefix(t_start))

    def avg_w(self, poi_id: int, day_idx: int, t_start: float, duration: float) -> float:
        """Hệ số phù hợp thời tiết trung bình \bar{W}_{ik} theo (27)/(32)."""
        if duration <= 1e-9:
            return self.point_w(poi_id, day_idx, t_start)
        return clip01(self.integral_w(poi_id, day_idx, t_start, duration) / duration)

    def point_w(self, poi_id: int, day_idx: int, t: float) -> float:
        """Hệ số W_{i,t} tại một thời điểm t."""
        w_arr = self.w_grid.get((poi_id, day_idx))
        if w_arr is None:
            return 1.0
        idx = min(self.num_slots - 1, max(0, int(t // self.dt)))
        return float(w_arr[idx])

    def point_cond(self, poi_id: int, day_idx: int, t: float) -> float:
        """Hệ số dạng thời tiết C_{i,t} tại thời điểm t."""
        c_arr = self.cond_grid.get((poi_id, day_idx))
        if c_arr is None:
            return 1.0
        idx = min(self.num_slots - 1, max(0, int(t // self.dt)))
        return float(c_arr[idx])

    def avg_cond(self, poi_id: int, day_idx: int, t_start: float, duration: float) -> float:
        """Hệ số dạng thời tiết trung bình \bar{C}_{ik} trong khoảng [t_start, t_start + duration]."""
        if duration <= 1e-9 or poi_id == 0:
            return self.point_cond(poi_id, day_idx, t_start)
        prefix = self.cond_prefix_grid.get((poi_id, day_idx))
        c_arr = self.cond_grid.get((poi_id, day_idx))
        if prefix is None or c_arr is None:
            return 1.0

        def eval_p(t: float) -> float:
            tc = min(self.horizon_min, max(0.0, t))
            idx = int(tc // self.dt)
            if idx >= self.num_slots:
                return float(prefix[self.num_slots])
            return float(prefix[idx] + (tc - idx * self.dt) * c_arr[idx])

        return clip01(max(0.0, eval_p(t_start + duration) - eval_p(t_start)) / duration)

    def condition_label_at(self, poi_id: int, day_idx: int, t: float) -> str:
        """Trả về nhãn dạng thời tiết gần thời điểm t nhất."""
        recs = self.records_by_poi_day.get((poi_id, day_idx), [])
        if not recs:
            return "Trời quang / Nắng đẹp"
        nearest = min(recs, key=lambda r: abs(r.timestamp_min - t))
        label, _ = self.classify_condition(nearest)
        return label

    def experience_value(self, poi: POI, day_idx: int, t_start: float, duration: float) -> float:
        """Giá trị trải nghiệm tích lũy V_{ik} theo (30)/(33)."""
        return self.config.p_max * poi.base_score * self.integral_w(poi.id, day_idx, t_start, duration)

    def best_weather_slot(self, poi_id: int, day_idx: int, duration: float,
                          earliest: float, latest_start: float) -> Tuple[float, float]:
        """
        Tìm thời điểm bắt đầu t* ∈ [earliest, latest_start] có hệ số phù hợp thời tiết
        trung bình cao nhất cho POI trong ngày day_idx.
        Trả về (best_t_start, best_avg_w).
        """
        if latest_start <= earliest + 1e-6:
            return earliest, self.avg_w(poi_id, day_idx, earliest, duration)
        step = max(5.0, self.dt / 2.0)
        best_t = earliest
        best_w = self.avg_w(poi_id, day_idx, earliest, duration)
        t = earliest + step
        while t <= latest_start + 1e-6:
            tc = min(t, latest_start)
            w = self.avg_w(poi_id, day_idx, tc, duration)
            if w > best_w + 1e-6:
                best_w = w
                best_t = tc
            t += step
        return best_t, best_w


@dataclass
class ProblemInstance:
    """Toàn bộ dữ liệu đầu vào của 1 bài toán TOPTWVP mở rộng."""
    depot: POI
    pois: List[POI]                       # Danh sách POI (id = 1..n)
    dist_matrix: np.ndarray               # Khoảng cách d_ij (km), shape (n+1, n+1)
    time_matrix: np.ndarray               # Thời gian di chuyển t_ij (phút), shape (n+1, n+1)
    weather_model: WeatherModel
    config: TripConfig
    preferences: UserPreferences

    def __post_init__(self) -> None:
        self.poi_map: Dict[int, POI] = {0: self.depot}
        for p in self.pois:
            self.poi_map[p.id] = p
        self.refresh_poi_scores()

    def refresh_poi_scores(self) -> None:
        """Tính lại U_i và P_i^0 = lambda_u * U_i + lambda_q * Q_i cho toàn bộ POI."""
        lu = self.config.lambda_u
        lq = self.config.lambda_q
        s = lu + lq
        if s <= 1e-12:
            lu, lq = 0.5, 0.5
        else:
            lu, lq = lu / s, lq / s
        for p in self.pois:
            p.user_pref_score = self.preferences.compute_ui(p)
            p.base_score = clip01(lu * p.user_pref_score + lq * p.quality_score)

    @property
    def num_pois(self) -> int:
        return len(self.pois)


@dataclass
class ScheduledVisit:
    """Một điểm dừng trong lịch trình ngày."""
    poi_id: int
    poi_name: str
    environment: str
    arrival_time: float       # a_ik (phút)
    wait_time: float          # l_ik (phút)
    start_time: float         # t_ik (phút)
    duration: float           # d_ik (phút)
    depart_time: float        # r_ik = t_ik + d_ik (phút)
    avg_weather: float        # \bar{W}_{ik} (theo công thức gốc)
    experience: float         # V_ik
    travel_dist_from_prev: float   # km
    travel_time_from_prev: float   # phút
    avg_condition: float = 1.0     # \bar{C}_{ik} (hệ số dạng thời tiết: nắng đẹp vs u ám vs mưa nhẹ)
    condition_label: str = "Trời quang / Nắng đẹp"


@dataclass
class DaySchedule:
    """Lịch trình chi tiết cho 1 ngày k."""
    day_idx: int
    day_date: date
    depart_depot_time: float
    return_depot_time: float
    visits: List[ScheduledVisit] = field(default_factory=list)
    return_dist: float = 0.0
    return_time: float = 0.0
    z1: float = 0.0
    z2: float = 0.0
    z3: float = 0.0
    total_visit_time: float = 0.0
    total_travel_time: float = 0.0
    feasible: bool = True

    @property
    def route_ids(self) -> List[int]:
        return [v.poi_id for v in self.visits]


@dataclass
class Solution:
    """Lời giải tổng thể cho toàn bộ chuyến đi."""
    algo_name: str
    days: List[DaySchedule]
    z1: float = 0.0
    z2: float = 0.0
    z3: float = 0.0
    f_score: float = -1e9
    feasible: bool = True
    runtime_sec: float = 0.0
    avg_weather: float = 1.0
    total_visit_time: float = 0.0
    total_travel_time: float = 0.0
    visited_count: int = 0
    history: List[Tuple[float, float]] = field(default_factory=list)   # (time_sec, best_F)
    pareto_front: List["Solution"] = field(default_factory=list)       # Dùng cho PA4 NSGA-II
    notes: str = ""

    @property
    def routes(self) -> List[List[int]]:
        return [d.route_ids for d in self.days]


def min_to_hhmm(minutes: float) -> str:
    """Chuyển phút từ 00:00 sang chuỗi HH:MM."""
    m = int(round(minutes))
    h = (m // 60) % 24
    mm = m % 60
    return f"{h:02d}:{mm:02d}"
