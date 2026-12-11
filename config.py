"""
config.py
Cấu hình máy chủ cho ứng dụng Web lập lịch du lịch (PA3 + PA5).
Người quản trị có thể điền API Key trực tiếp tại đây hoặc đặt qua biến môi trường
(.env / OS Environment Variables) mà không cần hiển thị trên giao diện người dùng.
"""

import os

# Điền API Key của bạn vào đây sau (hoặc đặt biến môi trường OWM_API_KEY / SERPAPI_KEY)
OWM_API_KEY: str = os.getenv("OWM_API_KEY", "").strip()
SERPAPI_KEY: str = os.getenv("SERPAPI_KEY", "").strip()

# Tham số mặc định cho bộ tối ưu PA3 (ALNS + ALS) và PA5 (Warm-Start Dynamic ALS)
DEFAULT_TIME_LIMIT_SEC: float = 4.0
DEFAULT_DT_MIN: float = 15.0
DEFAULT_SEED: int = 42
