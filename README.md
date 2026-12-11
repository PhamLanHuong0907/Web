# SmartTrip AI — Web Lập lịch Du lịch Thông minh (PA3 + PA5 + GPS)

Ứng dụng web lập lịch du lịch cá nhân hóa đa mục tiêu có xét thời tiết và cập nhật động thời gian thực theo vị trí GPS:
- **PA3 (`core/algo_alns.py`)**: Adaptive Large Neighborhood Search + Adaptive Local Search (lập lịch ban đầu tối ưu $Z_1, Z_2, Z_3$ và thời tiết $W_{i,t}$).
- **PA5 (`core/algo_dynamic_als.py`)**: Warm-Start Dynamic ALS (khóa tiền tố đã tham quan & tái tối ưu thời gian thực theo GPS + thời tiết trực tuyến).

## Cấu hình API Key (tùy chọn)
Trên Vercel Dashboard → **Project Settings → Environment Variables**, thêm:
- `OWM_API_KEY`: API Key OpenWeatherMap (nếu bỏ trống, hệ thống tự động dùng Open-Meteo Live miễn phí).
- `SERPAPI_KEY`: API Key SerpAPI Google Maps (tùy chọn).

## Chạy cục bộ
```bash
pip install -r requirements.txt
uvicorn app:app --host 0.0.0.0 --port 8000
```
Truy cập `http://localhost:8000`.
