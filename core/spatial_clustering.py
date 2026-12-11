"""
spatial_clustering.py
Cung cấp toán tử tối ưu quãng đường đường bộ thực tế Distance-Guided 2-Opt
(chỉ kiểm tra lại lịch thời gian khi đảo đoạn [i..j] thực sự làm giảm tổng quãng đường
đường bộ thực tế, có xét đường một chiều bất đối xứng d_ij != d_ji).
"""

from __future__ import annotations

from typing import List, Tuple

from models import POI, ProblemInstance
from timing_solver import compute_f_score, solve_day_timing


def check_geo_betweenness(p: POI, day_pois: List[POI], depot: POI) -> bool:
    """
    Kiểm tra hành lang di chuyển (Geometric Betweenness):
    Hình chiếu của POI p có nằm trong đoạn nối giữa 2 điểm bất kỳ thuộc (day_pois ∪ {depot}) hay không.
    """
    nodes = day_pois + [depot]
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            u, v = nodes[i], nodes[j]
            if u.id == v.id:
                continue
            uv_x, uv_y = v.lon - u.lon, v.lat - u.lat
            sq_len = uv_x * uv_x + uv_y * uv_y
            if sq_len <= 1e-12:
                continue
            up_x, up_y = p.lon - u.lon, p.lat - u.lat
            lam = (up_x * uv_x + up_y * uv_y) / sq_len
            if 0.0 < lam < 1.0:
                return True
    return False


def local_linkage_day_order(
    instance: ProblemInstance,
    poi_id: int,
    routes: List[List[int]],
) -> List[Tuple[int, float, bool]]:
    """
    Xếp thứ tự ưu tiên các ngày k ∈ {0..K-1} cho một POI Indoor dựa trên
    chi phí liên kết cục bộ (Local Linkage) trên ma trận đường bộ thực tế:
      - l_k(i) = trung bình khoảng cách đường bộ tới 1-2 điểm gần nhất trong ngày k
        (nếu ngày k trống thì lấy khoảng cách tới Khách sạn 0).
      - Nếu POI nằm trong hành lang Geometric Betweenness của ngày k, ưu tiên giảm 15% chi phí xếp hạng.
    Trả về danh sách [(day_idx, linkage_km, in_corridor)] sắp xếp tăng dần theo độ ưu tiên.
    """
    d_mat = instance.dist_matrix
    poi = instance.poi_map[poi_id]
    depot = instance.depot

    ranked: List[Tuple[float, int, float, bool]] = []
    for k, rk in enumerate(routes):
        if not rk:
            d0 = 0.5 * (float(d_mat[0, poi_id]) + float(d_mat[poi_id, 0]))
            # Ngày trống xếp sau các ngày đã có tuyến gần hơn nhưng vẫn luôn là ứng viên hợp lệ
            ranked.append((d0 * 1.15, k, d0, False))
            continue

        dists = sorted(
            0.5 * (float(d_mat[poi_id, u]) + float(d_mat[u, poi_id]))
            for u in rk
        )
        # Lấy 1 láng giềng nếu rất gần (< 2 km), ngược lại lấy trung bình 2 láng giềng gần nhất
        k_nb = 1 if dists[0] < 2.0 else min(2, len(dists))
        l_cost = sum(dists[:k_nb]) / k_nb
        day_pois = [instance.poi_map[u] for u in rk]
        in_corr = check_geo_betweenness(poi, day_pois, depot)
        eff_cost = l_cost * (0.85 if in_corr else 1.0)
        ranked.append((eff_cost, k, l_cost, in_corr))

    ranked.sort(key=lambda x: x[0])
    return [(k, l_cost, in_corr) for _, k, l_cost, in_corr in ranked]


def is_better_f_z2(f_new: float, z2_new: float, f_old: float, z2_old: float) -> bool:
    """
    So sánh từ điển (F, -Z2):
      - Tốt hơn hẳn theo F: f_new > f_old + 1e-7
      - Hoặc bằng F (sai khác <= 1e-7) nhưng giảm quãng đường Z2: z2_new < z2_old - 1e-4
    Giúp các toán tử 2-Opt/Or-Opt/Swap/Relocate vẫn gom gọn tuyến Z2 ngay cả khi lambda_2 = 0.
    """
    if f_new > f_old + 1e-7:
        return True
    if f_new >= f_old - 1e-7 and z2_new < z2_old - 1e-4:
        return True
    return False


def distance_guided_2opt(
    instance: ProblemInstance,
    day_idx: int,
    route: List[int],
) -> Tuple[List[int], bool]:
    """
    Toán tử 2-Opt có bộ lọc khoảng cách đường bộ thực tế:
    Chỉ gọi lại solve_day_timing khi đảo đoạn [i..j] thực sự làm giảm tổng quãng đường
    đường bộ thực tế (tính đủ cả chiều đi ngược bên trong đoạn vì đường có thể một chiều).
    """
    m = len(route)
    if m < 3:
        return route, False

    d_mat = instance.dist_matrix
    best_r = list(route)
    best_ds = solve_day_timing(instance, day_idx, best_r, weather_align=False)
    if not best_ds.feasible:
        return best_r, False
    best_f = compute_f_score(instance, best_ds.z1, best_ds.z2, best_ds.z3)
    best_z2 = best_ds.z2

    any_improved = False
    improved = True
    while improved:
        improved = False
        for i in range(m - 1):
            for j in range(i + 1, m):
                node_a = 0 if i == 0 else best_r[i - 1]
                node_b = best_r[i]
                node_c = best_r[j]
                node_d = 0 if j == m - 1 else best_r[j + 1]

                old_seg = float(d_mat[node_a, node_b] + d_mat[node_c, node_d])
                new_seg = float(d_mat[node_a, node_c] + d_mat[node_b, node_d])
                for p in range(i, j):
                    old_seg += float(d_mat[best_r[p], best_r[p + 1]])
                    new_seg += float(d_mat[best_r[p + 1], best_r[p]])

                if new_seg < old_seg - 1e-4:
                    cand = best_r[:i] + list(reversed(best_r[i:j + 1])) + best_r[j + 1:]
                    ds = solve_day_timing(instance, day_idx, cand, weather_align=False)
                    if ds.feasible:
                        f_cand = compute_f_score(instance, ds.z1, ds.z2, ds.z3)
                        if is_better_f_z2(f_cand, ds.z2, best_f, best_z2):
                            best_r = cand
                            best_f = f_cand
                            best_z2 = ds.z2
                            improved = True
                            any_improved = True
                            break
            if improved:
                break

    return best_r, any_improved
