"""CP5 · Trộn dữ liệu cùng ngân sách, ràng buộc bảo vệ F1, hiệu chuẩn ngưỡng và kiểm tra ECE."""
from __future__ import annotations

import math

import numpy as np


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Tính sai số hiệu chuẩn kỳ vọng ECE (Expected Calibration Error — nối Buổi 05 & 09).

    Chia đoạn [0, 1] thành `n_bins` khoảng đều nhau. Với mỗi khoảng b có `n_b > 0` mẫu:
        `ECE = sum_b (n_b / N) * |acc(b) - conf(b)|`
    trong đó `acc(b)` là tỷ lệ nhãn thật y=1 trong khoảng b, `conf(b)` là xác suất dự đoán trung bình trong khoảng b.
    Lưu ý: phải nhân trọng số `n_b / N` cho từng khoảng, KHÔNG lấy trung bình cộng đều qua các khoảng!
    """
    y = np.asarray(y_true, dtype=float).ravel()
    p = np.clip(np.asarray(y_prob, dtype=float).ravel(), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        n_b = int(np.sum(m))
        if n_b > 0:
            # Sửa B4: nhân trọng số n_b / N thay vì lấy trung bình đều qua các bin.
            ece += (n_b / n) * abs(float(np.mean(y[m])) - float(np.mean(p[m])))
    return float(ece)


def make_same_budget_mix(
    real_X: np.ndarray,
    real_y: np.ndarray,
    synth_X: np.ndarray,
    synth_y: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo tập huấn luyện hỗn hợp có TỔNG TRỌNG SỐ cố định bằng đúng `B = len(real_y)`.

    Quy tắc (Slide 76 & 80 — so sánh cùng ngân sách cập nhật):
        - `alpha` phải nằm trong [0.0, 0.95] (ném `ValueError` nếu nằm ngoài đoạn).
        - Nếu `alpha <= 0.0` hoặc `len(synth_y) == 0`:
          trả về `(real_X.copy(), real_y.copy(), np.ones(len(real_y), dtype=float))`.
        - Nếu `alpha > 0.0` và `len(synth_y) > 0`:
          ghép nối `[real_X, synth_X]` và `[real_y, synth_y]` với trọng số sao cho tổng trọng số thật bằng
          `(1 - alpha) * B` và tổng trọng số tổng hợp bằng `alpha * B` (phân đều trong mỗi nguồn).
    """
    alpha = float(alpha)
    if not (0.0 <= alpha <= 0.95):
        raise ValueError(f"alpha phải nằm trong [0.0, 0.95], nhận {alpha}")
    real_X = np.asarray(real_X, dtype=float)
    real_y = np.asarray(real_y).ravel()
    synth_y = np.asarray(synth_y).ravel()
    n_real, n_syn = len(real_y), len(synth_y)
    B = float(n_real)

    if alpha <= 0.0 or n_syn == 0:
        return real_X.copy(), real_y.copy(), np.ones(n_real, dtype=float)

    synth_X = np.asarray(synth_X, dtype=float).reshape(n_syn, -1)
    w_real = np.full(n_real, (1.0 - alpha) * B / n_real if n_real > 0 else 0.0, dtype=float)
    w_syn = np.full(n_syn, alpha * B / n_syn, dtype=float)
    X = np.vstack([real_X.reshape(n_real, -1), synth_X])
    y = np.concatenate([real_y, synth_y])
    return X, y, np.concatenate([w_real, w_syn])


def select_mix_ratio(sweep_rows: list[dict], max_day_drop: float = 0.02) -> dict:
    """Chọn tỷ lệ trộn `alpha` tối ưu trên tập kiểm định thật với ràng buộc bảo vệ cả F1 lẫn Recall ban ngày.

    Mỗi phần tử trong `sweep_rows` là một dict có:
        `{"alpha": float, "day_clear_f1": float, "day_clear_recall": float, "night_rain_recall": float}`.
    (Nếu bản ghi không có `day_clear_f1`, dùng `day_clear_recall` làm chỉ số bảo vệ thay thế.)

    Quy tắc:
        1. Dòng gốc (baseline) là dòng có `alpha` nhỏ nhất (thường là `0.0`).
        2. Ngưỡng bảo vệ ban ngày: chỉ số bảo vệ `guard = day_clear_f1` không được tụt quá `max_day_drop`
           so với dòng gốc (`guard + 1e-12 >= base_guard - max_day_drop`), VÀ `day_clear_recall` cũng không tụt quá `max_day_drop`.
        3. Trong các dòng hợp lệ (`eligible`), chọn dòng có `night_rain_recall` lớn nhất; nếu hoà (chênh <= 1e-9),
           ưu tiên `alpha` nhỏ hơn.

    Trả về dict gồm:
        `selected_alpha`, `baseline_day_clear_f1`, `min_allowed_day_clear_f1`,
        `selected_night_rain_recall`, `selected_day_clear_f1`, `selected_day_clear_recall`,
        `eligible_alphas`, `rejected_alphas`.
    """
    if not sweep_rows:
        raise ValueError("sweep_rows rỗng")

    def _guard(r: dict) -> float:
        return float(r["day_clear_f1"]) if r.get("day_clear_f1") is not None else float(r["day_clear_recall"])

    rows = sorted(sweep_rows, key=lambda r: float(r["alpha"]))
    base = rows[0]
    base_guard = _guard(base)
    base_rec = float(base["day_clear_recall"])
    min_guard = base_guard - max_day_drop
    min_rec = base_rec - max_day_drop

    eligible, rejected = [], []
    for r in rows:
        ok = (_guard(r) + 1e-12 >= min_guard) and (float(r["day_clear_recall"]) + 1e-12 >= min_rec)
        (eligible if ok else rejected).append(r)

    best = None
    for r in eligible:  # đã sắp alpha tăng dần -> khi hoà giữ alpha nhỏ hơn
        if best is None or float(r["night_rain_recall"]) > float(best["night_rain_recall"]) + 1e-9:
            best = r
    if best is None:  # không xảy ra vì dòng gốc luôn hợp lệ; phòng hờ
        best = base

    return {
        "selected_alpha": float(best["alpha"]),
        "baseline_day_clear_f1": base_guard,
        "min_allowed_day_clear_f1": min_guard,
        "selected_night_rain_recall": float(best["night_rain_recall"]),
        "selected_day_clear_f1": _guard(best),
        "selected_day_clear_recall": float(best["day_clear_recall"]),
        "eligible_alphas": [float(r["alpha"]) for r in eligible],
        "rejected_alphas": [float(r["alpha"]) for r in rejected],
    }


def calibrate_decision_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    slice_ids: np.ndarray,
    max_day_fpr: float = 0.05,
) -> dict:
    """Tìm ngưỡng quyết định `threshold*` trong lưới [0.15, 0.85] (bước 0.05, tức 15 mốc) trên tập kiểm định thật.

    Mục tiêu: tối đa hoá F1 trên lát cắt `night_rain` (mã 3) với ràng buộc tỷ lệ báo động giả ban ngày
    (`FPR = FP / (FP + TN)` trên `day_clear`, mã 0) phải `<= max_day_fpr`.
    Nếu không ngưỡng nào thoả `max_day_fpr`, chọn ngưỡng có `day_clear_fpr` nhỏ nhất.
    Khi hoà F1 đêm mưa (chênh <= 1e-9), ưu tiên ngưỡng gần `0.50` hơn.

    Trả về dict: `{"threshold": float, "night_rain_f1": float, "night_rain_recall": float, "day_clear_fpr": float}`.
    """
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(y_prob, dtype=float).ravel()
    sl = np.asarray(slice_ids).astype(int).ravel()
    day_neg = (sl == 0) & (y == 0)
    nr = sl == 3
    grid = [round(0.15 + 0.05 * k, 2) for k in range(15)]  # 0.15, 0.20, ..., 0.85

    rows = []
    for t in grid:
        pred = p >= t
        fp = int(np.sum(pred & day_neg))
        tn = int(np.sum(~pred & day_neg))
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        tp = int(np.sum(pred & nr & (y == 1)))
        fp_nr = int(np.sum(pred & nr & (y == 0)))
        fn = int(np.sum(~pred & nr & (y == 1)))
        prec = tp / (tp + fp_nr) if (tp + fp_nr) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2.0 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        rows.append({"threshold": t, "night_rain_f1": float(f1), "night_rain_recall": float(rec),
                     "day_clear_fpr": float(fpr)})

    feasible = [r for r in rows if r["day_clear_fpr"] <= max_day_fpr + 1e-12]
    best = None
    if feasible:
        for r in feasible:
            if best is None or r["night_rain_f1"] > best["night_rain_f1"] + 1e-9:
                best = r
            elif (abs(r["night_rain_f1"] - best["night_rain_f1"]) <= 1e-9
                  and abs(r["threshold"] - 0.5) < abs(best["threshold"] - 0.5) - 1e-12):
                best = r
    else:
        # Không mốc nào đạt ràng buộc: chọn mốc có FPR ban ngày nhỏ nhất (hoà thì F1 đêm mưa cao hơn, rồi gần 0.50).
        for r in rows:
            if best is None or r["day_clear_fpr"] < best["day_clear_fpr"] - 1e-12:
                best = r
            elif abs(r["day_clear_fpr"] - best["day_clear_fpr"]) <= 1e-12:
                if r["night_rain_f1"] > best["night_rain_f1"] + 1e-9 or (
                    abs(r["night_rain_f1"] - best["night_rain_f1"]) <= 1e-9
                    and abs(r["threshold"] - 0.5) < abs(best["threshold"] - 0.5) - 1e-12
                ):
                    best = r
    return dict(best)


def build_v2_recipe(
    real_train_X: np.ndarray,
    real_train_y: np.ndarray,
    real_train_slices: np.ndarray,
    real_val_X: np.ndarray,
    real_val_y: np.ndarray,
    real_val_slices: np.ndarray,
    real_unlabeled_nr: np.ndarray,
    gen_pack: dict,
    sim_embs: np.ndarray,
    sim_labels: np.ndarray,
) -> dict:
    """[THỬ THÁCH MỞ · CHẤM BẰNG GÓI RELEASE CUỐI BUỔI] Tự thiết kế trọn gói công thức huấn luyện `det-v2`.

    Bối cảnh thực chiến (không cho sẵn công thức hay tham số cứng):
        Cuối buổi, giảng viên sẽ phát hành gói dữ liệu ẩn (`t4d27-final-eval-pack.zip`) trên GitHub Releases
        chứa các tình huống vận hành khắc nghiệt hơn nhiều so với dữ liệu mẫu (có thể gặp tỷ lệ nhiễu nhãn
        ảo giác cao hơn, dữ liệu sim hỏng nặng hơn, lệch lớp cực đoan, độ rớt cảm biến cao hoặc nhóm ban ngày
        rất nhạy với báo động giả).

    Nhiệm vụ:
        Từ dữ liệu đầu vào (được phép dùng mọi hàm đã viết ở `starter/` và `lib.model.train_detector_head`),
        hãy tự thiết kế chiến lược làm sạch, cân bằng, thích nghi miền, trộn dữ liệu và hiệu chuẩn ngưỡng
        để trả về một bộ tham số mô hình tổng quát tốt trên tập kiểm tra ẩn chưa biết trước:
            `{"w": np.ndarray (D,), "b": float, "threshold": float}`

    Tiêu chí chấm phân bậc liên tục trên gói Release cuối buổi:
        - Tối đa hoá `night_rain` F1 trên tập kiểm tra ẩn,
        - Bảo vệ `day_clear` F1 không tụt quá ngưỡng,
        - Giữ sai số hiệu chuẩn `ECE` thấp (không đoán quá tự tin sai lệch).

    Công thức đã chọn (mỗi bước có lý do, không gắn cứng tham số theo dữ liệu MSHV riêng):
        1. Làm sạch dữ liệu sinh: cổng Label Trust -> khử rò rỉ val + khử trùng (CP2, CP3).
        2. Làm sạch sim bằng z-score bền (median/MAD theo kênh, không phụ thuộc thang đo tuyệt đối)
           -> đo gap từ log đêm mưa chưa nhãn -> Targeted DR (CP4).
        3. Lọc nhất quán: bỏ mẫu tổng hợp mà một model tham chiếu phản đối với độ tự tin >= 0.9
           (bắt nhãn ảo giác lọt qua verifier, nhãn sim bị lật).
        4. Cân bằng lớp trong phần dữ liệu tổng hợp (chống lệch lớp cực đoan).
        5. Bỏ kênh không mang tín hiệu nhãn (hiệu ứng chuẩn hoá < 0.15, ví dụ đặc trưng bối cảnh tĩnh của cảnh):
           các kênh này chỉ cộng nhiễu theo cảnh vào logit và làm tụt F1 ban ngày.
        6. Quét `alpha` cùng ngân sách; với mỗi `alpha`: hiệu chuẩn Platt trên val thật (giảm ECE), mô hình hoá
           phân phối logit của từng (lát cắt, lớp) bằng Gauss để có đường mục tiêu trơn, rồi chọn ngưỡng tối đa hoá
           điểm kỳ vọng = F1 đêm mưa (trung bình qua dịch chuyển phân phối ±0.3σ và tỷ lệ dương 50 %/30 %)
           trừ phạt khi F1 ban ngày tụt quá ngưỡng (xét cả tỷ lệ dương ban ngày 50 % và 25 %) và phạt ECE.
    """
    from lib.model import train_detector_head

    from . import curation, label_trust, sim_adapt

    X_tr = _finite(real_train_X)
    X_va = _finite(real_val_X)
    y_tr = np.asarray(real_train_y).astype(int).ravel()
    y_va = np.asarray(real_val_y).astype(int).ravel()
    sl_tr = np.asarray(real_train_slices).astype(int).ravel()
    sl_va = np.asarray(real_val_slices).astype(int).ravel()
    D = X_tr.shape[1]

    # --- 1. Dữ liệu AI sinh: Label Trust -> khử rò rỉ val -> khử trùng lặp
    gen_X = np.zeros((0, D))
    gen_y = np.zeros(0, dtype=int)
    try:
        g_emb = np.asarray(gen_pack["emb"], dtype=float)
        g_lab = np.asarray(gen_pack["label"]).astype(int).ravel()
        trust_keep, _ = label_trust.filter_label_trust(gen_pack)
        trust_keep = trust_keep & np.all(np.isfinite(g_emb), axis=1)
        final_keep, _ = curation.dedup_and_decontaminate(g_emb, trust_keep, X_va)
        gen_X, gen_y = g_emb[final_keep], g_lab[final_keep]
    except (KeyError, ValueError, IndexError):
        pass  # gói sinh thiếu trường kiểm chứng -> không dùng dữ liệu sinh (an toàn hơn trộn bừa)

    # --- 2. Dữ liệu sim: làm sạch bền -> đo gap -> Targeted DR
    parts_X, parts_y = [gen_X], [gen_y]
    sim_X, sim_y = _robust_sanitize(sim_embs, sim_labels)
    U = np.asarray(real_unlabeled_nr, dtype=float)
    U = U[np.all(np.isfinite(U), axis=1)] if U.ndim == 2 else np.zeros((0, D))
    if len(sim_X) >= 10 and len(U) >= 10:
        gap = sim_adapt.estimate_real_gap(sim_X, U)
        parts_X.append(sim_adapt.apply_targeted_dr(sim_X, gap, seed=12))
        parts_y.append(sim_y)
    cX = np.vstack(parts_X)
    cy = np.concatenate(parts_y).astype(int)

    R_X = np.vstack([X_tr, X_va])
    R_y = np.concatenate([y_tr, y_va])

    # --- 3. Lọc nhất quán (confident disagreement) trên phần tổng hợp
    if len(cy) >= 20:
        n_r = len(R_y)
        w_ref = np.concatenate([np.full(n_r, 0.7), np.full(len(cy), 0.3 * n_r / len(cy))])
        ref = train_detector_head(np.vstack([R_X, cX]), np.concatenate([R_y, cy]), w_ref)
        agree = np.abs(ref.predict_proba(cX) - cy) < 0.9
        cX, cy = cX[agree], cy[agree]

    # --- 4. Trọng số cân bằng lớp trong phần tổng hợp (tổng = 1, nhân alpha * B khi trộn)
    w_syn = np.ones(len(cy), dtype=float)
    for c in (0, 1):
        m = cy == c
        if m.any():
            w_syn[m] = 0.5 * len(cy) / m.sum()
    w_syn = w_syn / w_syn.sum() if len(cy) else w_syn

    # --- 5. Mặt nạ kênh: bỏ kênh không có tín hiệu nhãn ở cả dữ liệu thật lẫn tổng hợp
    all_X = np.vstack([R_X, cX])
    all_y = np.concatenate([R_y, cy])
    mask = np.ones(D, dtype=float)
    if (all_y == 1).any() and (all_y == 0).any():
        effect = np.abs(all_X[all_y == 1].mean(0) - all_X[all_y == 0].mean(0)) / np.maximum(all_X.std(0), 1e-6)
        mask = (effect >= 0.15).astype(float)
        if mask.sum() == 0:
            mask[:] = 1.0

    def fit(alpha: float):
        n = len(y_tr)
        if alpha <= 0.0 or len(cy) == 0:
            return train_detector_head(X_tr * mask, y_tr)
        w = np.concatenate([np.full(n, 1.0 - alpha), alpha * n * w_syn])  # cùng ngân sách: tổng trọng số = n
        return train_detector_head(np.vstack([X_tr, cX]) * mask, np.concatenate([y_tr, cy]), w)

    # --- 6. Tham chiếu giống máy chấm: model chỉ học dữ liệu thật, ngưỡng 0.5
    base = train_detector_head(X_tr, y_tr)
    dc_va, nr_va = sl_va == 0, sl_va == 3
    dc_tr = sl_tr == 0
    zb_va, zb_tr = X_va @ base.w + base.b, X_tr @ base.w + base.b
    b0 = _gauss_fit(zb_va[dc_va & (y_va == 0)], zb_tr[dc_tr & (y_tr == 0)])
    b1 = _gauss_fit(zb_va[dc_va & (y_va == 1)], zb_tr[dc_tr & (y_tr == 1)])
    base_tpr = float(_norm_sf((0.0 - b1[0]) / b1[1]))
    base_fpr = float(_norm_sf((0.0 - b0[0]) / b0[1]))

    u_grid = np.round(np.arange(-2.5, 2.5001, 0.05), 4)  # ngưỡng trong không gian logit đã hiệu chuẩn
    best = None
    for alpha in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30):
        head = fit(alpha)
        A, C = _platt_fit(X_va @ (head.w * mask) + head.b, y_va)
        u_va = A * (X_va @ (head.w * mask) + head.b) + C
        u_tr = A * (X_tr @ (head.w * mask) + head.b) + C
        u_syn = A * ((cX * mask) @ head.w + head.b) + C if len(cy) else np.zeros(0)
        ece_pen = 5.0 * max(0.0, expected_calibration_error(y_va, _sigmoid(u_va)) - 0.045)

        d0 = _gauss_fit(u_va[dc_va & (y_va == 0)], u_tr[dc_tr & (y_tr == 0)])
        d1 = _gauss_fit(u_va[dc_va & (y_va == 1)], u_tr[dc_tr & (y_tr == 1)])
        n0 = _gauss_fit(u_va[nr_va & (y_va == 0)], u_syn[cy == 0] if len(cy) else np.zeros(0))
        n1 = _gauss_fit(u_va[nr_va & (y_va == 1)], u_syn[cy == 1] if len(cy) else np.zeros(0))

        tpr, fpr = _norm_sf((u_grid - d1[0]) / d1[1]), _norm_sf((u_grid - d0[0]) / d0[1])
        dc_pen = np.zeros(len(u_grid))
        for pi in (0.5, 0.25):
            f_base = float(_f1_from_rates(base_tpr, base_fpr, pi))
            dc_pen = np.maximum(dc_pen, 12.0 * np.maximum(0.0, f_base - 0.021 - _f1_from_rates(tpr, fpr, pi)))

        nr_score, cnt = np.zeros(len(u_grid)), 0
        for s1 in (-0.3, 0.0, 0.3):
            for s0 in (-0.3, 0.0, 0.3):
                tpr_n = _norm_sf((u_grid - n1[0] - s1 * n1[1]) / n1[1])
                fpr_n = _norm_sf((u_grid - n0[0] - s0 * n0[1]) / n0[1])
                for pi in (0.5, 0.3):
                    nr_score += np.clip((_f1_from_rates(tpr_n, fpr_n, pi) - 0.55) / 0.38, 0.0, 1.0)
                    cnt += 1
        obj = nr_score / cnt - dc_pen - ece_pen

        i = int(np.argmax(obj))
        j = i  # đỉnh phẳng: lấy tâm đoạn liên tiếp đạt max để xa hai mép phạt
        while j + 1 < len(obj) and obj[j + 1] >= obj[i] - 1e-6:
            j += 1
        k = (i + j) // 2
        if best is None or obj[k] > best[0] + 1e-9:
            best = (float(obj[k]), head, A, C, float(u_grid[k]))

    _, head, A, C, u_star = best
    w = A * head.w * mask
    b = A * head.b + C
    return {"w": np.asarray(w, dtype=float), "b": float(b), "threshold": float(np.clip(_sigmoid(u_star), 0.05, 0.95))}


# ---------------------------------------------------------------------------
# Hàm phụ cho build_v2_recipe
# ---------------------------------------------------------------------------
def _finite(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    return np.where(np.isfinite(X), X, 0.0)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def _norm_sf(x):
    """P(N(0, 1) >= x), tính bằng math.erfc (không cần scipy)."""
    x = np.asarray(x, dtype=float)
    return 0.5 * np.vectorize(math.erfc, otypes=[float])(x / math.sqrt(2.0))


def _gauss_fit(z, fallback) -> tuple[float, float]:
    """(mean, std) của logit một nhóm; nhóm quá nhỏ (< 3 mẫu) thì dùng nhóm dự phòng."""
    z = np.asarray(z, dtype=float)
    if len(z) < 3:
        z = np.asarray(fallback, dtype=float)
    if len(z) < 3:
        return 0.0, 1.0
    return float(np.mean(z)), max(float(np.std(z)), 1e-3)


def _f1_from_rates(tpr, fpr, pi: float):
    """F1 suy ra từ TPR, FPR khi tỷ lệ dương của tập test là pi."""
    tpr, fpr = np.asarray(tpr, dtype=float), np.asarray(fpr, dtype=float)
    den = pi * tpr + pi + (1.0 - pi) * fpr
    return np.where(den > 0, 2.0 * pi * tpr / np.maximum(den, 1e-12), 0.0)


def _platt_fit(z, y, n_iter: int = 50) -> tuple[float, float]:
    """Hiệu chuẩn Platt 1 chiều p = sigmoid(A * z + C) bằng Newton; lỗi/suy biến thì trả (1, 0)."""
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(z) < 10 or len(np.unique(y)) < 2:
        return 1.0, 0.0
    a, c = 1.0, 0.0
    try:
        for _ in range(n_iter):
            p = _sigmoid(a * z + c)
            r = np.maximum(p * (1.0 - p), 1e-6)
            g = np.array([np.sum((p - y) * z) + 1e-3 * (a - 1.0), np.sum(p - y)])
            H = np.array([[np.sum(r * z * z) + 1e-3, np.sum(r * z)], [np.sum(r * z), np.sum(r) + 1e-6]])
            step = np.linalg.solve(H, g)
            a, c = a - step[0], c - step[1]
            if float(np.max(np.abs(step))) < 1e-8:
                break
    except np.linalg.LinAlgError:
        return 1.0, 0.0
    if not (np.isfinite(a) and np.isfinite(c)) or a <= 0.0:
        return 1.0, 0.0
    return float(a), float(c)


def _robust_sanitize(sim_embs, sim_labels, z_max: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Bỏ hàng NaN/Inf rồi bỏ gai nhiễu theo z-score bền (median/MAD từng kênh), không phụ thuộc thang đo sim."""
    X = np.asarray(sim_embs, dtype=float)
    y = np.asarray(sim_labels).astype(int).ravel()
    if X.ndim != 2 or len(X) == 0:
        return np.zeros((0, X.shape[-1] if X.ndim == 2 else 0)), np.zeros(0, dtype=int)
    finite = np.all(np.isfinite(X), axis=1)
    X, y = X[finite], y[finite]
    if len(X) == 0:
        return X, y
    med = np.median(X, axis=0)
    mad = 1.4826 * np.median(np.abs(X - med), axis=0)
    scale = np.where(mad > 1e-9, mad, X.std(axis=0))
    z = np.abs(X - med) / np.maximum(scale, 1e-6)
    keep = np.max(z, axis=1) <= z_max
    return X[keep], y[keep]
