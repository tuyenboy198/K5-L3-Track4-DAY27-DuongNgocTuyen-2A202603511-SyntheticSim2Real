"""ST1 · Tự chọn ngưỡng Label Trust (`min_iou`, `min_score`) từ tập kiểm tay 60 mẫu.

Chạy từ thư mục gốc repo:
    python stretch/tune_trust.py [--data data/my_data]

Ngoài dữ liệu gốc, script chạy thêm kịch bản "verifier nhiễu" (tất định, seed 2027): điểm verifier bị trừ ngẫu nhiên
U(0, 0.30) và hộp verifier bị rung N(0, 10 px). Đây là lúc ngưỡng cố định bắt đầu loại nhầm mẫu sạch.

Quy trình:
    1. Quét lưới `min_iou` × `min_score` (bước 0.05, `max_ghosts = 0`).
    2. Với mỗi điểm lưới, đo `clean_precision_kept` trên tập kiểm tay (`audit_mask`, `audit_is_clean`).
    3. Trong các điểm đạt `clean_precision_kept >= 0.98` (và giữ ít nhất 1 mẫu kiểm tay), lấy vùng P các điểm giữ
       được NHIỀU MẪU KIỂM TAY nhất (đại lượng duy nhất kiểm chứng được). Chọn điểm nằm sâu nhất trong P
       (khoảng cách Chebyshev, tính theo bước lưới, tới điểm gần nhất ngoài P hoặc tới mép lưới là lớn nhất);
       hoà thì gần mặc định nhất.
       Lý do: nếu tối đa hoá số mẫu giữ trên toàn `gen_pool`, quy tắc sẽ đẩy ngưỡng sát mép (ví dụ `min_iou = 0.05`)
       và nhận thêm mẫu lệch hộp bẩn nằm NGOÀI 60 mẫu kiểm tay mà precision kiểm tay không thể thấy.
    4. Chạy lại đúng pipeline CP3–CP5 của `run.py all` với ngưỡng mặc định và ngưỡng đã chọn, so sánh Recall đêm mưa.

Kết quả ghi vào `stretch/st1_tune_trust.json` (không ghi vào `results/`).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

from lib.io import load_pack, write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from run import ALPHAS, MAX_DAY_DROP  # noqa: E402  (hằng số của pipeline chính thức)
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

GRID = np.round(np.arange(0.05, 0.9501, 0.05), 2)
DEFAULT = (0.60, 0.55)
MIN_PRECISION = 0.98


def scan_grid(G: dict) -> list[dict]:
    rows = []
    for mi in GRID:
        for ms in GRID:
            keep, rep = label_trust.filter_label_trust(G, min_iou=float(mi), min_score=float(ms), max_ghosts=0)
            aq = label_trust.audit_filter_quality(keep, G["audit_mask"], G["audit_is_clean"])
            rows.append({
                "min_iou": float(mi), "min_score": float(ms), "kept_total": rep["kept"],
                "kept_in_audit": aq["kept_in_audit"], "clean_precision_kept": aq["clean_precision_kept"],
                "dirty_rejection_recall": aq["dirty_rejection_recall"],
            })
    return rows


def feasible(r: dict) -> bool:
    return r["kept_in_audit"] > 0 and r["clean_precision_kept"] >= MIN_PRECISION - 1e-12


def choose(rows: list[dict]) -> dict:
    ok = [r for r in rows if feasible(r)]
    if not ok:
        return {"min_iou": DEFAULT[0], "min_score": DEFAULT[1], "note": "không điểm nào đạt ràng buộc, giữ mặc định"}
    best_audit = max(r["kept_in_audit"] for r in ok)
    plateau = [r for r in ok if r["kept_in_audit"] == best_audit]
    in_p = {(r["min_iou"], r["min_score"]) for r in plateau}
    outside = [(r["min_iou"], r["min_score"]) for r in rows if (r["min_iou"], r["min_score"]) not in in_p]

    lo, hi = float(GRID[0]) - 0.05, float(GRID[-1]) + 0.05  # ngoài lưới = tắt cổng (0) hoặc chặn hết (1): coi là biên

    def margin(r):  # khoảng cách Chebyshev (bước lưới) tới điểm gần nhất ngoài vùng tối ưu P hoặc mép lưới
        edge = min(r["min_iou"] - lo, hi - r["min_iou"], r["min_score"] - lo, hi - r["min_score"])
        inner = min((max(abs(r["min_iou"] - a), abs(r["min_score"] - b)) for a, b in outside), default=edge)
        return float(min(edge, inner) / 0.05)

    def dist_default(r):
        return abs(r["min_iou"] - DEFAULT[0]) + abs(r["min_score"] - DEFAULT[1])

    best = max(plateau, key=lambda r: (round(margin(r), 6), -dist_default(r)))
    return {**best, "plateau_size": len(plateau), "margin_grid_steps": margin(best)}


def cp5_pipeline(pack, min_iou: float, min_score: float) -> dict:
    """Sao chép đúng CP3–CP5 của `run.py all`, chỉ đổi ngưỡng Label Trust."""
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    tk, rep = label_trust.filter_label_trust(G, min_iou=min_iou, min_score=min_score)
    gk, dd = curation.dedup_and_decontaminate(G["emb"], tk, X_va)
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
    cur_X = np.vstack([G["emb"][gk], sim_dr])
    cur_y = np.concatenate([G["label"][gk], csy])

    sweep = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, cur_X, cur_y, a)
        sm = audit.slice_metrics(y_va, train_detector_head(Xm, ym, wm).predict_proba(X_va), sl_va)
        sweep.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
        })
    sel = mixing.select_mix_ratio(sweep, max_day_drop=MAX_DAY_DROP)
    return {"trust_kept": rep["kept"], "curated_gen": int(np.sum(gk)), "selection": sel, "sweep": sweep}


def noisy_verifier(pack, seed: int = 2027):
    """Kịch bản stress: verifier yếu hơn (điểm thấp hơn, hộp rung mạnh hơn); nhãn và đặc trưng giữ nguyên."""
    rng = np.random.default_rng(seed)
    G = dict(pack.gen)
    n = len(G["label"])
    G["verifier_scores"] = np.clip(G["verifier_scores"] - rng.uniform(0.0, 0.30, n), 0.0, 1.0)
    vb = G["verifier_boxes"].astype(float).copy()
    valid = vb[:, 2] > vb[:, 0]
    vb[valid] += rng.normal(0.0, 10.0, size=(int(valid.sum()), 4))
    G["verifier_boxes"] = vb
    pack.gen = G
    return pack


def run_one(path: Path, stress: bool = False) -> dict:
    pack = load_pack(path)
    if stress:
        pack = noisy_verifier(pack)
    rows = scan_grid(pack.gen)
    best = choose(rows)
    base = cp5_pipeline(pack, *DEFAULT)
    tuned = cp5_pipeline(pack, best["min_iou"], best["min_score"])
    n_ok = sum(feasible(r) for r in rows)
    return {
        "data": str(path.relative_to(LAB)) if path.is_relative_to(LAB) else str(path),
        "scenario": "noisy_verifier" if stress else "original",
        "grid_points": len(rows),
        "feasible_points": n_ok,
        "default": {"min_iou": DEFAULT[0], "min_score": DEFAULT[1],
                    **{k: v for k, v in next(r for r in rows if (r["min_iou"], r["min_score"]) == DEFAULT).items()
                       if k not in ("min_iou", "min_score")}},
        "chosen": best,
        "cp5_default": {"alpha": base["selection"]["selected_alpha"],
                        "night_rain_recall": base["selection"]["selected_night_rain_recall"],
                        "day_clear_f1": base["selection"]["selected_day_clear_f1"], "curated_gen": base["curated_gen"]},
        "cp5_tuned": {"alpha": tuned["selection"]["selected_alpha"],
                      "night_rain_recall": tuned["selection"]["selected_night_rain_recall"],
                      "day_clear_f1": tuned["selection"]["selected_day_clear_f1"], "curated_gen": tuned["curated_gen"]},
        "night_rain_recall_delta": tuned["selection"]["selected_night_rain_recall"]
        - base["selection"]["selected_night_rain_recall"],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST1: chọn ngưỡng Label Trust từ tập kiểm tay")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"))
    ap.add_argument("--out", default=str(LAB / "stretch" / "st1_tune_trust.json"))
    args = ap.parse_args(argv)
    paths = [Path(args.data), LAB / "tests" / "fixtures" / "P1", LAB / "tests" / "fixtures" / "P2"]
    runs = [run_one(p, stress) for stress in (False, True) for p in paths]
    out = {"min_clean_precision": MIN_PRECISION, "runs": runs}
    write_json(Path(args.out), out)
    for r in out["runs"]:
        c, d0, d1 = r["chosen"], r["cp5_default"], r["cp5_tuned"]
        print(f"[{r['scenario']}] {r['data']}: khả thi {r['feasible_points']}/{r['grid_points']} điểm; chọn min_iou={c['min_iou']:.2f}, "
              f"min_score={c['min_score']:.2f} (giữ {c['kept_total']} vs mặc định {r['default']['kept_total']}, "
              f"precision kiểm tay {c['clean_precision_kept']:.2f}); NR recall CP5 {d0['night_rain_recall']:.3f} -> "
              f"{d1['night_rain_recall']:.3f} (alpha {d0['alpha']} -> {d1['alpha']})")
    print(f"Đã ghi {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
