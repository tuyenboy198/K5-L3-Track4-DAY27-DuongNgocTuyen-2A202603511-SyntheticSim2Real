"""ST2 · Tuyển chọn mẫu khó (Hard-Example Curation) tiết kiệm ngân sách.

Chạy từ thư mục gốc repo:
    python stretch/hard_mining.py [--data data/my_data]

Quy trình (dùng đúng các bước CP2–CP4 của `run.py all` để có kho tổng hợp đã làm sạch):
    1. Kho tổng hợp sạch = gen_pool qua Label Trust + khử rò rỉ/trùng lặp, cộng sim đã làm sạch + Targeted DR (seed 12).
    2. Chấm độ bất định của `det-v1` (model chỉ học dữ liệu thật train): u = |p - 0.5|.
    3. Hard-mining 50 %: giữ một nửa kho có u nhỏ nhất (gần biên quyết định nhất; hoà thì chỉ số nhỏ trước).
       Random 50 %: giữ một nửa kho chọn ngẫu nhiên, lặp 10 seed rồi lấy trung bình để bớt nhiễu.
       Tham chiếu thêm: dùng toàn bộ kho (100 %).
    4. Với từng tỷ lệ alpha của `run.py` (cùng ngân sách: tổng trọng số = số mẫu thật train), huấn luyện head,
       đo Recall đêm mưa / F1 & Recall ban ngày trên val thật, và chọn alpha* bằng `select_mix_ratio` (max_day_drop 4 %).

Kết quả: `stretch/st2_hard_mining.json` và `stretch/fig_st2_hard_mining.png` (không ghi vào `results/`).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

LAB = Path(__file__).resolve().parents[1]
if str(LAB) not in sys.path:
    sys.path.insert(0, str(LAB))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lib.io import load_pack, write_json  # noqa: E402
from lib.model import train_detector_head  # noqa: E402
from run import ALPHAS, MAX_DAY_DROP  # noqa: E402
from starter import audit, curation, label_trust, mixing, sim_adapt  # noqa: E402

N_RANDOM_SEEDS = 10


def curated_pool(pack):
    R, G, S = pack.real, pack.gen, pack.sim
    hv = R["honest_val_mask"].astype(bool)
    tk, _ = label_trust.filter_label_trust(G)
    gk, _ = curation.dedup_and_decontaminate(G["emb"], tk, R["emb"][hv])
    csX, csy, _ = sim_adapt.sanitize_sim_pool(S["emb"], S["label"], max_abs=20.0)
    gs = sim_adapt.estimate_real_gap(csX, R["unlabeled_night_rain_emb"])
    sim_dr = sim_adapt.apply_targeted_dr(csX, gs, seed=12)
    return np.vstack([G["emb"][gk], sim_dr]), np.concatenate([G["label"][gk], csy])


def sweep(X_tr, y_tr, X_va, y_va, sl_va, sX, sy) -> list[dict]:
    rows = []
    for a in ALPHAS:
        Xm, ym, wm = mixing.make_same_budget_mix(X_tr, y_tr, sX, sy, a)
        sm = audit.slice_metrics(y_va, train_detector_head(Xm, ym, wm).predict_proba(X_va), sl_va)
        rows.append({
            "alpha": a,
            "night_rain_recall": sm["per_slice"]["night_rain"]["recall"],
            "night_rain_f1": sm["per_slice"]["night_rain"]["f1"],
            "day_clear_recall": sm["per_slice"]["day_clear"]["recall"],
            "day_clear_f1": sm["per_slice"]["day_clear"]["f1"],
        })
    return rows


def summarize(rows: list[dict]) -> dict:
    sel = mixing.select_mix_ratio(rows, max_day_drop=MAX_DAY_DROP)
    return {"selected_alpha": sel["selected_alpha"], "night_rain_recall": sel["selected_night_rain_recall"],
            "day_clear_f1": sel["selected_day_clear_f1"], "rejected_alphas": sel["rejected_alphas"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST2: hard-mining 50 % so với random 50 % ở cùng ngân sách")
    ap.add_argument("--data", default=str(LAB / "data" / "my_data"))
    ap.add_argument("--out", default=str(LAB / "stretch" / "st2_hard_mining.json"))
    ap.add_argument("--fig", default=str(LAB / "stretch" / "fig_st2_hard_mining.png"))
    args = ap.parse_args(argv)

    pack = load_pack(Path(args.data))
    R = pack.real
    hv = R["honest_val_mask"].astype(bool)
    X_tr, y_tr = R["emb"][~hv], R["label"][~hv]
    X_va, y_va, sl_va = R["emb"][hv], R["label"][hv], R["slice_id"][hv]

    cX, cy = curated_pool(pack)
    n_half = len(cy) // 2

    v1 = train_detector_head(X_tr, y_tr)
    p = v1.predict_proba(cX)
    u = np.abs(p - 0.5)
    hard_idx = np.lexsort((np.arange(len(u)), u))[:n_half]  # u tăng dần, hoà thì chỉ số nhỏ trước

    full_rows = sweep(X_tr, y_tr, X_va, y_va, sl_va, cX, cy)
    hard_rows = sweep(X_tr, y_tr, X_va, y_va, sl_va, cX[hard_idx], cy[hard_idx])

    rand_runs = []
    for s in range(N_RANDOM_SEEDS):
        idx = np.random.default_rng(s).choice(len(cy), size=n_half, replace=False)
        rand_runs.append(sweep(X_tr, y_tr, X_va, y_va, sl_va, cX[idx], cy[idx]))
    keys = ("night_rain_recall", "night_rain_f1", "day_clear_recall", "day_clear_f1")
    rand_rows = [{"alpha": a, **{k: float(np.mean([run[i][k] for run in rand_runs])) for k in keys},
                  "night_rain_recall_std": float(np.std([run[i]["night_rain_recall"] for run in rand_runs]))}
                 for i, a in enumerate(ALPHAS)]
    rand_selected = [summarize(run) for run in rand_runs]

    out = {
        "pool_size": int(len(cy)),
        "subset_size": int(n_half),
        "pool_pos_rate": float(np.mean(cy)),
        "hard_pos_rate": float(np.mean(cy[hard_idx])),
        "hard_mean_abs_p_minus_half": float(np.mean(u[hard_idx])),
        "pool_mean_abs_p_minus_half": float(np.mean(u)),
        "full_100pct": {"sweep": full_rows, "selection": summarize(full_rows)},
        "hard_50pct": {"sweep": hard_rows, "selection": summarize(hard_rows)},
        "random_50pct_mean_of_10_seeds": {
            "sweep": rand_rows,
            "selection_mean_night_rain_recall": float(np.mean([r["night_rain_recall"] for r in rand_selected])),
            "selection_mean_day_clear_f1": float(np.mean([r["day_clear_f1"] for r in rand_selected])),
            "selected_alphas": [r["selected_alpha"] for r in rand_selected],
        },
    }
    write_json(Path(args.out), out)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    alphas_pct = [100 * a for a in ALPHAS]
    for rows, lab, st in ((full_rows, "Toàn bộ kho (100 %)", ":"), (hard_rows, "Hard-mining 50 %", "-"),
                          (rand_rows, "Random 50 % (TB 10 seed)", "--")):
        axes[0].plot(alphas_pct, [100 * r["night_rain_recall"] for r in rows], st, marker="o", label=lab)
        axes[1].plot(alphas_pct, [100 * r["day_clear_f1"] for r in rows], st, marker="o", label=lab)
        axes[2].plot([100 * r["day_clear_f1"] for r in rows], [100 * r["night_rain_recall"] for r in rows], st,
                     marker="o", label=lab)
    base_f1 = 100 * full_rows[0]["day_clear_f1"]
    axes[1].axhline(base_f1 - 100 * MAX_DAY_DROP, color="tab:red", ls="--", lw=1, label="Ngưỡng bảo vệ (−4 điểm %)")
    axes[2].axvline(base_f1 - 100 * MAX_DAY_DROP, color="tab:red", ls="--", lw=1, label="Ngưỡng bảo vệ")
    axes[0].set_title("Recall đêm mưa (val thật)")
    axes[1].set_title("F1 ban ngày (val thật)")
    axes[2].set_title("Mặt phẳng đánh đổi (mỗi điểm = một α)")
    for ax in axes[:2]:
        ax.set_xlabel("Tỷ lệ dữ liệu tổng hợp α (%)")
    axes[2].set_xlabel("F1 ban ngày (%)")
    axes[2].set_ylabel("Recall đêm mưa (%)")
    axes[2].invert_xaxis()
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("%")
    fig.suptitle("ST2 · Hard-mining vs chọn ngẫu nhiên ở cùng ngân sách")
    fig.tight_layout()
    fig.savefig(args.fig, dpi=120)

    for name, block in (("100 %", out["full_100pct"]), ("hard 50 %", out["hard_50pct"])):
        s = block["selection"]
        print(f"{name:10s}: alpha*={s['selected_alpha']}, NR recall={s['night_rain_recall']:.3f}, DC F1={s['day_clear_f1']:.3f}")
    rb = out["random_50pct_mean_of_10_seeds"]
    print(f"random 50 %: alpha* {rb['selected_alphas']}, NR recall TB={rb['selection_mean_night_rain_recall']:.3f}, "
          f"DC F1 TB={rb['selection_mean_day_clear_f1']:.3f}")
    print(f"Đã ghi {args.out} và {args.fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
