"""CP2 · Cổng kiểm chứng độ tin cậy nhãn của dữ liệu AI sinh (Label Trust Filter)."""
from __future__ import annotations

import numpy as np


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Tính diện tích của mảng N hộp giới hạn [x1, y1, x2, y2].

    Hộp suy biến hoặc không hợp lệ (x2 <= x1 hoặc y2 <= y1, ví dụ [-1, -1, -1, -1]) phải có diện tích bằng 0.0.
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    # Sửa B2: chặn chiều rộng/cao âm về 0 trước khi nhân, để hộp ngược (x2<x1, y2<y1) không cho diện tích dương.
    w = np.maximum(boxes[:, 2] - boxes[:, 0], 0.0)
    h = np.maximum(boxes[:, 3] - boxes[:, 1], 0.0)
    return w * h


def box_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Tính IoU (Intersection over Union) từng cặp giữa hai mảng hộp cùng kích thước (N, 4).

    Mỗi hàng có dạng [x1, y1, x2, y2]. Nếu một trong hai hộp có diện tích <= 0 (ví dụ hộp rỗng [-1, -1, -1, -1]),
    IoU của cặp đó bằng 0.0.

    Ví dụ:
        box_a = [[0, 0, 10, 10]], box_b = [[5, 0, 15, 10]]
        -> diện tích giao = 50, diện tích hợp = 100 + 100 - 50 = 150 -> IoU = 1/3 ≈ 0.333333.
    """
    a = np.asarray(boxes_a, dtype=float).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=float).reshape(-1, 4)
    area_a = box_area(a)
    area_b = box_area(b)
    inter = np.column_stack([
        np.maximum(a[:, 0], b[:, 0]),
        np.maximum(a[:, 1], b[:, 1]),
        np.minimum(a[:, 2], b[:, 2]),
        np.minimum(a[:, 3], b[:, 3]),
    ])
    inter_area = box_area(inter)
    union = area_a + area_b - inter_area
    valid = (area_a > 0) & (area_b > 0) & (union > 0)
    iou = np.zeros(len(a), dtype=float)
    iou[valid] = inter_area[valid] / union[valid]
    return iou


def filter_label_trust(
    gen_pack: dict,
    min_iou: float = 0.60,
    min_score: float = 0.55,
    max_ghosts: int = 0,
) -> tuple[np.ndarray, dict]:
    """Lọc mẫu AI sinh bị lỗi nhãn bằng detector độc lập (verifier).

    Xét từng mẫu theo đúng thứ tự ưu tiên loại trừ (mỗi mẫu bị loại chỉ tính vào nguyên nhân đầu tiên khớp):
        1. Thiếu vật ("missing_object"): `verifier_scores < min_score` HOẶC `box_area(verifier_boxes) <= 0`.
        2. Lệch hộp ("low_iou")        : `box_iou(prompt_boxes, verifier_boxes) < min_iou`.
        3. Thừa vật ma ("unlabeled_ghost"): `ghost_count > max_ghosts`.
        4. Các mẫu qua cả 3 cổng trên được giữ (`keep_mask[i] = True`).

    Trả về `(keep_mask, report)` với `report` gồm:
        `total`, `kept`, `retention_rate`, `dropped_missing`, `dropped_low_iou`, `dropped_ghost`.
    """
    prompt_boxes = np.asarray(gen_pack["prompt_boxes"], dtype=float).reshape(-1, 4)
    verifier_boxes = np.asarray(gen_pack["verifier_boxes"], dtype=float).reshape(-1, 4)
    scores = np.asarray(gen_pack["verifier_scores"], dtype=float).ravel()
    ghosts = np.asarray(gen_pack["ghost_count"]).ravel()
    n = len(scores)

    is_missing = (scores < min_score) | (box_area(verifier_boxes) <= 0)
    is_low_iou = (~is_missing) & (box_iou(prompt_boxes, verifier_boxes) < min_iou)
    is_ghost = (~is_missing) & (~is_low_iou) & (ghosts > max_ghosts)
    keep_mask = ~(is_missing | is_low_iou | is_ghost)

    kept = int(np.sum(keep_mask))
    report = {
        "total": int(n),
        "kept": kept,
        "retention_rate": float(kept / n) if n > 0 else 0.0,
        "dropped_missing": int(np.sum(is_missing)),
        "dropped_low_iou": int(np.sum(is_low_iou)),
        "dropped_ghost": int(np.sum(is_ghost)),
    }
    return keep_mask, report


def audit_filter_quality(
    keep_mask: np.ndarray,
    audit_mask: np.ndarray,
    audit_is_clean: np.ndarray,
) -> dict:
    """Đo chất lượng cổng lọc trên tập con đã kiểm tay (human audit subset — Slide 75).

    Tham số:
        keep_mask      : mảng bool (N,) toàn bộ gen_pool từ filter_label_trust.
        audit_mask     : mảng bool (N,) đánh dấu M mẫu đã được người kiểm tay.
        audit_is_clean : mảng {0, 1} dài M (1 = mẫu thật sự sạch, 0 = mẫu lỗi nhãn).

    Trả về dict:
        - "kept_in_audit"          : số mẫu được giữ trong tập kiểm tay.
        - "clean_precision_kept"   : tỷ lệ mẫu sạch trong nhóm được giữ (0.0 nếu kept_in_audit == 0).
        - "dirty_rejection_recall" : tỷ lệ mẫu bẩn (audit_is_clean == 0) đã bị loại thành công (1.0 nếu không có mẫu bẩn).
        - "residual_noise_rate"    : 1.0 - clean_precision_kept (0.0 nếu kept_in_audit == 0).
    """
    keep_mask = np.asarray(keep_mask, dtype=bool).ravel()
    audit_mask = np.asarray(audit_mask, dtype=bool).ravel()
    is_clean = np.asarray(audit_is_clean).astype(int).ravel() == 1

    kept_audit = keep_mask[audit_mask]  # dài M, cùng thứ tự với audit_is_clean
    kept_in_audit = int(np.sum(kept_audit))
    clean_kept = int(np.sum(kept_audit & is_clean))
    n_dirty = int(np.sum(~is_clean))
    dirty_rejected = int(np.sum((~kept_audit) & (~is_clean)))

    clean_precision = float(clean_kept / kept_in_audit) if kept_in_audit > 0 else 0.0
    return {
        "kept_in_audit": kept_in_audit,
        "clean_precision_kept": clean_precision,
        "dirty_rejection_recall": float(dirty_rejected / n_dirty) if n_dirty > 0 else 1.0,
        "residual_noise_rate": (1.0 - clean_precision) if kept_in_audit > 0 else 0.0,
    }
