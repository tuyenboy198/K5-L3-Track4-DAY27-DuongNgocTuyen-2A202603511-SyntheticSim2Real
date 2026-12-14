# Phần mở rộng (Stretch) · Lab Day 27 · MSHV 2A202603511

Hai script nằm trong `stretch/`, chạy từ thư mục gốc repo; kết quả ghi trong `stretch/` (không đụng `results/`):

```bash
python stretch/tune_trust.py     # ST1 -> stretch/st1_tune_trust.json
python stretch/hard_mining.py    # ST2 -> stretch/st2_hard_mining.json, stretch/fig_st2_hard_mining.png
```

## ST1 · Tự chọn ngưỡng Label Trust từ tập kiểm tay (`stretch/tune_trust.py`)

**Cách làm.**

1. Quét lưới `min_iou` × `min_score` ∈ {0,05; 0,10; …; 0,95} (361 điểm, `max_ghosts = 0`), đo `clean_precision_kept` trên 60 mẫu kiểm tay.
2. Trong các điểm đạt `clean_precision_kept ≥ 0,98`, lấy vùng P giữ được **nhiều mẫu kiểm tay nhất**.
3. Chọn điểm **nằm sâu nhất trong P**: khoảng cách Chebyshev (theo bước lưới) tới điểm ngoài P hoặc tới mép lưới là lớn nhất.

**Một bài học trong lúc làm.** Phiên bản đầu tối đa hoá *tổng số mẫu giữ trên toàn `gen_pool`* và chọn ngay `min_iou = 0,05`, tức gần như tắt cổng lệch hộp. Nó giữ 422 mẫu thay vì 421, và mẫu thêm vào gần như chắc chắn là một mẫu lệch hộp bẩn nằm **ngoài** 60 mẫu kiểm tay. Precision trên tập kiểm tay vẫn báo 100 % nên không thể phát hiện. Với 60 mẫu, tập kiểm tay không đủ để kiểm chứng precision 98 % ở mép vùng. Vì vậy em đổi sang tối đa hoá đại lượng kiểm chứng được (số mẫu kiểm tay giữ lại) và chọn tâm vùng, xa mọi biên.

**Kết quả** (`stretch/st1_tune_trust.json`):

| Kịch bản | Dữ liệu | Điểm khả thi | Ngưỡng chọn (`min_iou`, `min_score`) | Mẫu giữ: mặc định → chọn | Recall đêm mưa CP5: mặc định → chọn |
|---|---|---|---|---|---|
| Gốc | MSHV 2A202603511 | 342/361 | (0,45; 0,40) | 421 → 421 | 0,867 → 0,867 |
| Gốc | P1 / P2 | 342 / 358 | (0,45; 0,40) / (0,40; 0,40) | 417 → 417 / 444 → 444 | 0,950 → 0,950 / 0,967 → 0,967 |
| Verifier nhiễu | MSHV 2A202603511 | 316/361 | (0,25; 0,30) | **317 → 421** | 0,867 → 0,867 |
| Verifier nhiễu | P1 / P2 | 299 / 317 | (0,25; 0,30) / (0,25; 0,25) | **302 → 417 / 318 → 443** | 0,950 → 0,950 / 0,967 → 0,967 |

"Verifier nhiễu" là kịch bản stress tất định (seed 2027): điểm verifier bị trừ ngẫu nhiên U(0; 0,30) và hộp bị rung N(0; 10 px), mô phỏng một detector kiểm chứng yếu hơn.

**Nhận xét.**

- Trên dữ liệu gốc, verifier tách sạch hai nhóm: mẫu sạch có điểm 0,72–0,98 và IoU ~0,9, còn mẫu ảo giác có điểm ≤ 0,35 hoặc hộp lệch 68–135 px. Vùng an toàn rất rộng (210 điểm lưới cho cùng kết quả kiểm tay), nên ngưỡng mặc định (0,60; 0,55) đã nằm trong vùng an toàn và tối ưu hoá không đổi kết quả.
- Khi verifier yếu đi, ngưỡng cố định **loại nhầm khoảng 25 % mẫu sạch** (421 → 317). Ngưỡng tự chọn từ tập kiểm tay khôi phục đúng 421 mẫu, bằng số mẫu sạch ở kịch bản gốc, tức không nhận thêm mẫu bẩn, và precision kiểm tay vẫn 100 %.
- Recall đêm mưa ở CP5 **không đổi** (0,867; α* = 0,30 ở cả hai). Lý do: kho tổng hợp sau lọc (237 hoặc 311 mẫu sinh, cộng 407 mẫu sim) đã dư so với ngân sách α·B, nên đêm mưa bị giới hạn bởi đánh đổi với ban ngày chứ không bởi số lượng mẫu sinh. ST1 có giá trị khi dữ liệu sinh khan hiếm hoặc verifier thay đổi; khi đó tự chọn ngưỡng tránh lãng phí ~25 % ngân sách sinh ảnh.

## ST2 · Tuyển chọn mẫu khó tiết kiệm ngân sách (`stretch/hard_mining.py`)

**Cách làm.**

1. Kho tổng hợp đã làm sạch (718 mẫu = 311 mẫu sinh + 407 mẫu sim đã Targeted DR, đúng như CP5).
2. Chấm độ bất định của `det-v1` (`u = |p − 0,5|`) và giữ 359 mẫu có `u` nhỏ nhất (hard-mining 50 %). So với random 50 % (trung bình 10 seed) và với toàn bộ kho.
3. Mỗi cách quét đủ 7 mức α của `run.py` ở cùng ngân sách, rồi chọn α* bằng `select_mix_ratio` (`max_day_drop = 4 %`).

Kho hard-mining vẫn cân bằng lớp (49,6 % dương so với 50,7 % của cả kho); `u` trung bình 0,148 so với 0,277 của cả kho.

**Kết quả** (`stretch/st2_hard_mining.json`, `stretch/fig_st2_hard_mining.png`):

| α | Đêm mưa: hard 50 % | Đêm mưa: random 50 % | F1 ban ngày: hard 50 % | F1 ban ngày: random 50 % |
|---|---|---|---|---|
| 0,10 | 0,700 | 0,752 | 0,978 | 0,974 |
| 0,30 | 0,783 | 0,855 | 0,967 | 0,955 |
| 0,45 | 0,850 | 0,900 | 0,956 | 0,936 |
| 0,85 | 0,917 | 0,982 | 0,886 | 0,833 |

| Cách chọn | α* | Recall đêm mưa tại α* | F1 ban ngày tại α* |
|---|---|---|---|
| Toàn bộ kho (100 %) | 0,30 | 0,867 | 0,956 |
| Hard-mining 50 % | 0,45 | 0,850 | 0,956 |
| Random 50 % (TB 10 seed, α* = 0,30 ở cả 10 seed) | 0,30 | 0,855 | 0,955 |

**Nhận xét.**

- Ở **cùng α**, hard-mining cho Recall đêm mưa *thấp hơn* nhưng F1 ban ngày *cao hơn* random. Trên mặt phẳng đánh đổi (panel 3 của hình), hai đường **trùng nhau**: hard-mining chỉ giống như dùng α nhỏ hơn, không đẩy được đường biên ra ngoài. Sau khi áp ràng buộc bảo vệ ban ngày, hai cách gần như hoà (0,850 so với 0,855; chênh nằm trong độ lệch chuẩn ~0,013 của random). Cả hai cùng ngân sách nửa kho chỉ kém dùng toàn bộ kho khoảng 1–1,7 điểm %.
- **Vì sao hard-mining theo `det-v1` không thắng:** `det-v1` học trên dữ liệu thật gần như không có đêm mưa (12 khung), nên trọng số của nó nằm chủ yếu ở kênh ban ngày; kênh mưa gần như chưa được học. Độ bất định `|p − 0,5|` của `v1` vì thế đo "mẫu này nằm gần biên **theo kênh ban ngày**", chứ không đo lượng thông tin về đặc trưng mưa. Các mẫu `v1` tự tin là những mẫu có vết nhiễu kênh ban ngày mạnh của dữ liệu tổng hợp (ngược dấu với nhãn ban ngày). Bỏ chúng đi làm F1 ban ngày đỡ tụt, nhưng cũng bỏ bớt tín hiệu, nên đường cong chỉ trượt dọc biên. Đây là bài toán *cold-start* kinh điển của active learning: model chấm độ bất định phải từng thấy miền đích thì độ bất định mới có ý nghĩa.
- **Đề xuất:** chấm độ bất định bằng một model đã thích nghi miền đích (ví dụ model ở α* hoặc ensemble), hoặc kết hợp độ bất định với độ đa dạng (chọn theo cụm embedding) để tránh dồn ngân sách vào một vùng hẹp.
