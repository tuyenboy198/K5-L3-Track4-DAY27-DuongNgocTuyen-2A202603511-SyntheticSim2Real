# Báo cáo Lab Day 27 · Dữ liệu tổng hợp và Sim-to-Real cho ca hiếm

- **MSHV:** 2A202603511
- **Họ và tên:** Dương Ngọc Tuyên
- **Lớp (L3/L4):** L3

## 1. Dự đoán

Điền 5 dự đoán **trước khi** chạy `python run.py all` (kiểm tra bằng `python run.py check CP0`):

| # | Câu hỏi | Dự đoán |
|---|---|---|
| 1 | Khi chia tập ngẫu nhiên theo từng khung hình thay vì theo cảnh video (`scene_id`), Recall nhóm đêm mưa trên tập kiểm định sẽ thay đổi theo chiều nào và vì sao? | Tăng mạnh (dự đoán khoảng +20 đến +30 điểm %). Các khung liền kề của một cảnh gần như trùng nhau (cùng nền tĩnh, cùng nhãn cảnh), nên khi chia theo khung, model chỉ cần "nhớ cảnh" là đoán đúng khung val. Đêm mưa bị thổi phồng nhiều nhất vì ở bản chia đúng model gần như chưa thấy cảnh đêm mưa nào (chỉ 2 cảnh train). |
| 2 | Nếu trộn thẳng lô dữ liệu AI sinh (`gen_pool`) chưa qua kiểm chứng nhãn vào tập huấn luyện, chuyện gì xảy ra với Recall đêm mưa và ban ngày? | Recall đêm mưa chỉ tăng ít (nhãn ảo giác kéo ngược: mẫu "thiếu vật" mang nhãn 1 nhưng đặc trưng âm, mẫu "vật ma" mang nhãn 0 nhưng đặc trưng dương), còn ban ngày tụt rõ rệt (F1 giảm hơn 10 điểm %) vì biên quyết định bị đẩy lệch và báo động giả tăng. |
| 3 | Lặp lại (oversample) 24 khung đêm mưa thật lên 15 lần có mang lại lượng thông tin tương đương 360 mẫu mới độc lập không? | Không. Lặp lại không thêm thông tin mới: cỡ mẫu hiệu dụng Kish (ESS) sẽ thấp hơn nhiều so với số lượt danh nghĩa, thậm chí thấp hơn cả số mẫu thật ban đầu, vì trọng số dồn vào một nhóm rất nhỏ. Model sẽ học thuộc vài cảnh đêm mưa đó chứ không tổng quát được. |
| 4 | Trong hai cách sửa dữ liệu 3D Simulator: thêm nhiễu thật rộng (rớt tín hiệu 78 %, nhiễu biên độ ±340 %) hay thêm nhiễu khớp thống kê của log đêm mưa thật chưa gán nhãn, cách nào cho kết quả tốt hơn trên dữ liệu thật? | Nhiễu khớp thống kê (Targeted DR) tốt hơn rõ. Nhiễu quá rộng (hệ số co giãn trong khoảng [-2,4; 4,4] có thể đảo dấu đặc trưng, cộng rớt 78 %) phá huỷ chính tín hiệu nhãn của sim nên gần như không giúp đêm mưa. Targeted DR căn đúng tâm, thang đo và tỷ lệ rớt tín hiệu của log thật nên chuyển được tín hiệu sang miền thật. |
| 5 | Khi tăng tỷ lệ dữ liệu tổng hợp sạch `α` lên rất cao (85 %), chỉ số nào sẽ cảnh báo hiện tượng quên nhóm cũ (catastrophic forgetting) trên tập kiểm định thật? | `day_clear_f1` (và precision ban ngày, tức FPR ban ngày) trên tập kiểm định **thật** sẽ tụt trước tiên, kế đến `day_clear_recall` và `macro_recall`. Recall đêm mưa vẫn tăng nên nếu chỉ nhìn đêm mưa (hoặc chấm trên tập lẫn ảnh sinh) sẽ không thấy cảnh báo. |

## 2. Kiểm toán ban đầu và rò rỉ cảnh (CP1)

- Recall `v1` khi chia đúng theo cảnh (`honest_split`): ban ngày `day_clear` = **0,983**, đêm mưa `night_rain` = **0,417**, `macro_recall` = **0,842** (Recall tổng `overall` = 0,873).
- Recall `v1` khi chia sai theo khung (`leaky_split`): đêm mưa `night_rain` = **0,818**, độ thổi phồng `optimism_gap` = **+0,402** (+40,2 điểm %).
- Giải thích ngắn gọn vì sao điểm tổng (`overall`) và bản chia sai theo khung che khuất sự cố đêm mưa (đối chiếu `results/fig_cp1_slices.png`):
  - **Điểm tổng bị pha loãng.** Tập val thật có 612 khung, trong đó 360 khung là ban ngày (Recall 0,983) và chỉ 120 khung đêm mưa. Vì vậy Recall tổng vẫn đạt 0,873, nghe như "đủ tốt", trong khi ca hiếm chỉ đạt 0,417. `macro_recall` (0,842) và bảng theo lát cắt mới lộ ra sự cố.
  - **Bản chia theo khung rò rỉ 100 %.** `leaky_leakage_check` cho thấy 216 cảnh xuất hiện ở cả train lẫn val, `leaked_val_ratio = 1,0`: mỗi cảnh đưa 2 khung vào val và 4 khung vào train. Nhãn được gán theo cảnh, và 10 kênh đặc trưng 22–31 là nền tĩnh riêng của từng cảnh. Model chỉ cần nhớ "nền cảnh → nhãn" là đoán đúng khung val. Ngoài ra, bản chia sai cho đêm mưa 88 khung train (từ cả 22 cảnh) thay vì 12 khung (2 cảnh).
  - Trên biểu đồ, ba lát cắt dễ gần như không đổi giữa hai cách chia (0,96–1,0), chỉ đêm mưa nhảy từ 42 % lên 82 %. Rò rỉ thổi phồng đúng chỗ yếu nhất, nên nếu tin bản chia sai, đội sẽ phát hành `v1` mà không biết robot "mù" vào đêm mưa.
  - Kiểm chứng thêm: `group_scene_split(seed=42)` tự cài cho kết quả `shared_scene_count = 0`.

## 3. Phễu làm sạch dữ liệu AI sinh và cỡ mẫu hiệu dụng (CP2–CP3)

| Giai đoạn | Số mẫu còn lại / bị loại | Nhận xét từ `results/cp2_label_trust.json` & `cp3_curation.json` |
|---|---|---|
| Tổng mẫu `gen_pool` ban đầu | 640 mẫu | Khoảng 34 % mẫu bị lỗi nhãn ảo giác (tham số sinh `halluc_rate = 0,342`), cộng thêm mẫu gần trùng và mẫu rò rỉ từ val. |
| Bị loại do ảo giác thiếu vật / lệch hộp / vật ma | Loại 219 (73 thiếu vật + 73 lệch hộp + 73 vật ma), còn 421 (giữ 65,8 %) | Precision mẫu sạch trên tập kiểm tay = **100 %** (43/43 mẫu giữ đều sạch; `dirty_rejection_recall = 100 %`). Thứ tự ưu tiên thiếu vật → lệch hộp → vật ma bảo đảm mỗi mẫu chỉ bị đếm một lần: 421 + 219 = 640. |
| Bị loại do rò rỉ tập kiểm định & trùng lặp | Loại 110 (26 rò rỉ val + 84 gần trùng), còn 311; chọn tiếp 140 mẫu bất định nhất theo ngân sách | 26 mẫu loại do rò rỉ khớp đúng `leak_count = 26` của bộ sinh. Khử rò rỉ chạy **trước** khử trùng, nên mẫu rò rỉ không thể "giữ chỗ" làm mẫu gốc. Sau lọc, không còn mẫu nào có cosine ≥ 0,95 với `real_val`. |
| Cỡ mẫu hiệu dụng `ESS` khi oversample ×15 | ESS = **215,3** | So với số lượt danh nghĩa = **852** (684 khung train, trong đó 12 khung đêm mưa được nhân ×15). ESS chỉ bằng 25 % số lượt danh nghĩa, và **thấp hơn cả 684 khung thật ban đầu**: lặp lại làm giảm thông tin hiệu dụng của toàn tập. 852 mẫu mới độc lập sẽ có ESS = 852. |

Ghi chú: dữ liệu MSHV của em có 12 khung đêm mưa train (2 cảnh × 6 khung), không phải 24 khung như câu hỏi 3. Kết luận không đổi: oversample ×15 bị trần ESS. Ở CP5, cách này chỉ đưa Recall đêm mưa lên 0,617 (cùng ngân sách), trong khi dữ liệu tổng hợp đã lọc đạt 0,867. Lý do: 12 khung đó chỉ đến từ 2 cảnh, nên model học thuộc 2 nền cảnh chứ không học được đặc trưng mưa.

## 4. Thu hẹp khoảng cách Sim-to-Real (CP4)

- Tỷ lệ rớt tín hiệu cảm biến ước lượng từ log đêm mưa chưa gán nhãn `dropout_p` = **0,258** (tham số thật của bộ sinh là 0,265, sai lệch < 1 điểm %), khoảng cách chuẩn L2 `mean_l2_gap` = **10,17**. Bước làm sạch đã loại 13/420 khung sim lỗi render (9 NaN/Inf + 4 gai nhiễu), giữ 407.
- Đối chiếu Recall đêm mưa và ban ngày của 4 cấu hình trong `results/cp4_sim_adapt.json`:

| Cấu hình | Recall đêm mưa | Recall ban ngày | F1 ban ngày |
|---|---|---|---|
| `real_only` | 0,417 | 0,983 | 0,986 |
| `raw_sim` | 0,500 | 0,611 | 0,649 |
| `wide_dr` | 0,567 | 0,956 | 0,958 |
| `targeted_dr` | **0,867** | 0,956 | 0,953 |

  - **`raw_sim` thất bại cả hai phía.** Sim chưa hiệu chỉnh có kênh mưa (16–21) bị phóng đại ×3,84 và dịch tâm +1,545 × 2,2 × `W_RAIN`; kênh ban ngày bị nén ×0,35 và dịch tâm +1,545 × 1,4 × `W_DAY` cho **cả hai lớp**. Model thấy một khối lớn mẫu có kênh ban ngày lệch hẳn sang phía "dương" nhưng nhãn cân bằng, nên học sai trọng số và bias ban ngày (F1 ban ngày sập còn 0,649). Ngưỡng học trên kênh mưa phóng đại cũng không khớp biên độ thật, và sim không có rớt tín hiệu, nên Recall đêm mưa chỉ lên 0,50.
  - **`wide_dr` quá rộng.** Với `jitter_range = 3,4`, hệ số co giãn rải đều trong [-2,4; 4,4], tức khoảng 35 % phần tử bị **đảo dấu** (2,4 / 6,8); cộng thêm rớt 78 % thì tín hiệu nhãn còn rất ít. Sim lúc này gần như nhiễu thuần: không còn phá ban ngày (F1 0,958) nhưng cũng hầu như không dạy được đêm mưa (0,567).
  - **`targeted_dr` thắng vì khớp đúng 3 thống kê của log thật.** Nó chuẩn hoá từng kênh rồi đưa về tâm và thang đo của phần tín hiệu **còn sống** (`|x| > zero_tol`) trong log thật, sau đó áp rớt tín hiệu 25,8 %. Recall đêm mưa tăng +45 điểm % so với `real_only` (+36,7 so với `raw_sim`), đổi lại F1 ban ngày giảm 3,3 điểm %. Nếu tính mean/std trên cả các số 0, phương sai sẽ bị thu hẹp hai lần (một lần ở bước ước lượng, một lần ở bước dropout).

## 5. Quyết định tỷ lệ trộn, hiệu chuẩn ngưỡng và bàn giao `det-v2` (CP5)

- Tỷ lệ trộn được chọn `α*` = **0,30**. Các tỷ lệ bị loại do vi phạm ngưỡng bảo vệ `day_clear_f1` (`max_day_drop = 4,0 %`): **0,45; 0,65; 0,85** (F1 ban ngày lần lượt 0,937; 0,907; 0,829, dưới mức tối thiểu 0,946 = 0,986 − 0,04). Ở `α = 0,45`, Recall ban ngày 0,944 vẫn sát ngưỡng nhưng F1 đã tụt vì precision giảm, đúng lý do phải bảo vệ cả F1 lẫn Recall.
- Ngưỡng quyết định tối ưu sau hiệu chuẩn `calibrated_threshold` = **0,50** (FPR ban ngày = **0,05**, vừa chạm ràng buộc `max_day_fpr = 0,05`; F1 đêm mưa 0,920), sai số hiệu chuẩn `ECE` = **0,036**.
- So sánh ở cùng ngân sách huấn luyện trên tập kiểm định thật (`results/cp5_mixing.json`):
  - `v1` (`α = 0`): đêm mưa = **0,417**, F1 ban ngày = **0,986**.
  - Trộn bừa chưa lọc (`α = 0,30`): đêm mưa = **0,483**, F1 ban ngày = **0,793**.
  - `det-v2` đã lọc + Targeted DR tại `α*`: đêm mưa = **0,867**, F1 ban ngày = **0,956**.
  - Đối chứng thêm, oversample đêm mưa thật ×15: đêm mưa 0,617, F1 ban ngày 0,975.
- Vì sao đường chấm trên tập kiểm tra có lẫn ảnh sinh (`corrupted_synth_test_recall` trong `fig_cp5_mixing.png`) lại dẫn tới quyết định sai nếu dùng làm thước đo phát hành?
  - Tập "bẫy" gồm 240 mẫu tổng hợp (lấy từ chính kho đã đưa vào huấn luyện) và chỉ 60 khung thật. Nó đo mức model khớp **phân phối sinh** mà nó vừa học, chứ không đo hiệu năng thật.
  - Đường này tăng đơn điệu theo α (0,566 → 0,836 → … → 0,941 ở `α = 0,85`), và ngay ở `α = 0` nó đã báo 0,566, cao hơn Recall đêm mưa thật 0,417. Nếu dùng nó để chọn α, ta sẽ chọn `α = 0,85`, đúng lúc F1 ban ngày thật sập còn 0,829 (−15,7 điểm %) và Recall ban ngày còn 0,85.
  - Tập bẫy gần như không có mẫu ban ngày thật nên không thể thấy hiện tượng quên nhóm cũ. Quy tắc rút ra: tập phát hành phải là dữ liệu **thật**, tách theo cảnh, không chứa ảnh sinh.
- Bốn lỗi cài sẵn `B1`, `B2`, `B3`, `B4` đã tìm thấy ở đâu và gây hậu quả gì nếu không sửa?
  - **B1** (`starter/audit.py::optimism_gap`): trả `honest − leaky` (dấu ngược). Độ thổi phồng +0,40 sẽ hiện thành −0,40, như thể bản chia theo khung còn "khắt khe" hơn, khiến đội bỏ qua lỗi rò rỉ. Đã sửa thành `leaky − honest`.
  - **B2** (`starter/label_trust.py::box_area`): nhân trực tiếp `(x2 − x1) × (y2 − y1)`. Hộp giao của hai hộp rời nhau có `x2 < x1` và `y2 < y1`, nên tích hai số âm thành **diện tích dương**. IoU của các hộp lệch hẳn bị thổi phồng và mẫu "lệch hộp" lọt qua cổng `low_iou`. Đã sửa bằng cách chặn chiều rộng/cao về 0 trước khi nhân.
  - **B3** (`starter/sim_adapt.py::channel_mean_std`): gộp mean/std của toàn ma trận thành một số. Lệch thang đo **theo kênh** (kênh mưa ×3,84, kênh ngày ×0,35) không được chuẩn hoá riêng, nên Targeted DR không khử được gap, và gai NaN/±48 chưa lọc sẽ phá cả con số chung đó. Đã sửa thành `axis=0` với chặn dưới std ≥ 1e-6.
  - **B4** (`starter/mixing.py::expected_calibration_error`): lấy trung bình đều sai số qua các bin. Một bin thưa (1 mẫu) có trọng số ngang bin 9 mẫu, nên ECE ví dụ ra 0,55 thay vì 0,23, làm đánh giá sai độ tin cậy và có thể loại nhầm model tốt. Đã sửa thành tổng có trọng số `n_b / N`.

## 6. Đối chiếu dự đoán và đề xuất cho Buổi 13

- Đối chiếu 5 dự đoán ở mục 1 với kết quả sau khi chạy `python run.py all` (trên dữ liệu MSHV 2A202603511):
  1. **Đúng chiều, lệch về độ lớn.** Dự đoán +20 đến +30 điểm %, thực tế **+40,2** (0,417 → 0,818). Em đánh giá thấp hai cơ chế cộng dồn: (i) 10 kênh nền tĩnh 22–31 có độ lệch chuẩn giữa các cảnh ~1,35, gấp hơn 10 lần nhiễu trong cảnh (~0,12), nên khung val gần như là bản sao khung train; (ii) bản chia sai còn cho đêm mưa 88 khung train thay vì 12.
  2. **Đúng.** Trộn bừa ở α = 0,30 chỉ nâng đêm mưa +6,7 điểm % (0,417 → 0,483) nhưng làm F1 ban ngày tụt **−19,3 điểm %** (0,986 → 0,793), nặng hơn mức "> 10 điểm" em dự đoán. Nguyên nhân: mẫu ảo giác có đặc trưng **ngược hẳn** nhãn (thiếu vật: −1,8 × `W_RAIN` và −1,2 × `W_DAY` nhưng nhãn 1), nên kéo cả trọng số kênh ban ngày đi sai hướng.
  3. **Đúng.** ESS = 215,3, chỉ bằng 25 % số lượt danh nghĩa 852 và thấp hơn cả 684 khung thật. Recall đêm mưa của oversample ×15 là 0,617, thua dữ liệu tổng hợp đã lọc (0,867) ở cùng ngân sách.
  4. **Đúng.** `targeted_dr` 0,867 so với `wide_dr` 0,567 và `raw_sim` 0,500. Điểm em chưa lường trước: `raw_sim` còn phá ban ngày rất nặng (F1 0,649) do sim dịch tâm cả kênh ban ngày.
  5. **Đúng.** Ở α = 0,85: F1 ban ngày 0,829 (−15,7 điểm %), Recall ban ngày 0,85, `macro_recall` giảm từ 0,933 (α = 0,30) xuống 0,911, trong khi Recall đêm mưa vẫn tăng lên 0,983 và đường "bẫy" tăng lên 0,941. Ràng buộc kép F1 + Recall ban ngày loại đúng các α ≥ 0,45.
- Đề xuất bước kiểm định tiếp theo ở Buổi 13 (Day 28) trước khi phát hành `det-v2`:
  1. **Tập test mới, chưa từng dùng để chọn.** α* và ngưỡng đều đã được chọn trên `real_val`, nên số liệu val hơi lạc quan. Cần một tập đêm mưa thật mới, tách theo cảnh (và theo ngày/tuyến đường ghi hình), chỉ dùng một lần cho cổng phát hành.
  2. **Phát lại nhật ký (log replay) và kiểm thử vòng kín theo cảnh.** Đo theo từng lát cắt, có khoảng tin cậy bootstrap theo **cảnh** (không theo khung), vì 120 khung đêm mưa thật chỉ đến từ 20 cảnh.
  3. **Cổng phát hành nhiều điều kiện**, đều so với `v1` trên cùng tập: Recall đêm mưa tăng ≥ +25 điểm %, F1 và Recall ban ngày không tụt quá 2 điểm %, FPR ban ngày ≤ 5 %, ECE ≤ 0,06, và không lát cắt nào (kể cả `day_occluded`, `night_clear`) tụt quá ngưỡng. Riêng `night_clear` đã giảm từ F1 0,967 xuống 0,903 ở α* (precision 0,875), cần theo dõi.
  4. **Stress test** với tỷ lệ rớt cảm biến cao hơn mức đã ước lượng (0,26 → 0,35–0,40) và mưa nặng hơn, kiểm tra độ nhạy ngưỡng 0,50 (đang chạm đúng FPR 5 %).
  5. **Chạy bóng (shadow mode)** song song `v1` một thời gian trước khi chuyển hẳn, và giám sát trôi hiệu chuẩn.

## 7. Thử thách mở `build_v2_recipe`

Công thức trong `starter/mixing.py` được thiết kế để tổng quát hoá trên gói Release khó hơn, không gắn cứng theo dữ liệu MSHV của em:

1. **Làm sạch dữ liệu tổng hợp:** Label Trust → khử rò rỉ val → khử trùng lặp. Sim được làm sạch bằng z-score bền (median/MAD theo kênh), nên không phụ thuộc ngưỡng tuyệt đối `max_abs` khi sim phóng đại mạnh hơn. Sau đó đo gap và áp Targeted DR.
2. **Lọc nhất quán:** loại mẫu tổng hợp mà model tham chiếu phản đối với độ tự tin ≥ 0,9 (bắt nhãn ảo giác lọt verifier, nhãn sim bị lật). Sau đó cân bằng lớp trong phần tổng hợp.
3. **Bỏ kênh không mang tín hiệu nhãn** (hiệu ứng chuẩn hoá < 0,15, thực tế là các kênh nền tĩnh của cảnh): các kênh này chỉ cộng nhiễu theo cảnh vào logit và ăn mòn F1 ban ngày.
4. **Quét α ∈ {0; 0,05; …; 0,3}**, hiệu chuẩn Platt trên val thật, mô hình hoá logit từng (lát cắt, lớp) bằng Gauss, và chọn ngưỡng tối đa hoá điểm kỳ vọng. Điểm kỳ vọng = F1 đêm mưa trung bình qua dịch chuyển ±0,3σ và tỷ lệ dương 50 %/30 %, trừ phạt F1 ban ngày (xét cả tỷ lệ dương ban ngày 50 % và 25 %), trừ phạt ECE.

Cách kiểm chứng: em dựng bộ thử độc lập (sinh gói bằng `data/generate.py` với tham số khắc nghiệt hơn: nhiễu nhãn cao, sim phóng đại mạnh, dropout cao; cộng 4 kịch bản lệch lớp, ban ngày nhạy báo động giả, nhãn sim bị lật, verifier nhiễu), có **tập test ẩn sinh riêng**, và chấm đúng công thức của `evaluate.py`. Trên 90 ca seed mới (không dùng khi tinh chỉnh), điểm trung bình đạt **0,90** so với **0,72** của pipeline mặc định `run.py all`. Preview công khai `python evaluate.py`: **15/15** (P1, P2 đều 100 %), tổng **70/70**. Trên dữ liệu MSHV của em, công thức chọn ngưỡng 0,74 (thận trọng hơn vì ràng buộc ban ngày đang là ràng buộc chặt), cho F1 đêm mưa 0,87, F1 ban ngày 0,963, ECE 0,019 trên val.
