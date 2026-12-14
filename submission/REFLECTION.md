# Phản tư và khai báo sử dụng AI · Lab Day 27

## 1. Khai báo sử dụng công cụ AI

- Công cụ đã dùng (ghi `Không sử dụng` nếu tự làm hoàn toàn): **Claude Code** (trợ lý lập trình dạng agent của Anthropic, model Claude Opus 5.5), chạy trực tiếp trên máy và repo của em.
- Mục đích sử dụng (giải thích khái niệm, gợi ý cú pháp NumPy, rà lỗi test...):
  - Claude Code đã đọc đề, cài đặt các hàm trong 5 tệp `starter/`, sửa 4 lỗi `B1`–`B4`, thiết kế và thử nghiệm hàm `build_v2_recipe`, chạy `run.py all` / `evaluate.py`, và soạn bản nháp `REPORT.md` cùng tệp này. Vai trò của AI vượt quá phạm vi "tra cú pháp, giải thích khái niệm" mà `RULES.md` liệt kê, nên em khai báo rõ ở đây.
  - 5 dự đoán ở mục 1 của `REPORT.md` cũng do AI soạn, dựa trên lập luận từ mã và tài liệu. Chúng được **ghi vào báo cáo sau khi** pipeline đã chạy, nên không phải dự đoán "mù" theo đúng nghĩa của CP0.
  - Em chịu trách nhiệm đọc hiểu toàn bộ mã trong `starter/` và số liệu trong `REPORT.md` để trả lời vấn đáp.

## 2. Kiểm chứng độc lập

Mọi con số trong báo cáo được đối chiếu với tệp JSON do `python run.py all` sinh ra, không chép tay. Ngoài ra:

1. **Test và máy chấm công khai.** `pytest tests` đạt 25/25; `python evaluate.py` đạt 70/70 (B1–B4 đều đạt). `python run.py submit-check` in `SẴN SÀNG NỘP`.
2. **Đối chiếu với tham số thật của bộ sinh dữ liệu.** `dropout_p` ước lượng từ log chưa nhãn là 0,258, so với tham số thật 0,265 của MSHV 2A202603511 (lấy bằng `variant_from_seed`). Số mẫu bị loại do rò rỉ val là 26, khớp đúng `leak_count = 26`. Hai phép đối chiếu này cho thấy `estimate_real_gap` và `dedup_and_decontaminate` hoạt động đúng chứ không chỉ "qua test".
3. **Bộ thử độc lập cho `build_v2_recipe`, có tập test ẩn sinh riêng.** Bộ thử dùng 5 kịch bản (bình thường, lệch lớp, ban ngày nhạy báo động giả, nhãn sim bị lật, verifier nhiễu) × 3 mức khó, và chấm đúng công thức của `evaluate.py`. Kết luận cuối chỉ dựa trên 90 ca seed **mới**, không dùng lúc tinh chỉnh: 0,90 so với 0,72 của pipeline mặc định.
4. **Những gợi ý sai của AI đã bị số đo bác bỏ:**
   - *Giả thuyết ban đầu:* cross-fitting + huấn luyện lại trên cả val (vì val có 120 khung đêm mưa thật) sẽ cải thiện rõ. Đo thực tế chỉ tăng 0,80 → 0,82. Thêm núm điều chỉnh (tăng trọng số đêm mưa, quét L2) còn làm **giảm** (0,816 → 0,801). AI đã sai khi nghĩ "nhiều dữ liệu và nhiều núm hơn là tốt hơn".
   - *Cách phát hiện:* đo **trần oracle** (chọn α/ngưỡng ngay trên test) ≈ 0,93, cho thấy model không phải nút thắt. Vẽ đường F1 theo ngưỡng trên dự đoán out-of-fold so với trên test cho thấy F1 đêm mưa trên val gần như phẳng (0,91–0,96), nên việc chọn ngưỡng gần như ngẫu nhiên. Ví dụ seed 1000: công thức chọn 0,675 trong khi oracle chọn ~0,3. Từ đó mới chuyển sang mô hình hoá Gauss cho logit để có mục tiêu trơn, và bỏ hẳn việc huấn luyện lại trên val vì không cần thiết.
   - *Ở ST1:* bản đầu của `stretch/tune_trust.py` (do AI viết) tối đa hoá tổng số mẫu giữ và chọn `min_iou = 0,05`, tức gần như tắt cổng lệch hộp. Nó giữ 422 thay vì 421 mẫu, trong khi precision trên 60 mẫu kiểm tay vẫn báo 100 %. Mẫu thêm vào nằm ngoài tập kiểm tay nên không thể kiểm chứng. Em sửa quy tắc thành "tối đa hoá số mẫu kiểm tay giữ được rồi chọn tâm vùng an toàn" (chi tiết trong `submission/STRETCH.md`).
   - *Một lỗi số liệu cụ thể trong bản nháp báo cáo:* AI viết "khoảng 40 % phần tử bị đảo dấu" ở `wide_dr`. Tính lại xác suất hệ số co giãn âm khi lấy đều trong [1 − 3,4; 1 + 3,4] = [−2,4; 4,4] ra 2,4 / 6,8 ≈ 35 %, nên đã sửa.
5. **Kiểm tra ca biên.** `build_v2_recipe` được chạy với gói sinh thiếu trường kiểm chứng, sim toàn NaN, sim rỗng, không có log chưa nhãn, val không có lát cắt đêm mưa hoặc ban ngày, nhãn kiểu float, NaN trong dữ liệu thật. Mọi trường hợp đều trả về trọng số hữu hạn và ngưỡng trong (0, 1), không ném lỗi.
