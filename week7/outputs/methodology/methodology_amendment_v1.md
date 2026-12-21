# Methodology amendment v1 — xử lý nhãn trước khi nhận nhãn thật

Protocol: `W7-HM-SIMILAR-PRODUCTS-v1` (đóng băng 17/11/2026). Evaluator được áp dụng: `evaluator-v2` (`week7/src/evaluate_recommendations_v2.py`).
**Trạng thái: AMENDMENT_ADOPTED_PENDING_REVIEW** — bốn quyết định A1, A2, A3, A6 do chủ nhiệm đề tài ban hành; các chi tiết vận hành nêu ở mục 8 là **REVIEW_REQUIRED**.
Bản sửa đổi có hiệu lực **trước khi** bất kỳ nhãn thật nào được thu thập. Chưa có nhãn người chấm nào được đọc hoặc tạo; không có metric nghiên cứu nào được tính.

## 1. Nguyên tắc: không ghi đè bản đóng băng

Bản đóng băng ban đầu **giữ nguyên, không sửa một byte**. Bản sửa đổi là tài liệu riêng, kèm evaluator phiên bản mới có manifest riêng.

| Thành phần đóng băng | Trạng thái | Kiểm chứng |
|---|---|---|
| `week7/config/evaluation.json`, `experiment.json`, `outputs/hm/evaluation_protocol.md`, toàn bộ 10 file trong `protocol_manifest.json` | không đổi | hash khớp (kiểm khi đóng băng) |
| Evaluator v1 (`evaluate_recommendations.py`), `test_evaluation.py` (70 test), `evaluator_spec.md`, `evaluator_manifest.json` | không đổi, **bị thay thế (SUPERSEDED)** bởi v2 | hash khớp `evaluator_manifest.json` |

Quy tắc của bản sửa đổi **chồng lên** văn bản đóng băng ở những điểm nêu ở mục 3; mọi điểm khác của protocol giữ nguyên hiệu lực. Evaluator v1 không được dùng cho nhãn thật.

## 2. Bốn quyết định

### A1 — Nhãn U là abstention (thiếu)
- **Quy định mới:** `U` và ô trống đều là abstention. Một nhãn số đơn lẻ **không** là ground truth chính khi quy trình yêu cầu hai đánh giá độc lập: cặp đó là *thiếu* trong phân tích chính. Có thể bổ sung đánh giá độc lập thứ hai (xem A2).
- **Văn bản bị chồng lên:** `evaluation.json › label_aggregation.rules[3]` ("only one annotator labelled the pair → adjudicator if available, else the single label") và `evaluation_protocol.md` §6.2 bước 3 dòng "Chỉ một người chấm: dùng adjudicator nếu có, nếu không thì dùng nhãn đơn và gắn cờ".
- **Lý do:** ground truth chính phải dựa trên hai phán đoán độc lập; một nhãn đơn không kiểm chứng được và để người chấm có `U` ở một phía làm đổi mẫu theo mức dễ nhận diện.
- **Tác động:** ít cặp có nhãn hơn → nhiều query bị loại hơn (mục 5). Quy tắc cũ được giữ làm *phân tích độ nhạy có nhãn "superseded"* để thấy tác động.

### A2 — Adjudicator chỉ xử lý bất đồng giữa ít nhất hai nhãn số độc lập
- **Quy định mới:** adjudicator chỉ áp dụng khi **cả hai** người chấm chính có nhãn số và khác nhau; adjudicator chọn một trong hai nhãn (giữ nguyên quy tắc gốc). Nếu chỉ có **một** nhãn số, nhãn bổ sung là **judgment thứ hai**, áp dụng quy tắc hai nhãn (trùng → nhãn đó; lệch 1 bậc → min; lệch 2 bậc → thiếu), **không bao giờ ghi đè**. Nhãn thứ ba khi hai người chính đã trùng nhau bị bỏ qua (có đếm).
- **Văn bản bị chồng lên:** cùng `label_aggregation.rules[3]` (phần "adjudicator if available" cho trường hợp một nhãn).
- **Lý do:** adjudicator "xem hai nhãn và chọn một" không có nghĩa khi chỉ có một nhãn; coi nhãn bổ sung là ghi đè sẽ thay thế một judgment độc lập bằng một judgment đơn.
- **Tác động:** không có adjudicator thứ hai cho trường hợp bất đồng sau judgment thứ hai; lệch 2 bậc → thiếu.

### A3 — RQ1 chỉ dùng query có đủ nhãn Visual Top-5 và cả hai anchor
- **Quy định mới:** query thuộc RQ1 khi cả 5 vị trí Visual Top-5 **và** cả 2 anchor đều có nhãn cuối. P@5(visual) luôn trên 5 vị trí; tỷ lệ anchor luôn trên 2 anchor.
- **Văn bản bị chồng lên:** `evaluator_spec.md` §7 A3 (mẫu số "anchor đã chấm") — đây là quy tắc evaluator, không phải văn bản protocol; `evaluation.json › missing_labels.rule_P_and_MeanRel` (mẫu số = số vị trí đã chấm) không còn áp dụng cho RQ1.
- **Tác động:** RQ1 không còn mẫu số động; mất query nếu có anchor hay vị trí visual thiếu.

### A6 — Quy tắc loại query riêng cho RQ1 và RQ2
- **Quy định mới:**
  - **RQ2** (mọi metric: MeanRel@5 chính; P@5, pooled NDCG@5, Hit@5 phụ): chỉ dùng query có **đủ nhãn cho cả hai danh sách Top-5** (10 vị trí). Không còn dung sai "tối đa 1 vị trí thiếu".
  - **RQ1:** Visual Top-5 + 2 anchor; **không** đòi nhãn đầy đủ của Metadata Top-5.
  - Trong từng phép so, **hai nhánh dùng đúng một tập query** (kiểm bằng test và có trong `n` của mỗi khối kết quả).
  - Quy tắc IDCG = 0 của pooled NDCG@5 được giữ nguyên (cả hai phương pháp cùng bị loại).
- **Văn bản bị chồng lên:** `missing_labels.rule_P_and_MeanRel`, `rule_NDCG_and_Hit`, `rule_query_drop` ("hơn 1 nhãn thiếu → loại khỏi *mọi* so sánh ghép cặp") và `evaluation_protocol.md` §7 (cùng nội dung). Quy tắc `pairing` ("mọi loại trừ áp dụng cho cả hai phương pháp") **vẫn đúng** và được giữ.
- **Tác động:** hai tập query khác nhau cho RQ1 và RQ2; RQ2 chặt hơn bản đóng băng (mục 5).

## 3. Rà soát mâu thuẫn với phần còn lại của protocol

| # | Điểm kiểm tra | Kết luận | Xử lý |
|---|---|---|---|
| C1 | `label_aggregation.rules[3]` vs A1/A2 | **MÂU THUẪN** — quy tắc cũ dùng nhãn đơn / adjudicator ghi đè | Bản sửa đổi chồng lên, ghi rõ ở mục 2; không sửa file gốc |
| C2 | `missing_labels` (`rule_P_and_MeanRel`, `rule_NDCG_and_Hit`, `rule_query_drop`) vs A3/A6 | **MÂU THUẪN** — dung sai ≤ 1 vị trí thiếu và mẫu số "đã chấm" | Bản sửa đổi chồng lên cho RQ1 và RQ2; quy tắc cũ chỉ còn trong phân tích độ nhạy "superseded" |
| C3 | `missing_labels.pairing`, `never_treated_as_zero` | Nhất quán | Giữ |
| C4 | `evaluation.json › annotation.extra_options.U` ("stored as missing, never 0") | Nhất quán với A1 | Giữ |
| C5 | `inference.primary_endpoint_RQ1` (P@5(visual) − tỷ lệ 2 anchor) | Nhất quán với A3 (nay luôn đủ 2 anchor) | Giữ |
| C6 | `agreement.primary` (κ trên cặp cả hai người chấm có nhãn, trước adjudication) | Nhất quán; κ không dùng nhãn thứ ba | Giữ |
| C7 | `inference.power_note` (n = 50, nửa độ rộng CI ≈ 0,14) | Không mâu thuẫn nhưng **không còn đúng nếu n giảm** | Ghi ở mục 5; không đổi protocol |
| C8 | Protocol §6.2 bước 3: adjudicator "xem cùng cặp mù cùng hai nhãn" | Nhất quán với A2 cho bất đồng; **thiếu công cụ** (trang chấm không hiện nhãn); judgment thứ hai phải chấm **mù hoàn toàn**, khác adjudication | Ghi N2 REVIEW_REQUIRED; không tự dựng quy trình mới |
| C9 | Bốn quyết định với nhau | Không mâu thuẫn. Hệ quả cộng gộp: A1 + A6 khiến **một** nhãn đơn trong Top-5 làm mất cả query khỏi RQ2 (trừ khi có judgment thứ hai) | Ghi ở mục 5 |
| C10 | "Cùng tập query hợp lệ trong chính phép so đó" vs quy tắc IDCG = 0 của NDCG | Hiểu là: hai nhánh luôn cùng tập; tập có thể khác *giữa các metric* chỉ vì quy tắc IDCG = 0 | Ghi N5 (mở), không đổi |

Không có mâu thuẫn nào được "giải quyết im lặng": C1 và C2 được xử lý bằng chính bản sửa đổi này theo chỉ đạo của chủ nhiệm; C8 và các mục ở mục 8 chờ duyệt.

## 4. Thay đổi trong evaluator

- **Giữ nguyên bản đóng băng v1** (import nguyên vẹn: bootstrap, κ, metric, lock-trước-khóa). **Evaluator v2** chỉ thêm: gộp nhãn mới, tập query RQ1/RQ2 riêng, lệnh `plan`, khóa nhãn thứ ba theo thứ tự công bố, và các phân tích độ nhạy "superseded".
- **Quy trình bắt buộc:** `lock` (hai file chính) → `plan` (liệt kê cặp cần judgment thứ hai / adjudication, **không mở khóa**) → `lock --third` (tùy chọn, chỉ sau khóa chính; file chính phải không đổi) → `evaluate` (kiểm hash, rồi mới mở khóa).
- **Một thay đổi số học ngoài bốn quyết định (công khai):** v2 coi cận CI trong ±1e-12 là 0. Lý do: trên fixture, delta = 0,3 + 0,3 − 0,6 cho cận dưới 5e-17 và làm phán quyết RQ1 "trên ngẫu nhiên" bật nhầm. Không đổi ngưỡng khoa học; v1 (đóng băng) có cùng hạn chế.
- **Phân tích độ nhạy** (không dùng cho kết luận): chỉ annotator A; chỉ annotator B; nhãn trung bình (cần ≥ 2 judgment độc lập, A9 sửa); `superseded_A1_single_label_fallback_only`; `superseded_protocol_v1_all_rules`.

## 5. Tác động dự kiến lên thiết kế (số học minh họa, không phải dữ liệu)

Mỗi query có trung bình **8,04 cặp riêng biệt** trong hai Top-5 (hợp, từ `method_comparison.csv`: 6–10 cặp, do chồng lấn). Nếu mỗi cặp có xác suất độc lập *p* kết thúc với nhãn cuối bằng số, xác suất một query đủ nhãn cho RQ2 xấp xỉ *p*^8,04:

| p | 0,98 | 0,95 | 0,90 | 0,80 |
|---|---|---|---|---|
| P(query đầy đủ) | 0,85 | 0,66 | 0,43 | 0,17 |
| n còn lại (từ 50) | ≈ 42 | ≈ 33 | ≈ 21 | ≈ 8 |
| nửa độ rộng CI MeanRel@5 (SD 0,5; 0,14·√(50/n)) | 0,15 | 0,17 | 0,22 | 0,35 |

- **Cỡ mẫu RQ2 có thể giảm đáng kể** nếu `U` hoặc bất đồng không giải quyết được khá phổ biến; kết luận "chưa phát hiện khác biệt" sẽ thường xuyên hơn. Judgment thứ hai (A1/A2) là cách duy nhất để lấy lại query bị loại vì `U`/thiếu một phía.
- **Thiên lệch chọn mẫu:** query còn lại có xu hướng gồm sản phẩm dễ nhận diện (ít `U`). Evaluator báo số query còn lại theo từng nhóm sản phẩm (`retained_by_stratum`) và danh sách query bị loại theo lý do.
- **IDCG:** vì Top-5 đầy đủ, pool luôn có ≥ 5 nhãn nên A4 không còn xảy ra; nhưng pool có thể ít nhãn hơn trước (nhãn đơn nay là thiếu) → IDCG có thể thấp hơn và pooled NDCG cao hơn so với bản đóng băng; chỉ so giữa phương pháp trong cùng pool.
- **Không thể quan sát trước tác động thật**: không có nhãn nào được đọc.

## 6. Danh sách ambiguity (evaluator v2 in nguyên bảng này vào mọi `results.json`)

| Mã | Trạng thái | Nội dung |
|---|---|---|
| A1 | **ĐÃ GIẢI QUYẾT (amendment)** | U/trống = abstention; nhãn số đơn lẻ không là ground truth chính |
| A2 | **ĐÃ GIẢI QUYẾT (amendment)** | adjudicator chỉ cho bất đồng giữa ≥ 2 nhãn số; một nhãn + nhãn bổ sung = judgment thứ hai |
| A3 | **ĐÃ GIẢI QUYẾT (amendment)** | RQ1 cần đủ 5 nhãn Visual + 2 anchor |
| A4 | KHÔNG CÒN ÁP DỤNG | Top-5 đầy đủ ⇒ pool có ≥ 5 nhãn |
| A5 | CÒN TỒN TẠI | trung bình cân bằng khi một nhóm không còn query: tính trên các nhóm còn lại |
| A6 | **ĐÃ GIẢI QUYẾT (amendment)** | quy tắc loại riêng RQ1/RQ2; RQ2 cần cả hai danh sách đủ nhãn; hai nhánh cùng tập |
| A7 | CÒN TỒN TẠI | κ không xác định (null) khi kỳ vọng bất đồng = 0 |
| A8 | CÒN TỒN TẠI | quy ước bootstrap (thứ tự query, luồng RNG, percentile) |
| A9 | ĐÃ SỬA (amendment) | "nhãn trung bình" cần ≥ 2 judgment độc lập |
| A10 | CÒN TỒN TẠI (+ dung sai 1e-12) | CI "loại trừ 0" theo so sánh chặt |
| A11 | KHÔNG CÒN ÁP DỤNG | Hit@5 chỉ tính trên danh sách đủ nhãn |
| A12 | CÒN TỒN TẠI | trọng số catalog cố định `stratum_size/stratum_queries` |
| A13 | CÒN TỒN TẠI | cờ `uncertain` và ghi chú chỉ đếm |
| N1 | **REVIEW_REQUIRED** | chi tiết quy trình judgment bổ sung (ai chấm, số người, một file thứ ba, không có adjudicator thứ tư) |
| N2 | **REVIEW_REQUIRED** | chưa có giao diện hiện hai nhãn cho adjudicator; judgment thứ hai phải chấm mù, trang hiện chỉ chấm toàn bộ tập mù |
| N3 | **REVIEW_REQUIRED** | chưa có ngưỡng tối thiểu số query còn lại để đưa ra kết luận xác nhận (confirmatory) |
| N4 | **REVIEW_REQUIRED** | RQ1 và RQ2 có tập query khác nhau; không gộp/so sánh trực tiếp |
| N5 | CÒN TỒN TẠI | tập NDCG@5 có thể nhỏ hơn tập các metric RQ2 khác vì IDCG = 0 (hai nhánh vẫn cùng tập) |

## 7. Kiểm chứng

- `week7/tests/test_evaluation_v2.py`: bảng gộp nhãn đủ tổ hợp (kể cả bác bỏ ghi đè), tập query riêng RQ1/RQ2, giá trị tính tay trên fixture 5 query, judgment thứ hai/adjudication end-to-end, thứ tự lock → plan → third → evaluate, và **kiểm tra vi sai với bản tham chiếu viết độc lập** (25 fixture ngẫu nhiên, NDCG đối chiếu scikit-learn).
- `week7/scripts/mutation_check_evaluator_v2.py`: phá evaluator ở 8 chỗ; cả 8 bị test phát hiện.
- Toàn bộ test liên quan, kiểm tra gói annotation và hash: xem `test_report.md` và `methodology_manifest.json`.

## 8. REVIEW_REQUIRED — cần chủ nhiệm xác nhận trước khi thu nhãn

1. **N1:** Có cho phép thu judgment thứ hai từ một người chấm thứ ba (`annotator_03`) cho các cặp một-nhãn không? Nếu không, mọi cặp một-nhãn là thiếu vĩnh viễn và n RQ2 có thể giảm mạnh.
2. **N2:** Có cần dựng giao diện adjudication (hiện hai nhãn) và giao diện chấm tập con cho judgment thứ hai không? Hiện chỉ có danh sách cặp từ `plan`.
3. **N3:** Ngưỡng tối thiểu số query RQ1/RQ2 còn lại để kết luận xác nhận (ví dụ nếu n < 30 chỉ báo mô tả)? Chưa có ngưỡng; evaluator không tự đặt.
4. **N4:** Xác nhận không so sánh trực tiếp hay gộp kết quả RQ1 và RQ2.
5. Xác nhận dung sai số học 1e-12 (mục 4) là chấp nhận được.

Dừng tại đây cho tới khi các mục trên được duyệt hoặc chủ nhiệm quyết định giữ nguyên trạng thái REVIEW_REQUIRED.
