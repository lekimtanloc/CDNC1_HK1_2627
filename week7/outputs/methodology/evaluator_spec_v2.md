# Đặc tả evaluator v2 — W7-HM-SIMILAR-PRODUCTS-v1 + methodology amendment v1

**Tài liệu nội bộ (có nêu tên hai phương pháp). Không gửi cho người chấm.** Gói gửi người chấm chỉ tạo bằng `python3 -I -B week7/src/make_annotator_package.py`.
Evaluator: `week7/src/evaluate_recommendations_v2.py`; phụ thuộc vào evaluator v1 đóng băng (`evaluate_recommendations.py`, import nguyên vẹn).
Quy tắc nền: `evaluator_spec.md` (v1) mục 4–6 vẫn áp dụng cho metric, bootstrap và κ. Văn bản này chỉ mô tả phần **thay đổi**.
Nguồn quyết định: `methodology_amendment_v1.md`. Trạng thái: **AWAITING_HUMAN_LABELS**; evaluator chưa từng chạy trên nhãn thật.

## 1. Quy trình (cưỡng chế trong mã)

    python3 -I -B week7/src/evaluate_recommendations_v2.py lock --a1 annotator_01.csv --a2 annotator_02.csv
    python3 -I -B week7/src/evaluate_recommendations_v2.py plan
    python3 -I -B week7/src/evaluate_recommendations_v2.py lock --a1 annotator_01.csv --a2 annotator_02.csv --third annotator_03.csv   # tùy chọn
    python3 -I -B week7/src/evaluate_recommendations_v2.py evaluate

| Lệnh | Làm gì | Không làm |
|---|---|---|
| `lock` (hai file chính) | validator phải `COMPLETE` (`U` tính là đã trả lời), hai người chấm khác nhau; ghi SHA-256 | không mở file khóa |
| `plan` | xuất `second_judgment_needed.csv` (cặp có đúng một nhãn số) và `adjudication_needed.csv` (cặp hai nhãn số lệch, kèm hai nhãn) | không mở file khóa; không liệt kê phương pháp/hạng |
| `lock --third` | chỉ được sau khóa chính; file chính phải không đổi; file thứ ba có thể chưa đầy đủ nhưng không được có lỗi | không cho khóa file thứ ba trước khóa chính |
| `evaluate` | kiểm hash evaluator v2 (`evaluator_v2_manifest.json`), hash nhãn so với lock, rồi mới mở file khóa và `pool_manifest.json` | `--skip-freeze-check` chỉ dành cho phát triển và được ghi vào kết quả |

Đầu ra: `week7/outputs/evaluation_results/{results.json, per_query_metrics.csv, labels_lock.json, plan_summary.json, ...}`.

## 2. Gộp nhãn (A1, A2)

Với mỗi cặp, `a`, `b` là hai người chấm chính, `c` là file thứ ba; mỗi giá trị ∈ {0,1,2} hoặc abstention (U/trống).

| Trường hợp | Nhãn cuối | `status` |
|---|---|---|
| `a`, `b` đều số, bằng nhau | nhãn đó (`c` bỏ qua, có đếm nếu khác) | `agree` |
| `a`, `b` đều số, lệch, có `c` | `c` (bắt buộc ∈ {a,b}, nếu không → lỗi) | `adjudicated` |
| `a`, `b` đều số, lệch 1 bậc, không `c` | min(a,b) | `min_rule` |
| `a`, `b` đều số, lệch 2 bậc, không `c` | thiếu | `unresolved` |
| đúng một nhãn số `x`, không `c` | **thiếu** (không là ground truth) | `single_numeric_not_ground_truth` |
| một nhãn số `x` + `c` số | judgment thứ hai: `c==x` → x; lệch 1 → min; lệch 2 → thiếu. **Không ghi đè** | `second_judgment_*` |
| không ai có nhãn số, `c` số | thiếu (chỉ một judgment) | `single_numeric_not_ground_truth_third_only` |
| không có nhãn nào | thiếu | `missing` |

## 3. Tập query (A3, A6)

| Phân tích | Điều kiện query hợp lệ |
|---|---|
| RQ2: MeanRel@5 (chính), P@5, Hit@5 | cả 5 vị trí Visual **và** cả 5 vị trí Metadata đều có nhãn cuối |
| RQ2: pooled NDCG@5 | như trên **và** IDCG > 0 (loại cả hai phương pháp) |
| RQ1: P@5(visual) − tỷ lệ anchor | 5 vị trí Visual có nhãn **và** cả 2 anchor có nhãn; không đòi Metadata |

- Không còn dung sai "một vị trí thiếu" và không còn mẫu số "đã chấm".
- Trong mỗi phép so, hai nhánh dùng đúng một tập query (`visual.n = metadata.n = diff.n = n_queries`, có test).
- `primary.exclusions` ghi từng query bị loại và lý do; `primary.retained_by_stratum` ghi số query còn lại theo nhóm sản phẩm.
- Tập query của RQ1 và RQ2 khác nhau (N4): không gộp.
- Yêu cầu của protocol về đúng 2 anchor mỗi query được kiểm khi dựng bảng query.

## 4. Phân tích độ nhạy (không dùng cho phán quyết)

`annotator_A_only`, `annotator_B_only` (cùng quy tắc tập query v2); `mean_label` (cần ≥ 2 judgment độc lập; adjudication không tính là judgment);
`superseded_A1_single_label_fallback_only` (nhãn đơn dùng lại, nhưng quy tắc tập query v2) và `superseded_protocol_v1_all_rules` (toàn bộ quy tắc đóng băng ban đầu) để thấy tác động của bản sửa đổi.

## 5. Số học

- Cận CI trong ±1e-12 được coi là 0 trước khi áp dụng "CI loại trừ 0" và "CI hoàn toàn > 0" (xem amendment mục 4).
- Bootstrap, κ, metric, gộp theo nhóm: đúng như v1 (B = 10.000, seed 42).

## 6. Ambiguity

Bảng đầy đủ A1–A13 và N1–N5 nằm ở `methodology_amendment_v1.md` mục 6 và trong `ambiguity_register` của mọi `results.json`.
Đã giải quyết: A1, A2, A3, A6. Không còn áp dụng: A4, A11. Sửa: A9. Còn tồn tại: A5, A7, A8, A10, A12, A13, N5. **REVIEW_REQUIRED: N1–N4.**

## 7. Kiểm thử

`week7/tests/test_evaluation_v2.py` (fixture tổng hợp, đáp án tính tay; vi sai với bản tham chiếu độc lập và scikit-learn); `week7/scripts/mutation_check_evaluator_v2.py` (8 đột biến);
kết quả thật được ghi ở `test_report.md` / `test_report.json` và hash ở `evaluator_v2_manifest.json`, `methodology_manifest.json`.
