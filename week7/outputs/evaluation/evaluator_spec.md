# Đặc tả evaluator — W7-HM-SIMILAR-PRODUCTS-v1

**Tài liệu nội bộ cho người tổng hợp. Không gửi cho người chấm** (có nêu tên hai phương pháp). Gói gửi người chấm chỉ tạo bằng
`python3 -I -B week7/src/make_annotator_package.py`.

Evaluator: `week7/src/evaluate_recommendations.py` (phiên bản `evaluator-v1`). Trạng thái băm SHA-256: `evaluator_manifest.json`.
Trạng thái dữ liệu: **AWAITING_HUMAN_LABELS**. Evaluator chưa từng chạy trên nhãn thật; mọi kiểm thử dùng fixture tổng hợp có đáp án tính tay,
và không con số nào từ fixture là kết quả nghiên cứu.

## 1. Quy trình bắt buộc (cưỡng chế trong mã)

1. **Khóa nhãn** (không đọc file khóa):

       python3 -I -B week7/src/evaluate_recommendations.py lock --a1 annotator_01.csv --a2 annotator_02.csv [--adjudicator annotator_03.csv]

   Kiểm tra bằng `validate_annotations.py` (phải `COMPLETE`, hai người chấm khác nhau, đúng tập `main`), rồi ghi `labels_lock.json` (SHA-256 từng file nhãn).
2. **Tính kết quả** (chỉ lúc này mới mở file khóa):

       python3 -I -B week7/src/evaluate_recommendations.py evaluate

   Trước khi tính: kiểm hash evaluator/tests/spec/protocol so với `evaluator_manifest.json` (lệch → dừng); kiểm hash file nhãn so với lock
   (đổi sau khóa → dừng); kiểm `annotation_key.csv` so với `pool_manifest.json`. Cờ `--skip-freeze-check` chỉ để phát triển và được ghi vào kết quả.
3. Đầu ra (`week7/outputs/evaluation_results/`): `results.json`, `per_query_metrics.csv`, `labels_lock.json`.

Evaluator không bao giờ đọc nhãn pilot (cặp `set=pilot` bị từ chối) và không dùng điểm cosine/metadata.

## 2. Đầu vào

- Nhãn: CSV của validator (`pair_id,set,annotator_id,label,uncertain,note,timestamp_utc`); label ∈ {0,1,2,U}; `U` và ô trống đều là "chưa chấm".
- Khóa: `annotation_key.csv` (pair → phương pháp, hạng, anchor). Query: `query_manifest.csv` (nhóm sản phẩm, `stratum_size`, `stratum_queries`).

## 3. Gộp nhãn (đúng `label_aggregation`)

| Trường hợp | Nhãn cuối | `status` |
|---|---|---|
| hai người trùng | nhãn đó | `agree` |
| lệch, có adjudicator | nhãn adjudicator (phải bằng một trong hai, nếu không → lỗi) | `adjudicated` |
| lệch 1 bậc, không adjudicator | min(a, b) | `min_rule` |
| lệch 2 bậc, không adjudicator | thiếu (null) | `unresolved` |
| chỉ một người có nhãn | adjudicator nếu có, không thì nhãn đơn | `single_adjudicated` / `single_label` |
| không ai có nhãn | thiếu | `missing` |

Nhãn thiếu **không bao giờ** thành 0.

## 4. Metric (đúng `metrics`)

Cho mỗi query và phương pháp, `rel_k` là nhãn cuối của vị trí k trong Top-5 (null nếu thiếu).

- **Precision@5** = (số vị trí đã chấm có rel ≥ 1) / (số vị trí đã chấm). **MeanRel@5** = tổng rel / số vị trí đã chấm.
- **Pooled NDCG@5**: gain tuyến tính; DCG = Σ rel_k / log2(k+1); IDCG = DCG của 5 nhãn cao nhất trong **toàn bộ pool đã chấm** của query (hợp hai Top-5 + 2 anchor).
  Là NDCG theo pool, **không** phải NDCG trên toàn catalog. Độ nhạy: gain 2^rel − 1. IDCG = 0 → không xác định (loại query, cả hai phương pháp).
- **Hit@5** = 1 nếu có ít nhất một rel = 2.
- Gộp: trung bình số học theo query (mỗi query trọng số 1).

### Quy tắc nhãn thiếu

| Quy tắc | Cài đặt |
|---|---|
| Top-5 của một phương pháp có **> 1** nhãn thiếu | query bị loại khỏi mọi so sánh ghép cặp |
| P@5, MeanRel@5 | tính trên các vị trí đã chấm |
| NDCG@5, Hit@5 | loại query nếu **bất kỳ** vị trí Top-5 thiếu (cả hai phương pháp); NDCG còn loại query IDCG = 0 |
| mọi loại trừ | áp dụng cho cả hai phương pháp; số lượng và danh sách query ghi trong `primary.exclusions` |

Cùng một candidate xuất hiện ở cả hai Top-5 chỉ được chấm một lần và dùng chung một nhãn.

## 5. Suy luận

- **Bootstrap ghép cặp phân tầng** theo `product_group_name`: resample query có hoàn lại trong từng tầng, B = 10.000, `numpy.random.default_rng(42)`, percentile 2,5/97,5.
  Độ nhạy: bootstrap không phân tầng. Mọi metric đều có CI cho từng phương pháp và cho hiệu visual − metadata.
- **RQ2 (chính):** Δ MeanRel@5 = visual − metadata. "Khác biệt" chỉ khi CI loại trừ 0; nếu không là "chưa phát hiện khác biệt" (không phải tương đương).
- **RQ1 (chính):** Δ = P@5(visual) − tỷ lệ anchor có rel ≥ 1 của query. "Trên ngẫu nhiên" chỉ khi cận dưới CI > 0.
- Phụ (mô tả): P@5, pooled NDCG@5 (+ gain mũ), Hit@5; trung bình cân bằng theo nhóm; trung bình theo trọng số catalog (`stratum_size/stratum_queries`); trung bình theo từng nhóm (không suy luận).
- Độ nhạy theo nhãn: chỉ annotator A; chỉ annotator B; nhãn trung bình (chỉ MeanRel@5 và NDCG@5).

## 6. Độ đồng thuận

Weighted Cohen's κ tuyến tính trên mọi cặp **cả hai người đều có nhãn, trước adjudication**; κ bậc hai, tỷ lệ đồng ý, ma trận 3×3. Báo riêng cho: toàn bộ pool, các cặp thuộc Top-5 visual,
các cặp thuộc Top-5 metadata, và các anchor. CI: bootstrap cụm theo query, B = 10.000, seed 42. κ_w < 0,40 → `low_reliability` và kết luận ghi là tạm thời.

## 7. AMBIGUOUS — protocol chưa định nghĩa

Evaluator áp dụng cách đọc hẹp nhất dưới đây và **in toàn bộ danh sách vào `results.json`** (`ambiguities_applied`). Protocol chưa được sửa. Các mục **in đậm** có thể làm thay đổi kết quả
và nên được người nghiên cứu xác nhận (bằng phiên bản protocol mới nếu muốn đổi) **trước khi mở file khóa**.

| Mã | Điểm chưa rõ | Cách đọc đang áp dụng |
|---|---|---|
| **A1** | Nhãn `U` của một người, người kia có nhãn 0/1/2 | `U` = chưa chấm → áp dụng "chỉ một người chấm" (dùng nhãn đơn, có cờ), không coi `U` là phủ quyết |
| **A2** | Adjudicator chấm cặp chỉ có một nhãn / không có nhãn nào | có một nhãn: dùng nhãn adjudicator; không có nhãn: vẫn thiếu |
| **A3** | Anchor thiếu nhãn trong tỷ lệ anchor của RQ1 | mẫu số = số anchor đã chấm; 0 anchor đã chấm → loại query khỏi RQ1 |
| A4 | IDCG khi pool có < 5 nhãn đã chấm | dùng tất cả nhãn đã chấm |
| A5 | Trung bình cân bằng khi một nhóm không còn query | tính trên các nhóm còn lại |
| **A6** | Phạm vi quy tắc "loại khỏi mọi so sánh ghép cặp" | áp dụng cho mọi phân tích (kể cả RQ1, phụ, độ nhạy) theo nhãn thiếu của một trong hai phương pháp |
| A7 | κ khi kỳ vọng bất đồng = 0 | κ = null (không xác định), replicate bootstrap như vậy bị bỏ và đếm |
| A8 | Thứ tự query/RNG khi bootstrap, cách tính percentile | query sắp theo `query_id` trong tầng, tầng theo tên, một luồng `default_rng(42)`, percentile nội suy tuyến tính của numpy |
| A9 | "Nhãn trung bình" với cặp thiếu một nhãn | cặp một nhãn dùng nhãn đó; không áp quy tắc min/adjudication |
| A10 | CI "loại trừ 0" khi cận bằng 0 | cận bằng 0 = chứa 0 (so sánh chặt) |
| A11 | Hit@5 khi thiếu vị trí nhưng đã có nhãn 2 | vẫn loại (đúng chữ của protocol) |
| A12 | Trọng số catalog sau khi loại query | giữ nguyên `stratum_size/stratum_queries` |
| A13 | Cờ `uncertain` và ghi chú | chỉ đếm, không đổi nhãn |

## 8. Bằng chứng kiểm thử

`week7/tests/test_evaluation.py` (fixture tổng hợp, đáp án tính tay; đối chiếu độc lập với scikit-learn `ndcg_score`/`cohen_kappa_score` và với `protocol_lib.paired_bootstrap`):
bảng gộp nhãn đủ các trường hợp, metric tính tay (kể cả IDCG = 0, pool < 5 nhãn, thiếu vị trí), bootstrap (trường hợp tính tay, tất định, trùng `protocol_lib`),
κ (3/7 tính tay, suy biến, trùng sklearn), cùng candidate ở hai phương pháp, query bị loại, adjudicator, luồng lock/evaluate/chống sửa nhãn/chống sửa khóa.
`week7/scripts/mutation_check_evaluator.py` cố ý làm hỏng evaluator ở 6 chỗ và xác nhận test phát hiện được; kết quả ghi trong `evaluator_manifest.json`.

## 9. Giới hạn

- Chưa chạy trên nhãn thật; hành vi trên dữ liệu thật (ví dụ nhiều query bị loại, κ suy biến) chưa được quan sát.
- Cỡ mẫu 50 query: CI rộng; kết quả theo nhóm (7–10 query) chỉ mô tả.
- Pool chấm chỉ gồm các Top-5 và 2 anchor: pooled NDCG bị giới hạn bởi nhãn chưa đầy đủ.
