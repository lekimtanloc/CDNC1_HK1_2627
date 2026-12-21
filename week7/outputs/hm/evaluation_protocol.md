# Protocol đánh giá tuần 7 — Gợi ý sản phẩm tương tự trên catalog H&M

Phiên bản: v1 (W7-HM-SIMILAR-PRODUCTS-v1). Trạng thái: **thiết kế đã đóng băng, chưa chạy**. Chưa có ranking, embedding hay nhãn người nào được tạo ở thời điểm đóng băng. Checksum: `protocol_manifest.json`. Cấu hình máy đọc được: `week7/config/experiment.json`, `week7/config/evaluation.json`. Nếu tài liệu này và JSON mâu thuẫn, JSON là chuẩn.

## 1. Bài toán và câu hỏi nghiên cứu

Từ ảnh sản phẩm đang xem, trả về Top-5 sản phẩm **khác** có đặc điểm tương tự. Đây là **gợi ý theo nội dung**, không cá nhân hóa và không dự đoán mua hàng. Kết quả không so sánh với Recall@5 DeepFashion tuần 1–6, vì bài toán khác (tuần 1–6 tìm ảnh khác của *cùng* item).

- **RQ1:** Embedding ResNet-50 (ImageNet) có tạo được danh sách sản phẩm khác mà con người đánh giá là tương đồng hay không?
- **RQ2:** Visual similarity khác metadata-similarity baseline như thế nào về chất lượng?

## 2. Dữ liệu (từ `dataset_audit.json`)

- Nguồn: catalog website `fashion-store-main/data/hm_catalog.json` (500 article) và `articles.csv` H&M (105.542 dòng). Không sinh hay thêm sản phẩm nào.
- 500/500 article có trong `articles.csv`. 500/500 ảnh hợp lệ: đọc được, ≥ 300 px, trùng byte với bản public của website.
- **Đơn vị sản phẩm = `product_code`.** 500 article chỉ thuộc **145 product_code**:
  - 108 dòng lặp lại cặp (product_code, colour_group_code).
  - 2 article có ảnh trùng byte (0237347045 và 0237347069).
  - `detail_desc` giống hệt nhau trong cả 145 code.
  - Biến thể màu của cùng mẫu thiết kế không phải "sản phẩm khác", nên mỗi code giữ **1 đại diện**: article có `sha256('42:rep:'+article_id)` nhỏ nhất. Quy tắc này không dùng nhãn hay kết quả.
- **Sửa trước khi đóng băng:** quy tắc cũ "article_id nhỏ nhất" chọn màu Black cho 84/145 sản phẩm (58%), trong khi catalog có 138/500 (28%). Lý do là biến thể đầu tiên thường màu đen. Quy tắc đã được thay chỉ dựa trên metadata, khi chưa có ranking nào.
- **Universe: 145 sản phẩm.**
  - Theo nhóm: Upper 39, Lower 30, Shoes 28, Full body 18, Accessories 15, Bags 15.
  - Black 60/145 (41%).
  - Giá trị thiếu trong các trường metadata dùng: 0, trừ `detail_desc` rỗng ở 2 sản phẩm.
  - Code 0294008 có article thuộc hai nhóm. Nhóm của nó được lấy theo article đại diện.
- Danh sách sản phẩm: `product_universe.csv`.

## 3. Query và candidate

- **50 query**, phân tầng theo `product_group_name` của đại diện.
  - Mỗi nhóm có sàn 5 query; 20 query còn lại chia theo tỷ lệ kích thước nhóm (largest remainder).
  - Chọn trong từng nhóm bằng `random.Random(42)`; các nhóm xử lý theo thứ tự tên.
  - Phân bổ: Upper 10, Lower 9, Shoes 9, Full 8, Accessories 7, Bags 7.
  - Xác suất được chọn 0,26–0,47, ghi ở cột `inclusion_prob` của `query_manifest.csv`.
- **Pilot:** 5 sản phẩm không thuộc 50 query, seed 4242 (`pilot_manifest.csv`). Chỉ dùng để luyện người chấm; nhãn pilot bị loại khỏi kết quả.
- **Candidate pool:** 144 sản phẩm = universe trừ chính query. Pool này dùng chung cho cả hai phương pháp và không lọc trước theo category. Sản phẩm query khác vẫn có thể là candidate.
- Query **không được thay** sau khi thấy ranking hay nhãn. Toàn bộ 50 ảnh query đã được kiểm hợp lệ trước khi đóng băng, nên không có quy tắc thay thế.

## 4. Phương pháp visual — `V-R50-FULLPAD` (cấu hình MỚI, **không phải B2-v1**)

B2-v1 dùng mask DeepFashion và crop theo bbox. H&M không có mask, nên đây là một cấu hình mới.

| Thành phần | Quy định |
|---|---|
| Model | `torchvision.models.resnet50`, `ResNet50_Weights.IMAGENET1K_V2` (file `resnet50-11ad3fa6.pth`, cùng trọng số tuần 4–6); `fc = Identity`; `eval()`; không fine-tune |
| Đầu vào | PIL → RGB |
| Resize | cạnh dài = 224, giữ tỷ lệ, BICUBIC |
| Padding | về 224×224, ảnh đặt giữa; màu đệm = trung bình RGB (làm tròn) của dải viền 2% của ảnh đã resize (packshot nền xám/trắng; tránh tạo cạnh đen như B2-v1) |
| Crop | không crop (giữ nguyên sản phẩm) |
| Chuẩn hóa | ToTensor, Normalize ImageNet mean/std |
| Embedding | 2048 chiều (global average pool), float32, CPU, 4 thread, deterministic, `manual_seed(42)` |
| Chuẩn hóa vector | L2 (eps 1e-12) |
| Similarity | cosine = tích vô hướng vector L2 |
| Ranking | giảm dần theo giá trị float32 chính xác |
| Tie-break | `sha256('42:'+query_id+':'+candidate_id)` tăng dần |
| Loại trừ | bỏ chính query (đã gộp product_code nên không còn biến thể cùng code) |

Đây là cấu hình visual **duy nhất**; không thử biến thể khác trên 50 query.

## 5. Metadata baseline — `M-ATTR-TFIDF` (không dùng CNN)

Công thức: S(q,c) = Σ_f w_f · 1[giá trị f của q bằng của c, cả hai không thiếu] + 0,10 · cos_TFIDF(detail_desc).

| Trường (`articles.csv`) | w |
|---|---:|
| product_type_no | 0,30 |
| colour_group_code | 0,15 |
| product_group_name | 0,10 |
| garment_group_no | 0,10 |
| graphical_appearance_no | 0,10 |
| detail_desc (TF-IDF cosine) | 0,10 |
| perceived_colour_master_id | 0,05 |
| perceived_colour_value_id | 0,05 |
| index_group_no | 0,05 |

- Trọng số đặt **a priori** theo thứ bậc: loại > màu > họa tiết > đối tượng. Không tinh chỉnh trên dữ liệu, nhãn hay ranking.
- **Giá trị thiếu:** chuỗi rỗng, `-1`, `Unknown`, `Undefined`. Thiếu ở một phía thì trường đó góp 0, **không** chuẩn hóa lại trọng số. `detail_desc` rỗng cho cosine 0.
- **TF-IDF:**
  - Chữ thường, token `[a-z0-9]+`, không dùng stop list.
  - tf = 1+ln(count); idf = ln((1+N)/(1+df))+1 với N = 145.
  - Vector chuẩn hóa L2. Fit trên mô tả của universe: không giám sát và không dùng nhãn.
- **Không dùng:** `prod_name` (tên thương mại), department/section (cấu trúc tổ chức), id.
- Điểm làm tròn 9 chữ số; tie-break và loại trừ giống visual.
- Tham chiếu cài đặt: `week7/scripts/protocol_lib.py`.

## 6. Ground truth: đánh giá con người, mù phương pháp

**Pool chấm mỗi query** gồm:
- Hợp của Top-5 visual và Top-5 metadata (5–10 sản phẩm; trùng thì chấm 1 lần).
- **2 anchor ngẫu nhiên:** lấy từ pool trừ phần hợp, thứ tự theo `sha256('42:anchor:'+q+':'+c)`. Anchor dùng để ước lượng tỷ lệ tương đồng do ngẫu nhiên (RQ1) và kiểm tra mức chú ý.

Tối đa 600 cặp.

**Mù:**
- Chỉ hiện ảnh query và ảnh candidate. Không hiện tên, mô tả, chữ màu, category, giá, điểm, thứ hạng hay phương pháp.
- Trộn cặp của mọi query; mỗi người chấm có thứ tự riêng (`Random(42+i)`).
- `pair_id` là token ngẫu nhiên. File khóa (pair → phương pháp/hạng/anchor) tách riêng và **chỉ mở sau khi** file nhãn đã được băm SHA-256 và ghi lại.
- Người dựng gói chấm (script) không được xem ranking trước khi khóa nhãn, nếu người đó cũng là người chấm.

**Người chấm:**
- Tối thiểu 2 người, chấm độc lập, không trao đổi.
- Ưu tiên người không tham gia xây dựng phương pháp. Nếu nghiên cứu viên tự chấm, phải ghi là giới hạn.

### 6.1 Annotation guide (thang 0–2)

Câu hỏi cho mỗi cặp: *"Nếu khách đang xem sản phẩm bên trái, sản phẩm bên phải có phải là một gợi ý tương tự hợp lý (có thể xem như sản phẩm thay thế) không?"*

| Nhãn | Định nghĩa | Ví dụ |
|---|---|---|
| **2 – Tương đồng cao** | Cùng loại sản phẩm (cùng chức năng mặc/dùng) **và** hình thức gần nhau: kiểu dáng/silhouette, độ dài, cổ/tay, chất liệu nhìn thấy; màu hoặc họa tiết giống hoặc gần | Quần jean skinny đen ↔ quần skinny đen khác; sneaker trắng cổ thấp ↔ sneaker trắng cổ thấp khác |
| **1 – Tương đồng một phần** | Cùng loại nhưng kiểu dáng hoặc màu khác rõ; **hoặc** khác loại nhưng gần chức năng và hình thức | Váy đen dài ↔ váy hoa ngắn; boot cổ thấp nâu ↔ boot cổ cao đen; hoodie ↔ sweater cùng màu |
| **0 – Không tương đồng** | Khác loại và khác chức năng; chỉ giống màu hoặc nền ảnh | Quần đen ↔ túi đen; mũ ↔ giày |

Vai trò từng yếu tố (theo thứ tự ưu tiên):
1. **Category / chức năng** là điều kiện cần cho nhãn 2. Khác category thì tối đa là 1, và chỉ khi gần chức năng (áo khoác ↔ blazer, sneaker ↔ giày vải). Khác hẳn chức năng (quần ↔ túi) thì là 0, dù cùng màu.
2. **Kiểu dáng** (silhouette, độ dài, ống, cổ, quai, đế...) phân biệt 2 với 1 trong cùng category.
3. **Màu sắc / họa tiết** là yếu tố phụ. Cùng loại, cùng dáng nhưng khác màu vẫn có thể là 2 nếu là thay thế hợp lý; cùng loại, khác cả dáng lẫn màu thì là 1. **Chỉ trùng màu không bao giờ đủ cho nhãn ≥ 1.**
4. **Sản phẩm thay thế:** khách có thể chọn món này *thay cho* món đang xem cho cùng nhu cầu. Món phối kèm (áo ↔ quần hợp bộ) **không** phải thay thế, nên tối đa 0 hoặc 1 tùy mức gần chức năng; mặc định là 0.

Trường hợp khó:
- **Ảnh cận chi tiết / góc lạ:** chấm theo sản phẩm suy ra được. Không nhận ra sản phẩm thì chọn **"Không xác định"** (ghi là thiếu, **không** là 0).
- **Unisex/giới tính:** không dùng giới tính làm tiêu chí, trừ khi thiết kế khác rõ.
- **Bộ đồ / dungarees / jumpsuit ↔ váy liền:** cùng full body, gần chức năng nên tối đa 1, trừ khi hình thức gần như giống hệt.
- **Hai ảnh gần như trùng** (cùng thiết kế khác code) vẫn là 2. Ghi chú để kiểm tra trùng lặp, nhưng không đổi nhãn.
- **Phân vân giữa hai mức:** chọn mức thấp hơn và đánh dấu "uncertain"; cờ này chỉ dùng cho phân tích.

### 6.2 Quy trình

1. **Pilot** 5 query: chấm, so sánh, làm rõ guide. Sau pilot, guide chỉ được làm rõ câu chữ, **không** đổi thang, và phải băm lại trước khi chấm chính thức. Mọi thay đổi ghi vào changelog.
2. **Chấm chính thức**, rồi khóa nhãn (SHA-256).
3. **Gộp nhãn:**
   - Hai người trùng nhãn: lấy nhãn đó.
   - Lệch nhau: người thứ ba (adjudicator) xem cùng giao diện mù cùng hai nhãn và chọn một trong hai.
   - Không có adjudicator: lệch 1 bậc thì lấy min (bảo thủ, áp dụng như nhau cho hai phương pháp); lệch 2 bậc thì không giải quyết, tính là thiếu.
   - Chỉ một người chấm: dùng adjudicator nếu có, nếu không thì dùng nhãn đơn và gắn cờ.
4. **Nhãn thiếu không bao giờ tính là 0** (quy tắc mục 7).

## 7. Metric

Với rel_k là nhãn cuối của vị trí k trong Top-5 của phương pháp:

| Metric | Định nghĩa |
|---|---|
| **Precision@5** | tỷ lệ vị trí *đã chấm* có rel ≥ 1 |
| **MeanRelevance@5** | trung bình rel của các vị trí đã chấm (0–2) |
| **Pooled NDCG@5** | DCG = Σ rel_k / log2(k+1); **IDCG = DCG của 5 nhãn cao nhất trong toàn bộ pool đã chấm của query** (hợp + anchor). Gain tuyến tính; 2^rel−1 là phân tích độ nhạy |
| **Hit@5** | 1 nếu có ít nhất một rel = 2 |

- **Pooled NDCG ≠ NDCG chuẩn.** Các sản phẩm ngoài pool chưa được chấm, nên IDCG có thể thấp hơn lý tưởng thật và NDCG bị thổi phồng. Vì IDCG chung cho hai phương pháp trong cùng query, so sánh *giữa phương pháp* vẫn hợp lệ trong phạm vi pool. Ngoài ra không được diễn giải là "đạt X% mức tối ưu của catalog". Nếu IDCG = 0, query không xác định cho NDCG và bị loại cả hai phương pháp.
- **Nhãn thiếu:**
  - P@5 và MeanRel tính trên số vị trí đã chấm.
  - NDCG và Hit loại query nếu Top-5 có vị trí thiếu.
  - Nếu Top-5 có hơn 1 vị trí thiếu, loại query khỏi mọi so sánh ghép cặp.
  - Mọi loại trừ áp dụng cho cả hai phương pháp và đều được báo cáo số lượng.
- **Gộp:** trung bình theo query (mỗi query trọng số 1, *design-weighted*). Độ nhạy:
  - Trung bình cân bằng theo nhóm.
  - Trung bình theo trọng số catalog: w = stratum_size / stratum_queries.
  - Từng người chấm riêng.
  - Nhãn trung bình (mean label).
  - Bootstrap không phân tầng.

### Suy luận

- **RQ2 – endpoint chính:** Δ MeanRel@5 = visual − metadata. Bootstrap ghép cặp **phân tầng theo nhóm**, B = 10.000, `default_rng(42)`, percentile 95%. Chỉ kết luận "khác nhau" khi CI không chứa 0. Nếu CI chứa 0 thì ghi "chưa phát hiện khác biệt", **không** suy ra tương đương.
- **RQ1 – endpoint chính:** Δ = P@5(visual) − tỷ lệ anchor có rel ≥ 1, ghép cặp theo query. "Trên mức ngẫu nhiên" chỉ khi CI hoàn toàn > 0. Mức P@5 tuyệt đối báo kèm CI và không đặt ngưỡng "đạt".
- P@5, pooled NDCG@5 và Hit@5 là metric phụ, có CI, không dùng để khẳng định. Theo từng nhóm (7–10 query) chỉ mô tả.
- **Độ tin cậy nhãn:**
  - Weighted Cohen's κ tuyến tính, tính trước adjudication (chính). Phụ: κ quadratic, tỷ lệ đồng ý, ma trận 3×3, κ riêng cho Top-5 từng phương pháp và cho anchor.
  - CI bootstrap theo cụm query.
  - Nếu κ_w < 0,40, kết luận RQ được ghi là tạm thời; không chấm lại để nâng κ.
- **Cỡ mẫu:** n = 50. Nếu SD của Δ theo query khoảng 0,5 thì nửa độ rộng CI khoảng 0,14 điểm relevance. Khác biệt nhỏ hơn mức này nhiều khả năng sẽ "không phát hiện".

## 8. Tự phản biện (đã rà trước khi đóng băng)

| Vấn đề | Đánh giá | Xử lý |
|---|---|---|
| **Data leakage** | Chưa có nhãn nào tồn tại. Query chọn theo nhóm + seed, không dùng output phương pháp. ResNet-50 chỉ học ImageNet, không thấy H&M. TF-IDF fit trên mô tả universe (gồm query) là transductive nhưng không dùng nhãn. | Chấp nhận, ghi rõ |
| **Circular evaluation** | Ground truth là người, không dùng cosine hay metadata score. Nhưng: (a) người chấm chỉ xem ảnh, nên có thể nghiêng về tương đồng thị giác; (b) guide đặt category lên đầu, trùng với trọng số lớn nhất của metadata. Hai thiên lệch ngược chiều nhau và phản ánh đúng khái niệm "thay thế" của RQ, không phải vòng lặp. | Không hiển thị metadata cho người chấm; báo cáo κ riêng theo phương pháp |
| **Chọn đại diện** | Quy tắc cũ làm lệch màu (58% Black). | Đã sửa trước đóng băng, ghi trong `dataset_audit.json` |
| **Thiên lệch lấy mẫu query** | Sàn 5 query/nhóm làm nhóm nhỏ được lấy nhiều (xác suất 0,47 so với 0,26). | Báo kèm trung bình theo trọng số catalog và cân bằng theo nhóm |
| **Thiên lệch catalog** | 500 article là **các dòng đầu** của `articles.csv` qua bộ lọc từ khóa + viền sáng, có hạn mức nhóm; **không ngẫu nhiên**, không dùng CLIP. Black chiếm ưu thế, ít sản phẩm màu/hoa văn. | Mọi kết luận giới hạn trong catalog này; không khái quát cho H&M |
| **Công bằng candidate pool** | Cùng 144 candidate, không lọc category cho phương pháp nào. Nhóm nhỏ (Bags/Accessories 15) thì Top-5 chiếm 1/3 nhóm, dễ chạm trần và giảm khả năng phân biệt. | Báo theo nhóm, chỉ mô tả |
| **Metric và RQ** | RQ1 cần mốc ngẫu nhiên, nên thêm anchor. RQ2 dùng MeanRel vì đầy đủ nhãn (pool chứa mọi Top-5) và dùng thang 0–2. NDCG chỉ là pooled. | Một endpoint chính cho mỗi RQ để tránh đa kiểm định |
| **Tinh chỉnh trên tập đánh giá** | Một cấu hình visual, trọng số metadata cố định, pilot tách riêng. Không có tập dev để tinh chỉnh, và cũng không được phép tinh chỉnh. | Mọi thay đổi sau đóng băng tạo phiên bản mới kèm lý do |
| **Lặp lại lỗi tuần 1–6 (xem test nhiều lần)** | Ranking chạy **một lần**, băm lại, rồi mới tạo gói chấm; khóa nhãn trước khi mở file khóa. | Quy trình mục 9 |
| **Ảnh cận chi tiết / chất lượng ảnh** | Một số đại diện là ảnh cận. Không loại sau khi biết kết quả. | Nhãn "Không xác định" là thiếu |
| **Người chấm** | Nếu chỉ có tác giả thì có rủi ro thiên lệch xác nhận. | Ưu tiên người độc lập, báo cáo rõ |

### Kết luận KHÔNG được phép rút ra

- Hiệu quả cá nhân hóa, tỷ lệ mua, CTR hay doanh thu.
- Khái quát cho toàn bộ H&M hoặc ảnh không phải packshot.
- "Visual tốt hơn/kém hơn" khi CI chứa 0, hoặc dựa trên metric phụ hay theo nhóm.
- "Hai phương pháp tương đương" khi chỉ là chưa phát hiện khác biệt.
- So sánh với Recall@5 DeepFashion hoặc gọi cấu hình này là B2-v1.
- Giải thích nguyên nhân (vì sao visual nhầm) như kết luận; chỉ được mô tả như quan sát.
- Pooled NDCG như NDCG trên toàn catalog.

## 9. Trình tự thực thi lượt sau (đã cố định)

1. Kiểm `protocol_manifest.json`. Bất kỳ hash nào lệch thì dừng.
2. Trích embedding 145 ảnh **một lần**, lưu và băm. Tính Top-5 của cả hai phương pháp, lưu và băm. Kiểm tra chạy lại phải cho Top-5 giống bit.
3. Dựng gói chấm mù và file khóa; băm cả hai.
4. Pilot → (làm rõ guide, băm lại) → chấm chính thức → khóa nhãn.
5. Mở file khóa, tính metric, CI và κ theo đúng mục 7.
