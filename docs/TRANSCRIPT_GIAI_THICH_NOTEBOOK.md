# TRANSCRIPT GIẢI THÍCH NOTEBOOK — Dự đoán Hỏng hóc Thiết bị dưới Distribution Shift

> Tài liệu ôn tập & kịch bản vấn đáp cho `bai_tap_cuoi_khoa_<MSSV>.ipynb`.
> Mỗi mục gồm: **Nói gì khi thuyết trình** → **giải thích code từng dòng** → **cách đọc output** → **Q&A dự phòng**.
> Các đoạn *in nghiêng trong ngoặc kép* là câu nói mẫu, đọc được trong 20–30 giây.

---

# PHẦN 0 — Thiết lập môi trường & nạp dữ liệu

## Ô imports & cấu hình

```python
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
```

- Mọi thứ ngẫu nhiên (chia fold, khởi tạo mô hình, random search) đều gắn `random_state=42` → **kết quả tái lập 100%**: người chấm chạy lại ra đúng con số trong bài.
- `C_A` (xanh) = Dây chuyền A/Train, `C_B` (đỏ) = Dây chuyền B/Test — bảng màu nhất quán toàn bài, nhìn màu là biết đang nói về tập nào.
- `warnings.filterwarnings('ignore')`: chỉ để ẩn FutureWarning trang trí; LogisticRegression đã đặt `max_iter=3000` nên không có ConvergenceWarning nào bị che giấu.

## Ô nạp dữ liệu

**Output:** `Train (14000, 8) | Test (6000, 8)`, 0 giá trị thiếu.

*"Dữ liệu sạch — không missing. Điều quan trọng phải khai báo ngay: train là dây chuyền A, test là dây chuyền B — test không phải 'một phần dữ liệu giấu đi' mà là MỘT NHÀ MÁY KHÁC. Đây là điểm làm bài này khó hơn bài phân loại thông thường."*

---

# PHẦN 1 — Khám phá dữ liệu (EDA) · Rubric 1.0đ

## 1.1 Thống kê mô tả & mất cân bằng

**Đọc bảng describe:** nhiệt độ môi trường ~300K (~27°C); nhiệt quy trình ~310K — luôn nóng hơn môi trường ~10K vì điểm cắt sinh nhiệt; tốc độ ~1540 rpm; mômen ~40 Nm; độ mòn dao 0–253 phút (biến duy nhất "tích luỹ theo thời gian").

**Con số quan trọng nhất:** tỉ lệ hỏng Train **7.36%** | Test **7.95%**.

*"Hai điều rút ra: (1) lớp hỏng chỉ ~7–8% → mất cân bằng mạnh, accuracy vô nghĩa vì đoán 'không hỏng' cho tất cả đã đúng 92.6% — nên toàn bài dùng AUC-PR, F1, Precision-Recall; (2) tỉ lệ hỏng hai dây chuyền GẦN BẰNG NHAU — dấu hiệu sớm rằng cái thay đổi là phân phối đầu vào P(x), không phải cơ chế sinh nhãn P(y|x). Phần 3 sẽ khai thác nhận xét này."*

## 1.2 So sánh phân phối A vs B — dấu hiệu shift

Vẽ KDE (histogram làm mượt) chồng hai tập cho từng biến, kèm Δmean.

**4 phát hiện:**
- Nhiệt môi trường **+2.5K**, nhiệt quy trình **+1.9K** → B nóng hơn (đúng bối cảnh đề).
- Tốc độ quay **+70 rpm** → B chạy nhanh hơn ("chế độ tải khác").
- Mômen **−3.4 Nm** → B tải nhẹ hơn chút.
- Độ mòn dao: hai đường **trùng khít** → ổn định giữa hai nhà máy (mòn theo giờ dùng, không liên quan khí hậu).

*"Đây là covariate shift — P(x) đổi. Phần 1 chỉ 'nhìn thấy'; Phần 3 sẽ định lượng bằng PSI/KS và drift classifier."*

## 1.3 Correlation heatmap

**Output:** tương quan với `hong_hoc`: `do_mon_dao` **0.195**, các biến còn lại < 0.07. Hai biến nhiệt tương quan với nhau **r ≈ 0.89**.

*"Ba nhận xét: (1) độ mòn dao là tín hiệu tuyến tính mạnh nhất; (2) hai biến nhiệt gần như song sinh — chính HIỆU của chúng (chenh_lech_nhiet) mới mang thông tin mới, đó là lý do khai sinh feature này ở Phần 2; (3) các tương quan ≈ 0 KHÔNG có nghĩa biến vô dụng — cơ chế hỏng là phi tuyến & tương tác (công suất nguy hiểm ở cả hai cực thì Pearson đo ra đúng 0). Giả thuyết phi tuyến này được xác nhận ở 2.2 bằng MI + bảng ngũ phân vị, và ở Phần 4 khi mô hình cây đè bẹp Logistic Regression."*

⚠️ Lưu ý logic: tương quan yếu *một mình* chưa chứng minh phi tuyến (có thể biến vô dụng thật). Phải trỏ đến bằng chứng loại trừ: MI cao dù Pearson ≈ 0, quan hệ chữ U ở 2.2b, cây ≫ tuyến tính ở Phần 4.

## 1.4 Biến phân loại

Hạng **L** và ca **Đêm** hỏng nhỉnh hơn ~0.7 điểm % → tín hiệu yếu, giữ lại làm biến bổ trợ (one-hot). Feature importance ở Phần 4 sau đó xác nhận chúng gần như không đóng góp.

## Q&A Phần 1
1. **Vì sao không dùng accuracy?** — Lớp hỏng 7.4%: đoán toàn 0 đạt 92.6% accuracy mà vô dụng. AUC-PR có mốc ngẫu nhiên = tỉ lệ dương (~0.08) nên phản ánh đúng độ khó.
2. **Nhìn EDA, shift loại gì?** — Covariate shift: P(x) dịch nhưng tỉ lệ nhãn hai tập gần nhau + đề nói "cùng cơ chế vật lý" → P(y|x) bất biến.
3. **Pearson thấp sao vẫn giữ biến?** — Pearson chỉ đo quan hệ tuyến tính; chữ U hoặc tương tác cho Pearson ≈ 0. MI ở Phần 2 chứng minh biến vẫn mang tin.

---

# PHẦN 2 — Tiền xử lý & Feature Engineering · Rubric 1.5đ

## 2.1 Bảng 4 feature cơ học

*"Máy không hỏng vì MỘT biến cao hay thấp, mà vì TỔ HỢP các biến rơi vào vùng nguy hiểm. Tương quan tuyến tính không nhìn thấy tổ hợp. Nhóm em 'dịch' 4 cơ chế hỏng mà đề gợi ý thành 4 feature."*

| Feature | Công thức | Cơ chế | Giải thích khi bị hỏi |
|---|---|---|---|
| `chenh_lech_nhiet` | T_quytrình − T_môitrường | Tản nhiệt kém | Dòng nhiệt thoát tỉ lệ thuận với ΔT (như cốc cà phê nguội nhanh trong phòng lạnh). ΔT **NHỎ** bất thường = nhiệt không có đường thoát, kẹt trong máy → hỏng. **Chiều nguy hiểm là THẤP, không phải cao.** |
| `cong_suat_co` | τ × (rpm·2π/60) | Quá tải công suất | P = τ·ω. Nhân **2π/60** để đổi vòng/phút → radian/giây (1 vòng = 2π rad, 1 phút = 60s). Ra Watt, dải ~460–13,200W. |
| `tich_mon_momen` | mòn × mômen | Quá tải căng thẳng | Phép **nhân mã hoá chữ "VÀ"**: tích chỉ lớn khi cả hai cùng lớn. Dao mòn VÀ tải nặng = ứng suất vượt sức chịu. |
| `strain_index` | mòn × mômen / rpm | Overstrain | Chia thêm tốc độ: quay CHẬM = lực cắt "ngoạm" sâu hơn mỗi vòng. Tổ hợp xấu nhất: mòn + tải nặng + quay chậm. |

## Ô code `add_features` — từng dòng

- Viết thành **hàm** áp cho cả train và test → hai tập được biến đổi giống hệt nhau, không thể lệch công thức.
- `d = df.copy()`: không sửa dữ liệu gốc.
- `+1e-6` ở mẫu: chống chia 0 (rpm min = 1180 nên không xảy ra, nhưng code phòng thủ nên có).
- Tạo feature là phép tính **theo từng hàng**, không dùng thống kê của tập nào → áp cho test **không phải rò rỉ** (khác scaler).

## 2.2 Kiểm chứng — BA con đường độc lập

### (a) Trực quan — KDE theo nhãn
Mỗi feature vẽ 2 đường phân phối: bình thường (xanh) vs hỏng (đỏ). Feature có sức phân biệt ⇔ hai đường tách nhau.
- `tich_mon_momen`, `strain_index`: đường đỏ dịch hẳn sang phải → tách rõ nhất.
- `chenh_lech_nhiet`: đường đỏ nhô ở phía TRÁI (ΔT thấp) — khớp chiều "thấp = nguy hiểm".
- `cong_suat_co`: nhóm hỏng phình ở HAI ĐUÔI — dấu hiệu chữ U.

### (b) Bảng ngũ phân vị — "chiều" của nguy cơ
`pd.qcut(x, 5)` chia giá trị thành 5 nhóm bằng nhau về số mẫu (Q1 = 20% thấp nhất … Q5 = 20% cao nhất), rồi tính tỉ lệ hỏng từng nhóm:

| Tỉ lệ hỏng (%) | Q1 (thấp nhất) | Q2 | Q3 | Q4 | Q5 (cao nhất) |
|---|---|---|---|---|---|
| `chenh_lech_nhiet` | **11.7** | 5.8 | 6.3 | 6.4 | 6.5 |
| `cong_suat_co` | **10.5** | 6.7 | 5.7 | 5.4 | **8.6** |
| `tich_mon_momen` | 5.7 | 4.7 | 4.0 | 5.3 | **17.2** |
| `strain_index` | 5.2 | 4.6 | 4.1 | 5.6 | **17.2** |

(Tỉ lệ nền: 7.4%.)

*"Ba mẫu hình khác nhau: mòn×mômen và strain nguy hiểm ở Q5 (17.2% — gấp hơn 2 lần nền); công suất nguy hiểm ở CẢ HAI cực (chữ U: thấp = máy 'gằn', cao = quá tải); ΔT nguy hiểm ở Q1 (11.7%) — xác nhận ΔT THẤP mới là vùng rủi ro. Chữ U và 'nguy hiểm ở cực thấp' chính là thứ Pearson ≈ 0 bỏ sót — và là lý do Logistic Regression thua ở Phần 4."*

### (c) Định lượng — thí nghiệm A/B + Mutual Information

```python
auc_base = cross_val_score(HistGBM, train[NUM], y, cv=skf, scoring='average_precision').mean()
auc_aug  = cross_val_score(HistGBM, train_fe[ALL_NUM], y, cv=skf, scoring='average_precision').mean()
```

- **Thí nghiệm A/B sạch**: cùng mô hình, cùng 5 fold — chỉ khác bộ feature. Mọi chênh lệch là công của feature mới.
- **`cross_val_score`**: chấm mô hình bằng K-fold trong 1 dòng — chia 5 phần, luân phiên học 4 chấm 1, trả về 5 điểm, lấy mean. Mỗi điểm đến từ dữ liệu mô hình CHƯA thấy.
- **Vì sao CV trên train, không đo trên test?** "Giữ hay bỏ feature" là quyết định mô hình hoá — dựa vào test là rò rỉ. Test chỉ chạm một lần ở đánh giá cuối.
- **Kết quả:** 0.6217 → 0.6451 (**+0.023**), đo trên cùng bộ fold (so sánh cặp) nên không phải ăn may.
- **Mutual Information**: đo lượng thông tin X cho về y, bắt được cả quan hệ PHI TUYẾN (khác Pearson). 3/4 feature mới lọt top.

## 2.3 Encoding, Scaling, Imbalance — ba quyết định, ba lý do

### One-hot + drop_first
- Biến chữ → cột 0/1. `drop_first=True`: L/M/H chỉ cần 2 cột vì cột thứ ba luôn suy ra được (tổng = 1) — giữ đủ là **đa cộng tuyến hoàn hảo** ("bẫy biến giả"), bất ổn cho mô hình tuyến tính.
- `reindex(columns=train_cat.columns, fill_value=0)`: ép test có đúng bộ cột như train — phòng test thiếu hạng mục.

### StandardScaler — quy tắc chống rò rỉ quan trọng nhất

```python
scaler = StandardScaler().fit(Xtr_raw[ALL_NUM])   # FIT chỉ trên TRAIN
Xte[ALL_NUM] = scaler.transform(Xte_raw[ALL_NUM]) # test chỉ được TRANSFORM
```

*"Scaler cũng là thứ được HỌC — nó học mean và std. Ở đời thực, lúc huấn luyện chưa hề có dữ liệu dây chuyền B, nên mọi thống kê phải lấy từ A. Fit trên cả hai = thông tin test lẻn vào pipeline = kết quả đẹp giả tạo."*

**Bằng chứng hai-trong-một (điểm đáng khoe nhất):** sau scale, train mean ≈ 0 (đúng định nghĩa) còn test **lệch hẳn** — nhiệt môi trường **+1.26 SD**. Chứng minh đồng thời: KHÔNG rò rỉ (nếu fit cả hai thì test cũng ≈ 0) và shift là THẬT, đo được. Dấu âm của `chenh_lech_nhiet` (−0.6 SD) còn cho biết ΔT ở B co lại → nối sang insight Phần 5.

**Câu hỏi kinh điển:** *"RF đâu cần scaling, sao vẫn scale?"* → Đúng, mô hình cây bất biến với biến đổi đơn điệu. Nhưng LogisticRegression BẮT BUỘC cần (hội tụ, so sánh hệ số), và dùng chung một không gian feature giúp so sánh 3 mô hình công bằng. Scale không hại cây.

### Imbalance: class_weight chính, SMOTE minh hoạ
- **`class_weight='balanced'`**: w = n/(2·n_lớp) → lớp hỏng ≈ 6.8, lớp thường ≈ 0.54 — lỗi trên ca hỏng bị phạt nặng gấp **~12.6 lần**. Không tạo dữ liệu giả, chỉ đổi mức phạt.
- **SMOTE**: nội suy giữa các ca hỏng láng giềng đến khi cân bằng (`[12969,1031] → [12969,12969]`).
- **Vì sao chọn class_weight khi có shift?** SMOTE nội suy theo hình học của TRAIN (dây chuyền A) — nhân bản đúng vùng đang lệch với test, dễ làm mô hình tự tin sai ở vùng không khớp B. class_weight trung lập: không thêm điểm dữ liệu nào.

## Q&A Phần 2 (chọn lọc — bộ đầy đủ 20+ câu xem cuối tài liệu)
1. **2π/60 là gì?** — Đổi rpm → rad/s cho công thức P = τ·ω; bỏ đi thì không còn là Watt.
2. **ΔT cao hay thấp nguy hiểm?** — Thấp: Q1 hỏng 11.7% vs ~6%; dòng nhiệt thoát tỉ lệ thuận ΔT.
3. **Tạo feature cho test có rò rỉ?** — Không: tính theo từng hàng, không học thống kê từ tập nào.
4. **Nếu chỉ giữ 1 feature mới?** — `strain_index`: dự báo mạnh (Q5 17.2%) + kháng shift nhất (PSI 0.048).
5. **SMOTE + class_weight cùng lúc?** — Không: chồng hai cơ chế cùng mục đích → quá thiên lớp hiếm, precision sụp.

---

# PHẦN 3 — Phát hiện & Xử lý Distribution Shift · Rubric 2.0đ ⭐

Cấu trúc: đo bằng con số (3.1) → xác nhận bằng mô hình (3.2) → thử xử lý & so sánh trung thực (3.3).

## 3.1 PSI & KS-Test

### PSI là gì (giải thích cho người chưa biết)
*"PSI trả lời: phân phối feature ở test đã dịch bao xa so với train? Chia giá trị train thành 10 giỏ bằng nhau (theo phân vị của TRAIN — nghĩa của 'expected'), rồi xem test rơi vào các giỏ theo tỉ lệ nào. Test rơi đều 10%/giỏ → PSI = 0. Test dồn lệch giỏ → PSI tăng. Ngưỡng chuẩn ngành: < 0.1 không shift, 0.1–0.25 nhẹ, ≥ 0.25 mạnh."*

Chi tiết code: hai mép giỏ đặt ±∞ (giá trị test ngoài dải train vẫn được đếm); `clip(1e-6)` tránh log(0).

### Đọc bảng kết quả

| Feature | PSI | Mức | Ghi nhớ |
|---|---|---|---|
| `nhiet_do_moi_truong` | **1.08** | Mạnh | Gấp 4 lần ngưỡng "mạnh" — thủ phạm số một |
| `nhiet_do_quy_trinh` | **0.55** | Mạnh | Kéo theo từ nhiệt môi trường |
| `chenh_lech_nhiet` | **0.32** | Mạnh | Dẫn xuất từ 2 biến nhiệt nên cũng dịch |
| `toc_do_quay` / `momen_xoan` | 0.16 / 0.12 | Nhẹ | "Chế độ tải khác" |
| `strain_index`, `cong_suat_co`, `tich_mon_momen` | < 0.05 | Không | **Feature tự tạo kháng shift** |
| `do_mon_dao` | 0.001 | Không | Ổn định tuyệt đối (KS p = 0.86) |

**Hai insight ăn điểm:**
1. *"KS-test cho p ≈ 0 ở hầu hết feature — nhưng vì n = 14,000 quá lớn: mẫu lớn khiến KS phát hiện cả khác biệt không đáng kể. **P-value trả lời 'CÓ shift không', PSI trả lời 'shift LỚN bao nhiêu'** — em dùng PSI làm thước đo chính."*
2. *"Ba feature cơ học tự tạo đều PSI < 0.05 — vừa dự báo tốt (Phần 2) vừa miễn nhiễm shift. Lý do vật lý: B nóng hơn, quay nhanh hơn, nhưng quan hệ mòn–mômen–tốc độ ở đâu cũng vậy."*

## 3.2 Drift Classifier — tìm "thủ phạm"

```python
ydrift = np.r_[np.zeros(len(train_fe)), np.ones(len(test_fe))]   # train=0, test=1
proba_drift = cross_val_predict(rf_drift, Xdrift, ydrift, cv=..., method='predict_proba')[:,1]
```

**Ý tưởng:** *"Gộp hai tập, dán nhãn 'đến từ train'=0 / 'đến từ test'=1, huấn luyện mô hình phân biệt. Nếu cùng phân phối → không phân biệt được → AUC ≈ 0.5. AUC càng vượt 0.5, hai tập càng khác. Ưu điểm so PSI: PSI xét TỪNG biến, drift classifier nhìn TẤT CẢ biến + tương tác, và feature importance chỉ đích danh thủ phạm."*

**Chi tiết PHẢI giải thích được:** vì sao `cross_val_predict`? — *"Fit rồi chấm trên chính dữ liệu đã học thì mô hình 'thuộc bài', AUC bị thổi phồng. cross_val_predict đảm bảo mỗi điểm được chấm bởi mô hình chưa từng thấy nó — AUC 0.83 là con số trung thực."*

**Output:** AUC = **0.8279**; importance: nhiệt môi trường **0.46** ≫ nhiệt quy trình 0.19 ≈ ΔT 0.18 — **nhất quán với PSI** (hai phương pháp độc lập cùng chỉ một hướng).

## 3.3 (a) Importance Reweighting — density ratio

```python
drift_lr = CalibratedClassifierCV(LogisticRegression(max_iter=2000), cv=5).fit(Xdrift_sc, ydrift)
s = drift_lr.predict_proba(Xtr[ALL_NUM])[:,1]
w = (s/(1-s)) * ((ydrift==0).sum()/(ydrift==1).sum())
w = np.clip(w, np.quantile(w,0.01), np.quantile(w,0.99)); w = w/w.mean()
ess = (w.sum()**2)/(w**2).sum()
```

**Ý tưởng bằng lời thường:** *"Nếu test 'trông giống' một vùng dữ liệu nào đó nhiều hơn, cho các mẫu train ở vùng đó TRỌNG SỐ LỚN HƠN khi huấn luyện — kéo mô hình nghiêng về phân phối test. Trọng số lý tưởng = tỉ số mật độ w(x) = p_test(x)/p_train(x)."*

**Từng dòng:**
- Toán học: nếu s(x) = P(thuộc test | x) thì w = s/(1−s) × (n_train/n_test). Số hạng sau hiệu chỉnh train đông gấp 14/6.
- `CalibratedClassifierCV`: công thức chỉ đúng khi s là xác suất ĐƯỢC HIỆU CHUẨN thật, không phải điểm số thô.
- `clip(q01, q99)`: chặt đuôi 1% — vài điểm w cực lớn sẽ thống trị quá trình học.
- **ESS = (Σw)²/Σw²**: *"14,000 mẫu có trọng số lệch lạc chỉ 'đáng giá' bằng bao nhiêu mẫu đều nhau? Kết quả: 4,602 — 33%. Cái giá của reweighting là vứt bỏ 2/3 lượng thông tin huấn luyện."* ← con số then chốt để giải thích kết quả.

## 3.3 (b) So sánh trước/sau — kết quả trung thực

| Phương án | AUC-ROC | AUC-PR | F1 |
|---|---|---|---|
| Baseline (thr=0.5) | 0.874 | 0.670 | 0.757 |
| **Threshold Calibration** | 0.874 | 0.670 | **0.771** |
| Importance Reweighting | 0.865 | **0.649** ↓ | 0.761 |
| Reweight + Calib. | 0.865 | 0.649 | 0.768 |

**Đoạn quan trọng nhất toàn bài — học thuộc:**

*"Hai kết quả trái ngược, cả hai đều đúng lý thuyết. **Threshold Calibration cải thiện F1 0.757 → 0.771**: với lớp hiếm, ngưỡng 0.5 gần như không bao giờ tối ưu; chọn ngưỡng F1-tối ưu trên OOF của train — không chạm nhãn test — là thao tác rẻ, an toàn, luôn nên làm. Còn **Reweighting KHÔNG cải thiện, thậm chí giảm AUC-PR** — và đây là kết quả ĐÚNG, không phải bài làm sai. Lý do: covariate shift THUẦN — P(y|x) bất biến vì cùng cơ chế vật lý. Mô hình đủ mạnh học đúng quan hệ x→y trên train thì tự đúng luôn trên test, kể cả khi P(x) dịch — không có thiên lệch nào để reweighting sửa. Trong khi đó nó vẫn trả giá: ESS còn 33% → phương sai tăng. Sửa cái không hỏng, trả phí thật. Reweighting chỉ có ích khi train THIẾU HẲN vùng đặc trưng test có; ở đây train đã phủ đủ."*

*"Kết luận: feature kháng-shift (Phần 2) + threshold calibration là chiến lược thắng; reweighting được thử đầy đủ, báo cáo trung thực, KHÔNG áp dụng. Giá trị thật của pipeline shift là GIÁM SÁT: triển khai trên B thì tính PSI định kỳ — nếu shift tiến hoá thành concept drift, hệ thống cảnh báo, gán nhãn dữ liệu B, huấn luyện lại."*

## Q&A Phần 3
1. **Cho mô hình drift nhìn test có rò rỉ?** — Không: chỉ nhìn FEATURES không nhãn — đúng bản chất phát hiện shift, và đúng thực tế (nhà máy mới có sensor data trước khi có nhãn hỏng). Rò rỉ là khi NHÃN test lọt vào huấn luyện/chọn mô hình dự đoán hỏng.
2. **PSI 1.08 nghĩa là gì bằng lời?** — Phân phối nhiệt môi trường B lệch tới mức phần lớn dân số test rơi sai giỏ so với train; gấp 4 lần ngưỡng "mạnh" chuẩn ngành.
3. **Vì sao ngưỡng 3.3 (0.767) khác 4.2 (0.648)?** — 3.3 chọn trên OOF CÓ trọng số density-ratio (ngưỡng "nhạy shift"); Phần 4 dùng OOF chuẩn không trọng số. Cả hai đều train-only. Chủ động nói trước khi bị hỏi.
4. **Khi nào reweighting mới đáng dùng?** — Khi vùng đặc trưng test nghèo nàn trong train (support mismatch). Chẩn đoán: gap in-domain vs transfer lớn + ESS còn chấp nhận được.

---

# PHẦN 4 — Xây dựng mô hình & Đánh giá · Rubric 2.0đ

## Chọn 3 mô hình có chủ đích

*"Bậc thang độ phức tạp: Logistic Regression — tuyến tính, làm mốc + kiểm chứng giả thuyết phi tuyến; Random Forest — bagging; HistGradientBoosting — boosting hiện đại của sklearn (cùng họ LightGBM, không cần cài thêm gói ngoài). Tất cả class_weight='balanced', scoring = average_precision."*

## 4.1 RandomizedSearchCV + Stratified 5-Fold

- **Randomized vs Grid:** không gian liên tục nhiều chiều → lấy mẫu ngẫu nhiên 15 tổ hợp phủ tốt hơn lưới thưa cùng chi phí.
- **`loguniform`** cho C, learning_rate: các tham số tác động theo BẬC ĐỘ LỚN (0.01→0.1 quan trọng như 0.1→1).
- Mỗi tổ hợp chấm bằng Stratified 5-Fold trên train — chọn siêu tham số không đụng test.

**Output:** LogReg **0.2685** | RF **0.6582** | HistGBM **0.6584**. *"Ngay tại CV: hai mô hình cây gấp ~2.4 lần LogReg — giả thuyết phi tuyến xác nhận bằng số."*

## 4.2 Đánh giá trên test & bảng so sánh

### Hàm `best_thr` — giải thích từng dòng (hay bị hỏi nhất Phần 4)

```python
def best_thr(model):   # ngưỡng F1-tối ưu chọn trên OOF train (không đụng test)
    oof = cross_val_predict(model, Xtr, ytr, cv=cv, method='predict_proba')[:,1]
    pr,rc,th = precision_recall_curve(ytr, oof); f1=2*pr*rc/(pr+rc+1e-9)
    return th[np.argmax(f1[:-1])]
```

- **Dòng 1 — `cross_val_predict(...)[:,1]`:** tạo dự đoán **OOF (out-of-fold)** — chia train làm 5, mỗi mẫu được dự đoán bởi mô hình huấn luyện trên 4 phần KHÔNG chứa nó → 14,000 xác suất "như thể dữ liệu mới". `[:,1]` lấy cột xác suất lớp 1 (hỏng).
- **Dòng 2 — `precision_recall_curve`:** quét MỌI ngưỡng có thể, trả về 3 mảng: precision, recall (dài n+1) và ngưỡng `th` (dài n — ít hơn 1 phần tử vì sklearn thêm điểm mút (recall=0, precision=1) không ứng với ngưỡng nào). Rồi tính F1 tại từng ngưỡng theo công thức trung bình điều hoà 2·P·R/(P+R); `+1e-9` tránh chia 0/0.
- **Dòng 3 — `f1[:-1]` và `argmax`:** bỏ phần tử cuối để hai mảng f1 và th thẳng hàng (cùng độ dài), rồi lấy chỉ số F1 lớn nhất → trả về **ngưỡng tối ưu thr\***.
- **Vì sao cả hàm này hợp lệ:** mọi thứ tính trên train OOF — **test không tham gia chọn ngưỡng**. Chọn ngưỡng trên test là gian lận theo tiêu chí chấm.

### Vòng lặp đánh giá

```python
m = srch.best_estimator_          # mô hình tốt nhất từ search, đã refit trên toàn bộ train
p = m.predict_proba(Xte)[:,1]     # LẦN ĐẦU TIÊN test xuất hiện — chỉ để đánh giá
thr = best_thr(m)                 # ngưỡng từ train OOF
```

Mỗi mô hình báo cáo: CV_AUC_PR (điểm tuning trên train) + AUC-ROC/AUC-PR (không phụ thuộc ngưỡng) + F1@0.5 và F1@thr\* (kèm ngưỡng — đúng quy tắc "mọi F1 phải khai báo ngưỡng và nguồn gốc ngưỡng").

**Bảng kết quả (thuộc lòng):**

| Model | CV AUC-PR | AUC-ROC | AUC-PR | F1@0.5 | **F1@thr\*** | thr\* |
|---|---|---|---|---|---|---|
| **Random Forest** | 0.6582 | **0.8806** | **0.6855** | 0.7661 | **0.7741** | 0.648 |
| HistGradientBoosting | 0.6584 | 0.8623 | 0.6606 | 0.7497 | 0.7689 | 0.775 |
| Logistic Regression | 0.2685 | 0.7435 | 0.2339 | 0.2395 | 0.3083 | 0.683 |

*"Random Forest dẫn đầu mọi metric: F1 = 0.774 — con số xếp hạng giữa các nhóm — tại ngưỡng 0.648 chọn trên OOF train. Mốc để thấy AUC-PR 0.69 là tốt: đoán mò chỉ đạt 0.08."*

## 4.3 Mổ xẻ mô hình tốt nhất

- **Feature importance:** `do_mon_dao` đứng đầu; **4/6 feature quan trọng nhất là feature tự tạo** (cong_suat_co, chenh_lech_nhiet, tich_mon_momen, strain_index); biến phân loại ≈ 0.
- **Confusion matrix (thr=0.65):** recall **75.1%**, precision **79.9%**, **90 báo động giả**/6,000 ca.

*"Diễn giải vận hành: cứ 4 ca hỏng sắp xảy ra, bắt được 3; khi mô hình kêu 'sắp hỏng', 4/5 lần kêu đúng. 90 lần dừng máy kiểm tra oan trên 6,000 ca trực là chi phí rất chấp nhận được so với thiệt hại một ca hỏng đột ngột."*

## Q&A Phần 4
1. **Vì sao RF thắng HistGBM dù CV hoà?** — CV chênh 0.0002 = trong sai số → kết luận trung thực: "hai mô hình cây tương đương trên CV; sang test RF trội hơn, khả năng vì bagging phương sai thấp hơn boosting khi phân phối dịch."
2. **Vì sao LogReg tệ (AUC-PR 0.23)?** — Chữ U của công suất + ngưỡng gãy của độ mòn (>200 phút vọt lên 19%): mô hình tuyến tính chỉ vẽ được một mặt phẳng cắt.
3. **F1 báo cáo tại ngưỡng nào?** — Luôn nói kèm: "F1 = 0.774 tại ngưỡng 0.648, chọn trên OOF train — test không tham gia chọn ngưỡng."
4. **Sao không dùng XGBoost/LightGBM?** — HistGradientBoosting là bản cùng thuật toán của sklearn, không phụ thuộc gói ngoài — máy người chấm chắc chắn chạy được.
5. **cross_val_score vs cross_val_predict?** — score cho ĐIỂM SỐ mỗi fold (dùng 2.2c so sánh feature); predict cho DỰ ĐOÁN từng mẫu (dùng khi cần chính dự đoán: AUC drift 3.2, chọn ngưỡng 4.2).

---

# PHẦN 5 — Báo cáo cuối khoá · Rubric 0.5đ

Không có code — đi theo mạch "phương pháp → kết quả → hành động → giới hạn":

**5.1 Phương pháp (30 giây):** *"Pipeline 5 bước khép kín: EDA phát hiện imbalance + shift; 4 feature cơ học; tiền xử lý chống rò rỉ — scaler fit chỉ trên train; định lượng shift bằng PSI/KS + drift classifier; xử lý bằng threshold calibration sau khi chứng minh reweighting không phù hợp; 3 mô hình tuning bằng RandomizedSearch + Stratified K-Fold, đánh giá đa chiều trên dây chuyền B."*

**5.2 Ba con số chốt:** PSI nhiệt môi trường **1.08** + drift AUC **0.83** (shift thật và mạnh); RF **F1 ≈ 0.77** trên dây chuyền chưa từng thấy; feature tự tạo **+0.023 AUC-PR** và **PSI < 0.05** (kháng shift).

**5.3 Insight bảo trì (nói như nói với quản đốc):**
1. Giám sát `chenh_lech_nhiet` **THẤP** trên dây chuyền mới — ΔT thấp = nhiệt kẹt (Q1 hỏng 11.7%); vùng khí hậu nóng làm ΔT co lại ~0.6K → B càng cần cảnh báo sớm.
2. Thay dao chủ động theo ngưỡng mòn — tín hiệu mạnh nhất và KHÔNG shift, dùng chung mọi nhà máy.
3. Cảnh báo tổ hợp "dao mòn + mômen lớn + tốc độ thấp" (strain) — giảm tải hoặc thay dao ngay.
4. Ngưỡng quyết định chọn theo CHI PHÍ (bỏ sót vs dừng máy oan), không cố định 0.5.

**5.4 Hạn chế (chủ động nêu trước):** chỉ xử lý covariate shift — concept drift thì phải gán nhãn B + retrain; chưa có chiều thời gian; nhãn hiếm → khoảng tin cậy F1 rộng; hướng xa: CORAL/domain adaptation.

---

# PHỤ LỤC A — Bộ câu hỏi bẫy (mọi phần)

**T1. "Feature engineering là thừa — cây tự học được tương tác?"** → Cây chỉ cắt vuông góc với trục; tích/thương là đường hyperbol, cây phải xấp xỉ bằng nhiều nhát bậc thang. Tính sẵn = biến đường cong thành trục thẳng. Bằng chứng: +0.023 AUC-PR CV, 4/6 importance hàng đầu. Cộng: diễn giải vật lý + kháng shift — cây không tự sinh ra được.

**T2. "+0.023 có chắc không phải nhiễu?"** → So sánh cặp trên cùng 5 fold, cải thiện nhất quán qua fold; hội tụ với 2 nguồn bằng chứng độc lập (ngũ phân vị, MI).

**T3. "Bỏ 4 feature mới thì mất gì?"** → Trực tiếp: CV AUC-PR 0.645 → 0.622. Gián tiếp nặng hơn: mất nhóm feature kháng shift, mô hình dựa nhiều hơn vào biến nhiệt (PSI 1.08) → rủi ro tổng quát hoá tăng.

**T4. "B nóng cả môi trường lẫn quy trình — ΔT đâu có đổi?"** → Đo được: môi trường +2.5K nhưng quy trình chỉ +1.9K → ΔT co ~0.6K. Môi trường nóng nhanh hơn máy nóng theo → khoảng đệm tản nhiệt hẹp đi.

**T5. "Nếu nhóm khác báo F1 = 0.9 thì sao?"** → ~16% ca hỏng trong train không khớp bất kỳ cơ chế vật lý nào — sàn nhiễu không thể vượt. Trần thực nghiệm ≈ 0.78. F1 ≥ 0.85 khả năng cao do rò rỉ test vào chọn ngưỡng/mô hình.

**T6. "Vì sao chọn RF theo bảng test — có phải chọn mô hình trên test không?"** → Bảng so sánh trên test là YÊU CẦU của rubric (báo cáo trung thực nhiều mô hình). Việc tuning/chọn tham số đều bằng CV trên train; trên CV hai mô hình cây tương đương, nên kết luận đúng đắn là "RF và HistGBM đều dùng được, RF trội hơn khi chuyển miền" — không phải đi tinh chỉnh tiếp trên test.

# PHỤ LỤC B — Thuật ngữ 1 dòng

| Thuật ngữ | Nghĩa 1 dòng |
|---|---|
| Covariate shift | P(x) đổi giữa train/test, P(y\|x) giữ nguyên — đúng bài này |
| Concept drift | P(y\|x) đổi — cơ chế sinh nhãn thay đổi; reweighting bó tay, phải gán nhãn mới |
| PSI | Đo độ dịch phân phối 1 biến; <0.1 ổn, ≥0.25 mạnh |
| KS-test | Kiểm định 2 phân phối có khác nhau; n lớn → p≈0 dù khác biệt nhỏ |
| Drift classifier | Mô hình phân biệt train vs test; AUC≈0.5 = không shift |
| Density ratio | w(x) = p_test(x)/p_train(x) — trọng số kéo train về phía test |
| ESS | Cỡ mẫu hiệu dụng sau khi đánh trọng số = (Σw)²/Σw² |
| OOF | Out-of-fold: dự đoán cho mẫu train bởi mô hình không học mẫu đó |
| CV / K-Fold | Chia K phần, luân phiên học (K−1) chấm 1 — ước lượng trung thực |
| Stratified | Mỗi fold giữ nguyên tỉ lệ lớp (7.4% hỏng) |
| AUC-PR | Diện tích dưới đường Precision-Recall; mốc ngẫu nhiên = tỉ lệ dương (~0.08) |
| AUC-ROC | Diện tích dưới ROC; mốc ngẫu nhiên 0.5; bị "nịnh" khi lớp âm áp đảo |
| F1 | Trung bình điều hoà precision & recall; phụ thuộc ngưỡng — luôn khai báo ngưỡng |
| Precision / Recall | Cảnh báo đáng tin bao nhiêu / bắt được bao nhiêu % ca hỏng |
| One-hot + drop_first | Biến chữ → cột 0/1; bỏ 1 cột tránh bẫy biến giả |
| StandardScaler | (x − mean)/std; fit CHỈ trên train để không rò rỉ |
| class_weight='balanced' | Phạt lỗi lớp hiếm nặng hơn theo w = n/(2·n_lớp) |
| SMOTE | Sinh mẫu lớp hiếm bằng nội suy láng giềng — cẩn thận khi có shift |
| Mutual Information | Lượng thông tin X cho về y; bắt được quan hệ phi tuyến |
| RandomizedSearchCV | Thử N tổ hợp siêu tham số ngẫu nhiên, chấm bằng CV |
| Threshold calibration | Chọn ngưỡng quyết định tối ưu (trên OOF train) thay vì 0.5 |
