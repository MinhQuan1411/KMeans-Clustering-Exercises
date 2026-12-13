# K-Means Clustering Exercises – Phân cụm điện năng, pin xe điện và sức khoẻ bệnh nhân

Bài kiểm tra **Buổi 4 – Học máy (Machine Learning)**. Ba bài dùng chung một kỹ thuật **học không giám sát K-Means** trên ba bộ dữ liệu khác nhau:

| Bài | Bài toán | Dữ liệu | Đặc trưng dùng để phân cụm | Nhãn gán cho cụm |
|---|---|---|---|---|
| 1 | Phân loại mức tiêu thụ điện | `energy_consumption_dataset.csv` (100 mẫu) | `Energy_kWh`, `Temperature_C`, `Time_Hour` | Low / Medium / High |
| 2 | Hành vi lái xe điện và độ chai pin | `ev_driving_behavior.csv` (300 tài xế) | tốc độ TB, gia tốc TB, tần suất phanh gấp, số chu kỳ sạc-xả, % chai pin / 1000 km | Battery Healthy / Moderate Wear / High Degradation |
| 3 | Nhóm nguy cơ tiểu đường | `patient_health_clustering.csv` (500 bệnh nhân) | glucose, insulin, BMI, huyết áp, tuổi | Low / Medium / High Diabetes Risk |

---

## 👥 Sinh viên thực hiện

| STT | Họ và tên | GitHub |
|:-:|---|---|
| 1 | Lại Đỗ Minh Quân | [@MinhQuan1411](https://github.com/MinhQuan1411) |
| 2 | Nguyễn Vũ Thanh | [@JustStarbon112](https://github.com/JustStarbon112) |
| 3 | Hồ Ấn Triệu | [@HoAnTrieu](https://github.com/HoAnTrieu) |
| 4 | Nguyễn Thị Thủy Tiên | [@ohgum998-max](https://github.com/ohgum998-max) |

## 1. Quy trình chung (giống nhau ở cả 3 bài)

```mermaid
flowchart TB
    subgraph PREP["📂 Chuẩn bị dữ liệu"]
        direction LR
        A["Đọc dữ liệu"] --> B["Chọn đặc trưng"] --> C["StandardScaler<br/>z-score"]
    end
    subgraph CLU["🧠 Phân cụm"]
        direction LR
        D["KMeans<br/>k=3 · n_init=10 · random_state=42"] --> E["Trung bình theo cụm"] --> F["Sắp xếp cụm theo 'mức độ'"] --> G["🏷️ Gán nhãn dễ hiểu"]
    end
    subgraph RES["📊 Kết quả"]
        direction LR
        H["📝 Thống kê · nhận xét · giải pháp"]
        I["💾 Lưu CSV kết quả"]
        J["📈 Vẽ biểu đồ"]
    end
    C --> D
    G --> H & I & J

    classDef input fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef ctrl fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef comm fill:#FFF8E1,stroke:#F9A825,stroke-width:2px,color:#E65100
    classDef proc fill:#EDE7F6,stroke:#5E35B1,stroke-width:2px,color:#311B92
    classDef store fill:#E0F7FA,stroke:#00ACC1,stroke-width:2px,color:#006064
    classDef out fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    class A,B input
    class C,D,E,F,G proc
    class I store
    class H,J out
    style PREP fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style CLU fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
    style RES fill:#F8FAFC,stroke:#94A3B8,stroke-width:1px,stroke-dasharray:5 3,color:#334155
```

<sub>🟦 Đầu vào / cảm biến · 🟩 Vi điều khiển / bộ điều khiển · 🟨 Truyền thông · 🟪 Xử lý / AI · 🩵 Lưu trữ / Cloud · 🟥 Đầu ra / cơ cấu chấp hành</sub>

- **Chuẩn hoá z-score** đưa mọi đặc trưng về trung bình 0, độ lệch chuẩn 1. Nếu không chuẩn hoá, đặc trưng có đơn vị lớn sẽ chi phối khoảng cách Euclid; ví dụ glucose ~200 mg/dL lấn át BMI ~30.
- **K-Means** lặp hai bước: gán mỗi điểm vào tâm gần nhất, rồi dời tâm về trung bình cụm. Thuật toán dừng khi các tâm hội tụ, tức tổng bình phương khoảng cách trong cụm (inertia) đạt cực tiểu địa phương. `n_init=10` chạy lại 10 lần với tâm khởi tạo khác nhau và giữ lần tốt nhất. `random_state=42` giúp kết quả lặp lại được.
- **Gán nhãn**: K-Means chỉ trả về số thứ tự cụm 0/1/2, không mang ý nghĩa. Vì vậy chương trình xếp các cụm theo một chỉ số rồi đặt tên:
  - Bài 1: điện năng trung bình.
  - Bài 2: % chai pin trung bình.
  - Bài 3: điểm rủi ro = glucose + insulin + BMI.

## 2. Chi tiết từng bài

### Bài 1 – `Bai1-kiemtra.py`: Phân cụm mức tiêu thụ điện
- Phân 100 bản ghi theo điện năng, nhiệt độ và giờ trong ngày, rồi vẽ scatter **giờ – điện năng** tô màu theo nhãn.
- File dữ liệu có đuôi `.csv` nhưng **thực chất là file Excel (.xlsx)**, nên code đọc bằng `pd.read_excel`.

### Bài 2 – `Bai2-kiemtra.py`: Hành vi lái xe điện
- Phân 300 tài xế thành 3 nhóm. In ra thông số trung bình của **nhóm chai pin cao nhất**, kèm nhận xét và 6 giải pháp: hạn chế tăng tốc đột ngột, giảm phanh gấp, dùng chế độ ECO…
- Vẽ scatter **tốc độ – % chai pin**.

### Bài 3 – `Bai3-kiemtra.py`: Nguy cơ tiểu đường
- Phân 500 bệnh nhân theo 5 chỉ số sức khoẻ. Cụm có tổng glucose + insulin + BMI lớn nhất là **nguy cơ cao**.
- Vẽ **biểu đồ cột** số bệnh nhân mỗi nhóm và **scatter 3D** (glucose, BMI, tuổi).

## 3. Kết quả (tính từ các file trong `results/`)

**Bài 1.** Dữ liệu có sẵn cột nhãn thật `Label`, nên có thể đối chiếu: **95/100 mẫu (95 %) khớp** với nhãn K-Means gán.

| Nhãn thật \ Dự đoán | High | Low | Medium |
|---|---|---|---|
| High | 22 | 0 | 2 |
| Low | 0 | 28 | 0 |
| Medium | 0 | 3 | 45 |

Trung bình theo cụm:

| Cụm | Điện năng (kWh) | Nhiệt độ (°C) | Giờ |
|---|---|---|---|
| Low | 2.93 | 26.8 | ~3 h (ban đêm) |
| Medium | 5.16 | 29.4 | ~15 h |
| High | 7.53 | 32.8 | ~14.5 h |

**Bài 2.**

| Nhóm | Số tài xế | Tốc độ TB | Gia tốc | Phanh gấp | Chu kỳ sạc | Chai pin / 1000 km |
|---|---|---|---|---|---|---|
| Battery Healthy | 90 | 40.4 km/h | 0.63 m/s² | 1.5 | 93 | 0.74 % |
| Moderate Wear | 120 | 73.1 km/h | 1.46 m/s² | 5.7 | 152 | 1.55 % |
| High Degradation | 90 | 109.3 km/h | 2.74 m/s² | 14.2 | 226 | **3.27 %** |

Lái nhanh, tăng tốc gắt, phanh gấp và sạc-xả nhiều đi cùng mức chai pin cao gấp khoảng **4,4 lần** nhóm lái êm.

**Bài 3.** So với cột `diabetes_outcome` có sẵn trong dữ liệu, dù cột này **không được dùng khi phân cụm**:

| Nhóm | Số BN | Glucose | Insulin | BMI | Tuổi | Số BN thực sự mắc bệnh |
|---|---|---|---|---|---|---|
| Low Risk | 201 | 86.1 | 45.2 | 22.1 | 28.9 | 0 |
| Medium Risk | 176 | 118.9 | 118.8 | 28.6 | 45.2 | 2 |
| High Risk | 123 | 178.6 | 217.9 | 36.0 | 58.8 | **123 / 123** |

Cụm nguy cơ cao chứa toàn bộ 123 bệnh nhân mắc tiểu đường. Chỉ có 2 ca mắc bệnh rơi vào nhóm trung bình.

## 4. Cấu trúc thư mục

```
Bai1-kiemtra.py, Bai2-kiemtra.py, Bai3-kiemtra.py   mã nguồn 3 bài
data/      dữ liệu gốc (energy… là file Excel đặt đuôi .csv)
results/   CSV kết quả: thêm cột Cluster và nhãn
docs/      báo cáo bài kiểm tra (.docx)
```

## 5. Cài đặt và chạy

```bash
pip install pandas numpy scikit-learn matplotlib openpyxl
python Bai1-kiemtra.py
```

> ⚠️ Code đang dùng **đường dẫn tuyệt đối** `C:\Users\Admin\Downloads\...`. Khi chạy trên máy khác, sửa đường dẫn đọc và ghi file thành `data/<tên file>` và `results/<tên file>`.

## 6. Ưu điểm
- Quy trình chuẩn và rõ ràng: chuẩn hoá → K-Means → diễn giải cụm. Có `random_state` nên chạy lại cho kết quả giống nhau.
- **Tự động đặt tên cụm theo ý nghĩa** bằng cách sắp xếp trung bình, thay vì gán cứng số cụm. Kết quả dễ đọc với người không chuyên.
- Kết quả rất sát thực tế:
  - 95 % khớp nhãn thật ở bài 1;
  - nhóm nguy cơ cao ở bài 3 bắt được 100 % ca tiểu đường dù không dùng nhãn khi huấn luyện.
- Có phần nhận xét, giải pháp và biểu đồ, kể cả biểu đồ 3D. Kết quả được lưu ra CSV để kiểm tra lại.

## 7. Nhược điểm / hạn chế
1. **Số cụm k = 3 được chọn sẵn**, không kiểm chứng bằng phương pháp Elbow, chỉ số Silhouette hay Davies–Bouldin.
2. **Đường dẫn tuyệt đối** tới thư mục Downloads, nên không chạy được ngay trên máy khác.
3. Bài 1 đọc một **file Excel mang đuôi `.csv`**, dễ gây nhầm lẫn. Đổi sang `read_csv` sẽ lỗi.
4. Không có chỉ số đánh giá cụm trong code. Độ khớp 95 % và 123/123 ở trên được tính thêm khi viết README.
5. K-Means giả định cụm có dạng cầu, kích thước tương đương và nhạy với ngoại lai; dữ liệu y tế thường không thoả các giả định này.
6. Bài 3 cộng thẳng glucose + insulin + BMI để tính điểm rủi ro. Ba chỉ số có thang đo khác nhau, nên glucose và insulin gần như quyết định toàn bộ điểm.
7. Code ba bài lặp lại gần như nguyên khối, chưa tách thành hàm dùng chung. Biểu đồ chỉ hiển thị (`plt.show()`) mà không lưu thành file.
8. Bài 2 và 3 kết luận dạng "nhân quả" (lái nhanh → chai pin), trong khi phân cụm chỉ cho thấy **tương quan**.

## 8. Hướng khắc phục & tối ưu
- Chọn k bằng **Elbow + Silhouette**. In thêm `silhouette_score`, `davies_bouldin_score`, và `adjusted_rand_score` khi có nhãn thật.
- Dùng đường dẫn tương đối với `pathlib.Path(__file__).parent / "data"`, hoặc nhận tham số dòng lệnh bằng `argparse`. Đổi tên file Excel về đuôi `.xlsx`.
- Gom code chung thành hàm `cluster_and_label(df, features, score_fn, labels)` và lưu biểu đồ bằng `savefig` vào `results/`.
- Tính điểm rủi ro trên dữ liệu **đã chuẩn hoá** (tổng z-score) hoặc có trọng số theo y văn. Có thể thử **Gaussian Mixture** hoặc **DBSCAN** cho cụm không có dạng cầu.
- Giảm chiều bằng **PCA** để vẽ 2D/3D cho cả 5 đặc trưng. Phân tích thêm độ quan trọng của từng đặc trưng trong mỗi cụm.
- Với bài toán có nhãn (bài 3), so sánh thêm mô hình có giám sát như Logistic Regression hay Random Forest.

## 🔐 Lỗ hổng còn tồn tại & hướng khắc phục (dành cho người tải về sử dụng)

> Đánh giá tĩnh mã nguồn ngày 13/12/2026. Dự án phục vụ **học tập**, chưa được kiểm thử bảo mật để dùng trong môi trường thật. Nếu tải về sử dụng, hãy đọc bảng dưới và khắc phục các mục 🔴 trước khi triển khai.

| # | Lỗ hổng | Vị trí | Mức | Rủi ro | Cách khắc phục |
|:-:|---|---|:-:|---|---|
| 1 | Dữ liệu sức khoẻ bệnh nhân | `data/patient_health_clustering.csv` | 🟠 Trung bình | Nếu thay bằng dữ liệu bệnh nhân thật mà không ẩn danh sẽ lộ thông tin sức khoẻ | Chỉ dùng dữ liệu mẫu/ẩn danh; không đưa dữ liệu thật lên GitHub |
| 2 | Đường dẫn tuyệt đối viết cứng (`C:\…`) | `Bai1-kiemtra.py`, `Bai2-kiemtra.py`, `Bai3-kiemtra.py` | 🟡 Thấp | Chạy trên máy khác sẽ lỗi, hoặc ghi/ghi đè file vào thư mục ngoài ý muốn nếu thư mục đó tồn tại | Đổi sang đường dẫn tương đối theo thư mục dự án (`pathlib.Path(__file__).parent`) hoặc tham số dòng lệnh |
| 3 | File Excel mang đuôi `.csv` | `data/energy_consumption_dataset.csv` (đọc bằng `pd.read_excel` trong `Bai1-kiemtra.py`) | 🟡 Thấp | Mở bằng công cụ CSV hoặc `pd.read_csv` sẽ báo lỗi định dạng, dễ gây nhầm lẫn | Đổi tên file thành `.xlsx` và sửa đường dẫn tương ứng trong code |
| 4 | Thư viện không ghim phiên bản | `requirements.txt` | 🟡 Thấp | Cài vào thời điểm khác có thể kéo bản mới không tương thích hoặc bản đã bị lỗi bảo mật | Tạo môi trường ảo (`python -m venv .venv`), cài rồi `pip freeze > requirements.lock`; kiểm tra bằng `pip-audit` |

### ✅ Checklist trước khi chạy

- [ ] Sửa đường dẫn đọc/ghi CSV về thư mục `data/` và `results/` của repo.

---
*Bài kiểm tra Buổi 4 – môn Học máy · Python, pandas, scikit-learn, matplotlib.*
