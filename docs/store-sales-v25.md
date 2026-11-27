# Store Sales v25

Tournament dùng ML truyền thống để dự báo doanh số theo 54 cửa hàng và 33 ngành hàng trong 16 ngày. Mỗi lượt fit học từ các mốc dự báo lịch sử có đủ thời gian quan sát nhãn. Các mô hình ước lượng `log1p(sales)`, hoặc học độ lệch so với một dự báo theo thứ trong tuần có điều chỉnh cho khuyến mãi.

## Tái tạo

Đặt bảy CSV gốc của cuộc thi trong `data/`, gồm `train.csv`, `test.csv`, `sample_submission.csv`, `stores.csv`, `transactions.csv`, `oil.csv` và `holidays_events.csv`. Chạy các lệnh sau từ gốc kho bằng Python 3.13. Thay `--threads` theo RAM và CPU có sẵn. [Dữ liệu Kaggle Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data)

```powershell
python -m pip install -r requirements-v25.txt
python -m src.tournament_v25 verify --threads 1
python -m src.tournament_v25 screen --threads 3
python -m src.curve_v25 --threads 2
python -m src.ensemble_v25 select --threads 3 --trials 16 --blend-trials 48
```

Nếu có bản lưu v15 từ các vòng trước, đặt `baseline_oof.npz` trong `models/v20_experiments/` trước khi chạy. Tệp này cung cấp các dự báo lịch sử và dự báo Kaggle v15 trên thang log. Pipeline kiểm tra nhãn của bản lưu với CSV huấn luyện và đối chiếu dự báo Kaggle v15 với `submission_best.csv` nếu bản CSV có sẵn. Đặt `submission_v18_oof.npz` trong `models/v24_experiments/` để so sánh thêm với nghiệm v18. Dùng các lệnh sau cho vòng hiệu chỉnh phần dư, kiểm định, xuất CSV và báo cáo.

```powershell
python -m src.residual_v25 prepare --threads 2
python -m src.residual_v25 select --threads 3
python -m src.residual_v25 audit --threads 3
python -m src.residual_v25 export --threads 3
python -m src.availability_v25 --threads 2
python -m src.report_v25 --threads 3
```

Bản clone chỉ có dữ liệu cuộc thi dùng dự báo cùng thứ làm tham chiếu. Sau lệnh `select` ở nhóm đầu, chạy các lệnh dưới đây.

```powershell
python -m src.ensemble_v25 audit --threads 3
python -m src.ensemble_v25 export --threads 3
python -m src.report_v25 --threads 3
```

Các lần huấn luyện có khóa theo dữ liệu, mã tạo dự báo, ngày chốt, cấu hình và số luồng. Có thể tiếp tục study Optuna từ SQLite bằng cách tăng `--trials` khi các đầu vào giữ nguyên. SQLite lưu cả lượt đã hoàn thành và lượt dừng sớm. Dùng đầu ra từ các lần chạy cùng mã nguồn và cùng môi trường để tái tạo.

## Mô hình và dữ liệu

- `demand_v25.py` xây panel, tính thống kê ngày cửa hàng hoạt động và sinh đặc trưng tại từng mốc. Tín hiệu gồm chu kỳ theo thứ, mùa trước, payday, ngày lễ địa phương, biến động, tỷ trọng nội bộ cửa hàng, kế hoạch khuyến mãi theo nhiều cấp và mức nhạy khuyến mãi trong lịch sử.
- `tournament_v25.py` so sánh LightGBM, CatBoost, XGBoost, HistGradientBoosting, Extra Trees, Ridge, Tweedie, chuyên gia theo hoạt động và horizon, hurdle, và mô hình tách transactions. Transactions trong nhãn chỉ dùng để huấn luyện phần giao dịch và chuẩn hóa mục tiêu doanh số. Khi dự báo, mô hình giao dịch riêng ước lượng thành phần đó.
- `curve_v25.py` so sánh hồi quy hạng thấp học cùng lúc cả đường dự báo 16 ngày với hồi quy Ridge riêng cho từng horizon.
- `ensemble_v25.py` tăng ngân sách cho mô hình đã qua sàng lọc, thử nhiều cửa sổ và mức trọng số, pruning trial yếu, huấn luyện lại với nhiều seed và khóa cấu hình pha dựa trên OOF. Trọng số không âm và hệ số theo nhóm co về hệ số chung.
- `residual_v25.py` thử Ridge, hai cơ chế hồi quy cây theo thời gian và mô hình xác suất bán kết hợp mức bán dương. Các lượt hiệu chỉnh dùng OOF v15 từ những cửa sổ đã hoàn thành trước mốc đang dự báo.
- `availability_v25.py` ước lượng xác suất hoạt động theo cửa hàng và ngày, dựa trên chuỗi ngày thiếu khuyến mãi và tín hiệu hoạt động tới ngày chốt. Nhánh này chấm độc lập LightGBM trước và sau nhân xác suất mở cửa trên thang log.

Bốn kỳ chốt 12/06, 28/06, 14/07 và 30/07/2017 được giữ ngoài quá trình chọn cấu hình v25. Các phiên bản trong kho từng báo cáo những kỳ này. Ba kỳ biến động được chấm riêng. Điểm Kaggle dùng nhãn test của Kaggle. Điểm validation dùng nhãn doanh số có sẵn trong tập train.

## Kết quả thực nghiệm

- V25 đạt 0,378379 RMSLE trên bốn kỳ, so với 0,378695 của v15 và 0,378205 của v18 hồi cứu. V25 cải thiện 2/4 kỳ. Khoảng bootstrap 95% cho mức giảm MSE log so với v15 là [−0,000375, +0,001125]. Bản nộp chính vẫn là v15.
- Kỳ sát test nhất giảm từ 0,388763 xuống 0,387400. Kỳ tháng 8/2016 giảm từ 0,377225 xuống 0,373692. Kỳ tháng 12 tăng từ 0,434001 lên 0,435460. Các kết quả này là validation lịch sử.
- Thử 16 cấu hình huấn luyện, dừng sớm 6 lượt Optuna, thử 3 seed của LightGBM và 48 cấu hình pha. Trung bình ba seed thay đổi RMSLE qualification từ 0,412598 xuống 0,411176. Cấu hình tăng ngân sách tốt nhất theo tập sàng lọc đạt 0,422597 khi chấm ở qualification. Nhánh Ridge theo đường dự báo và Ridge riêng cho 16 horizon đều kém tập ứng viên cây ở vòng sàng lọc.
- Hiệu chỉnh Ridge co theo mức hoạt động cải thiện RMSLE phát triển của ensemble từ 0,408283 xuống 0,406695. Trên bốn kỳ cuối, tổng sai số log bình phương của nhóm doanh số dương giảm 102,32 và của nhóm doanh số bằng 0 tăng 75,01. LINGERIE chiếm 8,00% sai số của v25, GROCERY II 7,29% và CELEBRATION 6,00%. Nhóm thiếu khuyến mãi chiếm 75,20% tổng sai số của v25.
- Khi áp dụng riêng cho LightGBM, mô hình xác suất hoạt động giảm RMSLE kỳ tháng 8/2016 từ 0,694543 xuống 0,390966. Tại kỳ chốt 30/07/2017, mô hình dự báo sai hai ngày-cửa hàng đóng và làm RMSLE tăng từ 0,424698 lên 0,447640. Kết quả này được ghi riêng, sau khi cấu hình xuất CSV đã khóa.
- Dự báo v15 tái tạo từ checkpoint cũ có chênh lệch tuyệt đối lớn nhất 5×10⁻⁹ đơn vị sales so với CSV gốc. File nghiên cứu v25 có 28.512 ID hợp lệ và khác 21 CSV lịch sử. So với v15, toàn bộ ID đổi giá trị ở ngưỡng 10⁻⁸, MAE giữa hai dự báo là 5,889432 và tương quan Pearson là 0,9998727.
- Điểm Kaggle tốt nhất ghi trong dự án là 0,39616 của v15. Lịch sử cũng ghi 0,39663 cho v17. API Kaggle yêu cầu xác thực để xác minh lịch sử tài khoản. Chưa có điểm Kaggle cho v25.

## Đầu ra tại máy

- `models/v25_experiments/datasets/` và `fits/` chứa các ma trận train theo ngày chốt, độ dài cửa sổ và ngân sách, cùng các estimator và dự báo.
- `screening.json`, `qualification.json`, `advanced.json`, `trajectory_screen.json` và `locked_selection.json` lưu xếp hạng, siêu tham số và điểm từng kỳ.
- `evaluation.json` lưu RMSLE, khoảng bootstrap theo kỳ và cửa hàng, tiêu chí chọn bản nộp và đóng góp sai số theo ngành hàng, cửa hàng, cluster, horizon, mức bán, khuyến mãi, số 0 và độ biến động.
- `experiment_registry.json` chứa danh sách các lượt huấn luyện và checkpoint. `submission_manifest.json` ghi ID, hash và khoảng cách dự báo so với các bản cũ. `verification.json` ghi kết quả tái tạo.
- `models/v25_experiments/submission_best.csv` được ghi khi v25 đạt các điều kiện kiểm định. Các lần chưa đạt ghi `submission_v25_research.csv`. Bản v15 đã lưu ở thư mục gốc nằm ngoài đích xuất.
- `reports/store-sales-v25.canvas.tsx` trình bày xếp hạng, RMSLE và các ngành hàng gây sai số lớn.

## Nguồn phương pháp

- Cách lấy đặc trưng theo nhiều độ dài cửa sổ và huấn luyện nhiều horizon trong bài Favorita cấp sản phẩm. [Bài viết của đội hạng nhất Favorita](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/writeups/w-1st-place-solution)
- Bằng chứng thực nghiệm cho mô hình gộp, mô hình trực tiếp và ensemble ở nhiều cấp trong dữ liệu bán lẻ. [Bài báo M5 Accuracy](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf)
- Khuôn khổ so sánh tín hiệu tổng hợp và dự báo cấp thấp. [Bài báo về đối soát dự báo phân cấp](https://robjhyndman.com/publications/mint/)
