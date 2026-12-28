# Phát hiện và phân loại rác thải bằng YOLOv8

[English](README.md)

Đồ án nhóm môn Học Máy (NS), lớp 24NS, Trường Đại học Công nghệ Thông tin và Truyền thông Việt - Hàn (VKU).

## Nhóm thực hiện

- Võ Văn Lộc
- Đoàn Huỳnh Ngọc Nam
- Cao Tấn Phát
- Đỗ Cao Trường Sơn
- Huỳnh Văn Vinh

## Giới thiệu

Hệ thống phát hiện rác thải trong ảnh, video và webcam, khoanh vùng từng vật thể rồi xếp vào nhóm xử lý phù hợp. Mô hình là YOLOv8n, nhận diện 7 lớp:

| Nhóm | Lớp |
| --- | --- |
| Hữu cơ | `banana-peel` (vỏ chuối), `orange-peel` (vỏ cam) |
| Tái chế | `glass` (thủy tinh), `metal` (kim loại), `paper` (giấy), `plastic` (nhựa) |
| Khó tái chế | `styrofoam` (xốp) |

## Cấu trúc

```
├── app.py                  # Ứng dụng web: camera, tải ảnh, chỉnh tham số
├── waste_detector.py       # Bộ suy luận: YOLO + ngưỡng theo lớp, xác minh phóng to, theo vết
├── test_real_time.py       # Nhận diện webcam hoặc video bằng cửa sổ OpenCV
├── test_model.py           # Chạy trên ảnh, đánh giá mô hình
├── train_improved.py       # Huấn luyện lại với ảnh nền tổng hợp và mẫu khó
├── experiments/            # Đo lại đóng góp của từng bước suy luận và độ ổn định
├── waste_detection.ipynb   # Notebook huấn luyện trên Google Colab
├── Huan_luyen_Colab.ipynb  # Chạy train_improved.py trên Colab và so sánh với best.pt
├── best.pt                 # Mô hình mặc định
├── new_improve/            # Mô hình thứ hai, log huấn luyện (runs.zip), trọng số COCO
├── tinh_chinh/             # Mô hình nhóm tinh chỉnh trên Colab, tham số và nhật ký
├── samples/                # 7 ảnh mẫu, mỗi lớp một ảnh
└── dataset.v1i.yolov8/     # Cấu hình bộ dữ liệu (ảnh phải tải riêng)
```

## Cài đặt

Cần Python 3.10 trở lên. Có GPU NVIDIA thì chạy nhanh hơn, không có vẫn dùng được.

```bash
git clone https://github.com/namdhn-24ns/Hoc-May-NS.git
cd Hoc-May-NS
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Linux, macOS
pip install -r requirements.txt
```

## Sử dụng

### Ứng dụng web

```bash
python app.py
```

Mở `http://127.0.0.1:5000`. Ứng dụng có ba tab: camera của máy chạy chương trình, webcam qua trình duyệt và kiểm thử ảnh.

### Nhận diện thời gian thực

```bash
python test_real_time.py                      # webcam 0
python test_real_time.py --source video.mp4   # tệp video
```

Phím tắt: `q` thoát, `r` vùng ROI, `c` CLAHE, `v` xác minh phóng to, `t` làm mượt, `s` lưu mẫu khó, `+`/`-` đổi ngưỡng.

### Chạy trên ảnh và đánh giá

```bash
python test_model.py                          # ảnh mẫu, hoặc tập test nếu đã tải dữ liệu
python test_model.py --image anh.jpg
python test_model.py --evaluate               # Precision, Recall, mAP trên tập test
python experiments/measure_engine.py          # từng bước suy luận, nhận nhầm nền, độ ổn định
python experiments/real_backgrounds.py best.pt tinh_chinh/best.pt   # nhận nhầm trên nền thật
```

Thêm `--no-gui --save-dir ket_qua` để lưu ảnh kết quả thay vì mở cửa sổ. `--evaluate` và các lệnh trong `experiments/` cần có bộ dữ liệu; `measure_engine.py` mất khoảng 8 phút trên CPU hai nhân.

### Huấn luyện lại

```bash
python train_improved.py --base-model best.pt --epochs 15 --lr0 0.0005
```

Script thêm 350 ảnh nền tổng hợp, gộp các mẫu trong `hard_samples/` nếu có, rồi lưu kết quả vào `runs_improved/`. Nên kiểm tra lại nhãn trong `hard_samples/labels/` trước khi gộp, vì các nhãn này do mô hình tự gán.

## Bộ dữ liệu

[dataset-usskc](https://universe.roboflow.com/phan-vn-khi/dataset-usskc/dataset/1) phiên bản 1 trên Roboflow Universe, giấy phép CC BY 4.0. Tải ở định dạng YOLOv8 rồi giải nén vào `dataset.v1i.yolov8/`.

| Tập | Số ảnh | Số vật thể |
| --- | --- | --- |
| Train | 8.169 | 9.864 |
| Valid | 628 | 728 |
| Test | 616 | 683 |

Tập train gồm 2.723 ảnh gốc, mỗi ảnh được tăng cường thành 3 phiên bản.

## Kết quả

Đo trên tập test, Ultralytics 8.4.264, CPU:

| Mô hình | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | --- | --- | --- | --- |
| `best.pt` (20 epoch) | 0,858 | 0,856 | 0,894 | 0,824 |
| `new_improve/best.pt` (40 epoch) | 0,841 | 0,785 | 0,863 | 0,741 |
| `tinh_chinh/best.pt` (tinh chỉnh 15 epoch) | 0,835 | 0,863 | 0,887 | 0,730 |

`tinh_chinh/best.pt` không còn báo nhầm trên ảnh nền tổng hợp (0/350, so với 176/350 của `best.pt`), nhưng không cải thiện trên ảnh nền thật (77/244 so với 57/244) và khoanh vật kém sát hơn. Lần chạy này dùng các tham số trong `tinh_chinh/args.yaml`; `train_improved.py` hiện đã bỏ phép xoay và khởi động bias từ 0.

## Hạn chế

- Mỗi ảnh huấn luyện chỉ chứa một loại rác, nên cảnh có nhiều loại lẫn nhau chưa được kiểm chứng.
- Lớp nhựa có Recall thấp nhất (0,68 trên tập test), dễ nhầm với kim loại và thủy tinh.
- CLAHE và ROI mặc định tắt vì làm giảm độ chính xác trên tập test.

## Giấy phép và nguồn

Dự án phục vụ học tập và nghiên cứu. Bộ dữ liệu theo CC BY 4.0, thư viện Ultralytics theo AGPL-3.0.

`best.pt` và `new_improve/best.pt` là mô hình có sẵn. `tinh_chinh/best.pt` do nhóm tinh chỉnh.
