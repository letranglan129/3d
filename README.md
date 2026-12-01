# Hunyuan3D-2mini-Turbo trên Google Colab

Notebook lấy mã tích hợp từ GitHub. Khi cài đặt, bản GitHub lấy mã nguồn, asset và giấy phép từ bản Tencent đã ghim trên Hugging Face, rồi áp dụng bản vá tương thích Colab. [Hunyuan3D-2mini-Turbo của Tencent](https://huggingface.co/spaces/tencent/Hunyuan3D-2mini-Turbo)

## Chạy từ ảnh đến GLB

1. Mở [notebook trên Google Colab](https://colab.research.google.com/github/letranglan129/3d/blob/main/Hunyuan3D-2mini-Turbo.ipynb). Trong **Runtime → Change runtime type**, chọn **GPU**.
2. Chạy các ô từ trên xuống. Ô đầu clone repo vào `/content/hunyuan3d-github` hoặc cập nhật bằng `git pull --ff-only` nếu đã clone. Notebook mặc định dùng ảnh mẫu và tạo `outputs/mesh.glb`. Đặt `UPLOAD_IMAGE = True` để tải ảnh lên hoặc điền `IMAGE_PATH` để dùng ảnh có sẵn.
3. Chạy ô tải tệp GLB về máy. Để giữ kết quả sau khi Colab ngắt phiên, trỏ `OUTPUT_DIR` tới một thư mục trên Drive đã gắn.

Nếu đã có `colab.zip`, đặt `SOURCE_MODE = "zip"` trong ô đầu. Notebook sẽ lấy tệp từ `MyDrive/colab.zip` theo mặc định hoặc cho tải tệp trực tiếp khi `UPLOAD_ZIP = True`.

Lần chạy đầu cần Internet để cài gói Python và tải model vào `.model-cache/`. Hai checkpoint FP16 cho hình khối có tổng dung lượng khoảng 4,2 GB. Công đoạn tách nền tải thêm U²-Net khi dùng lần đầu. [Checkpoint tạo hình của Tencent](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/main/hunyuan3d-dit-v2-mini-turbo) · [Checkpoint VAE Turbo](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/main/hunyuan3d-vae-v2-mini-turbo)

Trình cài đặt dùng Python 3.12 hoặc 3.13 và PyTorch CUDA có sẵn trong phiên GPU. Nếu phiên mặc định dùng Python khác, chọn một phiên bản runtime phù hợp trong hộp thoại đổi runtime. [Các phiên bản runtime của Colab](https://research.google.com/colaboratory/runtime-version-faq.html)

Nếu ô cài đặt báo lỗi, xem tên bước và thông báo phía trên trong output. Notebook lưu toàn bộ log tại `/content/hunyuan3d-github/.setup-colab.log` khi chạy từ GitHub.

## Tùy chọn

- **Texture** — đặt `ENABLE_TEXTURE = True` trong ô cài đặt rồi chạy lại ô đó. Colab biên dịch rasterizer bằng `nvcc` tương thích với CUDA của PyTorch. Lần đầu tạo texture sẽ tải thêm model Paint và Delight. [Model Paint và Delight](https://huggingface.co/tencent/Hunyuan3D-2)
- **Text-to-3D** — điền `PROMPT` trong ô tạo mesh, hoặc đặt `ENABLE_TEXT_TO_3D = True` trong ô Gradio. Chế độ này tải thêm HunyuanDiT và cần nhiều RAM, VRAM và dung lượng ổ đĩa hơn. [Model HunyuanDiT](https://huggingface.co/Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled)
- **Gradio** — đặt `START_GRADIO = True` trong ô cuối. Ô này hiện tiến trình khởi động rồi nhúng giao diện xem trước 3D và xuất GLB, OBJ, PLY hoặc STL ngay trong notebook. Trên Colab miễn phí, Google có thể kết thúc phiên khi dùng Web UI cho tác vụ tạo nội dung. Bạn có thể tạo GLB trực tiếp bằng các ô trước đó. [FAQ của Google Colab](https://research.google.com/colaboratory/faq.html)

Nếu cài rasterizer thất bại, bạn vẫn có thể đặt `ENABLE_TEXTURE = False` và tạo hình bằng các thư viện đã cài. Nếu GPU hết bộ nhớ, thử giảm `RESOLUTION` xuống `196` hoặc chọn GPU có VRAM lớn hơn.

## Chạy bằng dòng lệnh trong Colab

```bash
git clone --depth 1 https://github.com/letranglan129/3d.git /content/hunyuan3d-github
cd /content/hunyuan3d-github
python setup_colab.py
.venv/bin/python infer.py --image assets/example_images/example_000.png --output outputs/mesh.glb
.venv/bin/python gradio_app.py --host 127.0.0.1 --disable_tex
```

Xem `LICENSE` và `NOTICE` được tải cùng mã nguồn Tencent trong bước cài đặt.
