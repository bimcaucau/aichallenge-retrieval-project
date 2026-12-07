# OpenCubee2 UI

> A high-speed video retrieval cockpit for AIC-style frame hunting, temporal search, and team submissions.

![OpenCubee2 workbench](public/readme/image.png)

OpenCubee2 is a React + Vite + Tailwind command center designed for lightning-fast video search during competitions. It features hybrid queries (text, image, OCR, ASR), temporal stages, WebSocket teamwork syncing, and AI-assisted query enhancement.

---

## 🏆 Cẩm nang Setup Dành Cho Team Thi Đấu (Local + Server AI)

Để đảm bảo tốc độ tải ảnh cực nhanh và không bị sập mạng LAN trong quá trình thi đấu, các thành viên trong team sẽ chạy Web (UI) và lưu trữ Ảnh (Keyframes) trên máy cá nhân, nhưng AI và dữ liệu chat Teamwork sẽ xử lý tập trung trên Server.

Dưới đây là 3 bước cực kỳ đơn giản (Sử dụng Docker Nginx để tối ưu 100% hiệu suất):

### Bước 1: Clone Code & Chuẩn Bị Ảnh (Keyframes)
1. Mở Terminal, clone toàn bộ code `opencubee2-ui` về máy cá nhân của bạn.
2. Copy toàn bộ ảnh Keyframes (các file `.webp`) của ban tổ chức vào đúng thư mục này:
   👉 `opencubee2-ui/public/keyframes/`
   *(Lưu ý: Không tạo thêm thư mục con, cứ ném thẳng tất cả ảnh vào đây)*

### Bước 2: Tạo đường hầm kết nối tới Server (SSH Tunnel)
Vì máy chủ AI (GuestNAS) có thể chặn kết nối từ bên ngoài (Tường lửa), bạn cần đào một đường hầm để kết nối an toàn.
Mở 1 Terminal mới trên máy cá nhân và gõ lệnh sau (cứ để nó chạy ngầm, đừng tắt):
```bash
ssh -L 21081:localhost:2108 nguyenmv@192.168.20.156
```

### Bước 3: Cấu hình và Chạy Web bằng Docker
1. Ngay tại thư mục gốc `opencubee2-ui`, tạo một file có tên là **`.env`** với nội dung sau:
   ```env
   # Trỏ API và WebSocket vào đường hầm SSH vừa tạo ở trên
   VITE_BACKEND_BASE_URL=http://localhost:21081
   VITE_VIDEO_BACKEND_BASE_URL=http://localhost:21081
   
   # Load ảnh trực tiếp từ Nginx nội bộ
   VITE_ASSET_BASE_URL=/keyframes
   ```
2. Mở một Terminal khác ở thư mục này, gõ lệnh khởi động Docker:
   ```bash
   docker compose up --build
   ```
3. Xong! Mở trình duyệt Chrome lên và truy cập **`http://localhost:21080`**.

> **💡 Tại sao lại dùng Docker Nginx?** Thư mục `public/keyframes` chứa hàng trăm ngàn tấm ảnh sẽ làm sập NodeJS (Vite) nếu chạy bằng `npm run dev` thông thường. Docker đã được tối ưu để bỏ qua thư mục này lúc build và dùng Volume để Nginx load trực tiếp, giúp web chạy ở tốc độ cao nhất!

---

### ⚡ Cấu Hình Xem Video Trực Tiếp Qua Mạng LAN Switch (Không Tốn Băng Thông Server)

Khi thi đấu, việc xem video từ Server chính qua SSH tunnel sẽ bị lag/chậm do dung lượng video rất lớn. Nếu một thành viên trong team đã tải trọn bộ video về máy cá nhân và tất cả cắm chung vào 1 cục switch:

#### 1. Trên máy bạn có video:
Chạy script stream video siêu tốc (sử dụng Python có sẵn, không cần cài đặt thêm thư viện):
```bash
python scripts/serve_lan_video.py --port 8000 --dir /duong/dan/toi/thu_muc/video
```
*(Script sẽ tự động quét thư mục video 1 lần duy nhất lúc khởi động để lập chỉ mục O(1), tự động bật byte-range seeking giúp tua video mượt mà không bị tải file về máy, và in ra địa chỉ IP LAN của máy đó).*

#### 2. Trên máy của bạn và các thành viên khác:
Thêm các dòng sau vào file `.env` (ở thư mục gốc hoặc `opencubee2-ui/.env`):
```env
LAN_VIDEO_IP=192.168.1.50   # Điền IP máy bạn của bạn được hiển thị ở bước 1
LAN_VIDEO_PORT=8000
LAN_VIDEO_DIR=
```
Hệ thống sẽ tự động nhận diện cấu trúc thư mục (thư mục phẳng hoặc chia theo tiền tố `L01/`, `K01/`) ngay ở lần xem đầu tiên và ghi nhớ cho toàn bộ các video tiếp theo, giúp xem và tua video tức thì với tốc độ mạng switch Gigabit!

---


*(Dành riêng cho Quản trị viên Host)*
## ⚙️ Setup Guide for the Central Server (GuestNAS)

Nếu bạn muốn build bản Production và chạy UI trực tiếp trên Server:
```bash
npm install
npm run build
npx serve -s dist -l 2208
```
Và đảm bảo Backend FastAPI đang chạy (từ thư mục gốc `Opencubee2`):
```bash
conda run --no-capture-output -n env gunicorn -c gunicorn.conf.py backend.main:app
```

---

## 🎮 Power Controls & Shortcuts

| Action | Shortcut / Gesture |
| --- | --- |
| Search from a stage | `Enter` |
| Toggle enhance | `Ctrl + E` |
| Search history back / forward | `Ctrl + Left` / `Ctrl + Right` |
| Browser-style restore | `Alt + Left` / `Alt + Right` |
| Toggle OCR | `Alt + T` |
| Toggle ASR | `Alt + Y` |
| Toggle text/image mode | `Alt + I` |
| Add / remove stage | `Alt + +` / `Alt + -` |
| Reset workspace | `Alt + R` |
| Push hovered frame to team | `Ctrl + Space` |
| Open frame context | `Ctrl` / `Cmd` click |
| Quick image search from frame| `Ctrl` / `Cmd` + `Shift` click |
| Lock a video | `Alt` click |
| Preview video | right click a frame |

---

## 🌊 Search Flow

1. Enter a text query or switch a stage to image mode.
2. Add OCR and ASR constraints when the target moment has visible text or spoken words.
3. Add more stages for temporal search.
4. Toggle cluster or ambiguous mode when the hunt calls for it.
5. Hit Search, inspect frames, open context, preview video, or push candidates to Teamwork.
