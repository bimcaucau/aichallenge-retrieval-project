# FG-CLIP 2 — index + Qdrant (pad)

Ghi chú để lần sau mở ra chạy. Không đụng repo người khác, không pip lên host.

## Ý tưởng (ngắn)

- **Worker search** (`host_fgclip2.py`, port 2005) chỉ embed **câu hỏi** lúc search. Không đọc folder KF.
- **Indexer** embed **ảnh keyframe** → file `.npz` trên đĩa.
- **Import** đẩy `.npz` vào Qdrant collection `fgclip2`.
- Search: worker embed query → Qdrant so cosine với vector KF. Cùng model `qihoo360/fg-clip2-large` rev `4d1d5dc3…`, 1024-d, L2-norm → worker cũ vẫn dùng sau khi import.

Indexer **không** chạy trong shell `opencubee_2` đang mở. Script `docker run` **container mới** từ **cùng image**, GPU gán từng cái (`--gpus device=N`). Package pip nằm ở `storage/fgclip2/pydeps/` trong repo, không vào Python hệ thống.

Chia việc: `crc32(tên_file) % N`. Cùng `N` thì file nào cũng vào đúng worker; resume nhờ `done.txt`.

## Đường dẫn mặc định (job hiện tại)

| Việc | Path |
|---|---|
| Ảnh | `.../results/keyframes/beit3_096_filtered` (~398962 `.webp`) |
| Weight | `Opencubee2/models/fg-clip2-large/` (rev `4d1d5dc3…`, đã có sẵn — không tải lại) |
| Vector ra đĩa | `repo/pad/Opencubee2/storage/fgclip2/outgoing/beit3_096_filtered/worker-XX/` |
| Qdrant đang dùng | collection `fgclip2`, host `127.0.0.1:6333` (data thật từng nằm `Opencubee2/database/qdrant`) |

Tên file: `L21_V001_0001_000000.webp` → payload `frame_name`, `video_id=L21_V001`, `shot_id`, `frame_id`. Backend search đọc đúng các field này.

## Lần này: embed `beit3_096_filtered`

Trong repo pad:

```bash
cd /workingspace_aiclub/WorkingSpace/Personal/nguyenmv/Opencubee2_HCMAI25/repo/pad/Opencubee2
```

**Thứ tự:** `plan` → `setup` (một lần, cài **PyTorch 2.4.1+cu121** vào `pydeps`) → `smoke` (1 ảnh, GPU 0) → `start` → đợi `status` đủ ~398962 → `import`.

Gốc lỗi trước: image Docker có torch **2.1**, FG-CLIP 2 + transformers 4.57 cần torch **≥2.2**. Không vá runtime. `setup` cài torch/torchvision vào `pydeps`; `PYTHONPATH` để `pydeps` trước site-packages. **Không** đụng `opencubee_2` live / conda search. `setup` xóa rồi cài lại `pydeps` — chỉ chạy khi cần.

1. `nvidia-smi` — chỉ lấy GPU **trống**. Server chung: đừng `GPU_IDS=0,1,2,3` nếu 2/3 đang có người.
2. `plan` (N = số worker, trùng số id trong `GPU_IDS`):

```bash
NUM_WORKERS=5 GPU_IDS=0,0,0,1,1 src/scripts/fgclip2/run_embed.sh plan
```

`total` ~398962. `GPU_IDS=0,0,0,1,1` = 3 worker GPU 0 + 2 worker GPU 1 (cùng card dễ OOM). Một worker / GPU thì ví dụ `NUM_WORKERS=2 GPU_IDS=0,1`.

3. `setup` — cài numpy + **torch 2.4.1+cu121** + torchvision + transformers vào `pydeps` (container tạm, tự xóa). Phải chạy **một lần** sau khi đổi cách này:

```bash
src/scripts/fgclip2/run_embed.sh setup
```

File thuộc root — đừng `rm` `pydeps` trên host. Weight đã có thì không tải.

Rồi kiểm tra **một ảnh** trên GPU trống (mặc định 0):

```bash
GPU_IDS=0 src/scripts/fgclip2/run_embed.sh smoke
```

Phải in `torch 2.4.1+cu121` và `ok shape (1024,)`. Fail thì đừng `start`.

4. Embed (GPU **trống**; 3 worker / 1 card dễ OOM):

```bash
NUM_WORKERS=5 GPU_IDS=0,0,0,1,1 src/scripts/fgclip2/run_embed.sh start
```

`start` in `status` rồi trả prompt. **Không** ghép `docker logs -f` vào cùng lệnh. Xem log:

```bash
docker logs -f fgclip2-embed-beit3_096_filtered-w00
```

Ổn: `embedded=… rate=…`. Crash: `stop`, **đừng** `import`.

Thêm GPU giữa chừng: **bắt buộc** `stop` rồi `start` với `NUM_WORKERS` mới (cùng N trên mọi worker). Đọc mọi `done.txt` nên không embed lại ảnh đã xong. Job hiện tại: GPU 0 đang chạy; GPU 4 trống (~1.8 GB); GPU 1 có llama-server — đừng chiếm.

```bash
src/scripts/fgclip2/run_embed.sh stop
NUM_WORKERS=2 GPU_IDS=0,4 src/scripts/fgclip2/run_embed.sh start
```

Theo dõi / dọn container (giữ `.npz`):

```bash
src/scripts/fgclip2/run_embed.sh status
src/scripts/fgclip2/run_embed.sh stop
```

Chết giữa chừng: `start` lại cùng `NUM_WORKERS` + `GPU_IDS` — resume `done.txt`.

5. `import` **chỉ khi** `status`: tổng `done` ≈ 398962. Worker search không cần restart.

**Thay corpus `fgclip2` cũ (~303k)** — xóa collection rồi nạp bản filtered:

```bash
RECREATE=1 src/scripts/fgclip2/run_embed.sh import
```

**Giữ collection cũ**, nạp sang tên mới rồi sửa `backend/core/config.py` `collection`:

```bash
COLLECTION=fgclip2_filtered src/scripts/fgclip2/run_embed.sh import
```

`import` dùng `--network host` để thấy Qdrant `127.0.0.1:6333`. Point id = uuid5(tên file): import lại cùng file thì ghi đè, không nhân đôi.

## Lần sau: folder KF khác

Không sửa code. `JOB` + `IMAGE_DIR`. GPU: `nvidia-smi`, đừng chiếm card người khác. **Bỏ `setup`** nếu `pydeps` đã có `torch` 2.4.x + transformers 4.5x:

```bash
export JOB=ten_job_moi
export IMAGE_DIR=/workingspace_aiclub/WorkingSpace/Personal/nguyenmv/Opencubee2_HCMAI25/results/keyframes/$JOB
NUM_WORKERS=2 GPU_IDS=0,1 src/scripts/fgclip2/run_embed.sh plan
NUM_WORKERS=2 GPU_IDS=0,1 src/scripts/fgclip2/run_embed.sh start
# đợi status đủ, rồi:
COLLECTION=fgclip2 RECREATE=1 src/scripts/fgclip2/run_embed.sh import
```

Output: `storage/fgclip2/outgoing/$JOB/`. `JOB` khác nhau thì container tên khác (`fgclip2-embed-$JOB-w00`), không đè job đang chạy.

Ảnh phải phẳng, đuôi webp/jpg/png, tên `Lxx_Vxxx_shot_frame.ext`.

## File trong `src/scripts/fgclip2/`

| File | Việc |
|---|---|
| `run_embed.sh` | `plan` `setup` `smoke` `start` `status` `stop` `import` |
| `smoke_fgclip2.py` | Embed 1 ảnh (kiểm tra stack) |
| `index_fgclip2.py` | Embed 1 shard GPU |
| `download_model.py` | Tải weight vào repo |
| `import_qdrant.py` | Đọc `.npz` → Qdrant |
| `RUN.md` | File này |

Embedder: `src/host_model/fgclip2_runtime.py` (cùng class với worker search).

## Không làm

- Không `ls` hàng trăm nghìn file KF.
- Không `setup_database.sh` lúc import (script đó **xóa** Qdrant layerbase).
- Không pip/conda trên host.
- Không sửa container `opencubee_2` đang `exec`.
