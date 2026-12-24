# `crates/ai` — AI local cho PhotoCraft (fork)

> Đặt file này tại `crates/ai/README.md` trong fork. Dựa trên PhotoCraft 0.24.3 (`storytold/photocraft`, đọc ngày 2026-12-09).

## 1. Mục tiêu

Thêm 3 lệnh AI chạy local, dùng được từ menu, `photocraft-cli` và MCP (Claude Desktop):

| Lệnh | Việc | Backend |
| --- | --- | --- |
| `ai.generativeFill` | Xóa vật thể, thay nền, vẽ thêm trong vùng chọn | ComfyUI: LaMa (xóa vật thể) hoặc SD 1.5 inpaint (vẽ theo prompt) |
| `ai.upscale` | Tăng độ phân giải 2x, 4x | ComfyUI (Real-ESRGAN) |
| `ai.scoreImage` | Chấm điểm thẩm mỹ 1–10, tự chọn biến thể đẹp nhất | ONNX Runtime (CLIP + MLP), DirectML hoặc CPU |

Không nằm trong phạm vi: panel chat trong app (dùng Claude Desktop), cloud API, bản web/WASM.

### Phần cứng mục tiêu

Laptop Lenovo, Intel Core Ultra với **GPU Intel tích hợp** (mã thiết bị `7D45`), 32 GB RAM dùng chung, Windows 11, **không có GPU NVIDIA**. Hệ quả cho thiết kế:

- ComfyUI chạy trên PyTorch **XPU** (cài thủ công), không dùng CUDA.
- Ưu tiên model nhẹ: **LaMa** cho xóa vật thể (vài giây), **SD 1.5 inpaint** cho vẽ thêm ở 512–768 px, **Real-ESRGAN** cho upscale. Không dùng Flux, SDXL chỉ khi chấp nhận chờ vài phút.
- ONNX Runtime dùng execution provider **DirectML** (chạy trên GPU Intel qua DirectX 12), dự phòng CPU. Không dùng CUDA.
- Timeout mặc định dài hơn (300 giây) vì GPU tích hợp chậm.
- Thiết kế không gắn với phần cứng: đổi sang máy RTX hoặc GPU thuê chỉ cần sửa `ai.toml`.

## 2. Vị trí trong kiến trúc

PhotoCraft kiểm tra phân lớp bằng `cargo xtask layers` (`xtask/src/layers.rs`). Tách làm **2 crate** để giữ đúng quy tắc:

| Crate | Package | Lớp | Phụ thuộc | Vai trò |
| --- | --- | --- | --- | --- |
| `crates/ai` | `photocraft-ai` | L0 độc lập (như `ipp`, `raw`) | Không crate nào trong workspace; `ureq`, `serde_json`, `image`, `ort` | Client ComfyUI, chấm điểm ONNX, chỉ số ảnh. Thuần Rust, không biết gì về document |
| `crates/engine-ai` | `photocraft-engine-ai` | L5 (cạnh `engine-paint`, `engine-vector`) | `photocraft-engine-core`, `photocraft-ai` | Khai báo `CommandSpec`, đọc layer/selection, tạo layer kết quả |

Lý do tách: `ai` test được độc lập (giả lập HTTP), không kéo `ort` vào engine khi tắt feature; `engine-ai` chỉ là lớp keo mỏng.

Đăng ký cả hai trong `xtask/src/layers.rs`. `engine-ai` phải nằm trong chuỗi `engine-core → engine-ai → engine` giống `engine-paint`.

## 3. Cấu trúc thư mục

```text
crates/ai/
  Cargo.toml            # [lints] workspace = true; feature "score" bật ort
  README.md             # file này
  src/
    lib.rs              # pub mod comfy; pub mod score; pub mod config; pub mod error;
    error.rs            # AiError (thiserror), không panic
    config.rs           # AiConfig: endpoint, timeout, đường dẫn workflow/model
    comfy/
      mod.rs            # ComfyClient
      workflow.rs       # nạp JSON, thay placeholder {{IMAGE}} {{MASK}} {{PROMPT}} {{SEED}}
      png.rs            # RGBA <-> PNG, mask grayscale
    score.rs            # AestheticScorer (ONNX), cfg(feature = "score")
  workflows/
    remove_lama_api.json    # xuất từ ComfyUI (Export API), có placeholder
    inpaint_sd15_api.json
    upscale_api.json
  tests/it/main.rs      # 1 binary test (quy ước repo)

crates/engine-ai/
  Cargo.toml
  src/
    lib.rs              # pub fn command_tables(); pub fn register(...)
    install.rs          # TABLES: &[("ai", specs)]
    cmds.rs             # run_generative_fill, run_upscale, run_score
  tests/it/main.rs
```

## 4. Đặc tả lệnh

Quy ước có sẵn: `CommandSpec { id, label, menu, shortcut, params, enabled, run, journal }`, với `run: fn(&mut Session, &Value) -> Result<Value>` (đồng bộ). `params` là mô tả JSON cho người và agent (MCP đọc chuỗi này).

### `ai.generativeFill`

- Menu: `["Edit"]`, nhãn `Generative Fill…`
- `enabled`: có document, layer hiện tại là layer pixel không bị khóa, **có vùng chọn**
- `params`:
  ```text
  {"prompt":string="" (nội dung vẽ vào vùng chọn, tiếng Anh cho kết quả tốt hơn; rỗng = chỉ xóa và lấp theo bối cảnh),
   "engine":"auto|lama|diffusion"="auto" (auto: prompt rỗng → LaMa, có prompt → SD 1.5),
   "negative":string? (mặc định: inpaint_negative trong ai.toml),
   "seed":int? (bỏ trống = ngẫu nhiên; biến thể thứ i dùng seed + i),
   "variants":1..4=1 (chỉ diffusion),
   "expand":0..4096=16 (số px bối cảnh gửi thêm ngoài 64 px có sẵn; vùng được vẽ vẫn đúng bằng vùng chọn)}
   → {"layers":[{"id","seed"?}], "picked": id, "engine"}
  ```
- `engine = lama` không nhận `prompt` và không nhận `variants > 1` (LaMa luôn cho cùng một kết quả): báo lỗi thay vì bỏ qua. Kết quả LaMa không có `seed`.
- Các bước:
  1. Lấy vùng bao của selection, nới thêm `expand` + 64 px bối cảnh, cắt ảnh ở vùng đó.
  2. Đổi cỡ. LaMa: chỉ thu nhỏ khi cạnh dài vượt `max_work_side`. Diffusion: cạnh dài luôn bằng `inpaint_work_side` (vùng nhỏ được phóng lên), hai cạnh làm tròn về bội số của 8. Khi thu nhỏ, ảnh lấy trung bình ô, mask lấy giá trị lớn nhất để không mất nét mảnh.
  3. Gửi PNG RGB và mask trắng đen (chọn từ 50% trở lên = vẽ lại). Các biến thể chạy lần lượt trong cùng một job; hủy giữa chừng thì tài liệu không đổi, nhưng ComfyUI vẫn chạy nốt việc đang làm.
  4. Đưa kết quả về cỡ gốc và chỉ giữ phần trong vùng chọn, độ trong suốt theo độ mềm của vùng chọn. Bước này bắt buộc: SD 1.5 làm đổi tông cả phần ngoài mask.
  5. Một kết quả: một layer mới phía trên layer hiện tại. Nhiều kết quả: group `Generative Fill` gồm `Fill #1 (seed N)`…, chỉ layer đầu hiện. Tất cả là một bước lịch sử.
- Thời gian đo trên máy này (SD 1.5, 20 bước): khoảng 35 giây mỗi biến thể ở 512 px, 100–120 giây ở 768 px; lượt đầu sau khi mở ComfyUI lâu hơn khoảng 35 giây.
- Chưa có: `autoPick` (cần `ai.scoreImage`). `picked` luôn là biến thể đầu.

### `ai.upscale`

- Menu: `["Image"]`, nhãn `AI Upscale…`
- `enabled`: có document có pixel
- `params`:
  ```text
  {"scale":2|4=2,
   "area":"auto|selection|document"="auto" (auto: vùng bao của vùng chọn nếu có, không thì cả ảnh)}
   → {"document": index, "name", "width", "height", "scale", "model"}
  ```
- Model lấy từ config theo `scale`: `upscale_model_2x` hoặc `upscale_model_4x` (không có tham số `model`).
- Gộp mọi layer của vùng đó lên **nền trắng** (RGB 8-bit), gửi ComfyUI, rồi mở kết quả thành **tài liệu mới** `<tên gốc> @2x` (RGB 8-bit, một layer `Background`, chưa lưu). Độ trong suốt không được giữ. Tài liệu gốc không bị sửa. Tài liệu CMYK cho ra tài liệu RGB, màu hiển thị giữ nguyên (lệch ≤ 1). Không có `keepSize`.
- Từ chối **trước khi chạy** khi vùng vượt `upscale_max_megapixels_2x` / `upscale_max_megapixels_4x` (hoặc giới hạn của bộ dựng ảnh), báo số MP và gợi ý chọn vùng nhỏ hơn hoặc dùng `scale` 2.
- Báo lỗi nếu ảnh ComfyUI trả về không đúng kích thước vùng × `scale` (thường do model không phải model 2x/4x tương ứng; thông báo nêu tên model, mức phóng thực tế và mức đã cấu hình).
- Chạy như job nền với `jobs::run`, `lock_document = false` (chỉ đọc tài liệu gốc); hủy job thì không có tài liệu mới. ComfyUI vẫn chạy nốt việc đang làm.

### `ai.scoreImage`

- Không có trong menu (`menu: &[]`), `journal: false` (chỉ đọc)
- `params`: `{"layer": id? (mặc định ảnh gộp)} → {"score": number (1–10), "model": string}`
- Dùng nội bộ bởi `ai.generativeFill` khi `autoPick`.

### (Tùy chọn, sau) `ai.analyzeImage`

Chỉ số không cần AI cho Claude: độ nét (phương sai Laplacian), % cháy sáng/mất chi tiết tối, độ sáng/tương phản, lệch màu, góc chân trời, mức nhiễu. `journal: false`.

## 5. Client ComfyUI

`ureq` đã có trong `Cargo.lock` (dùng bởi phần khác của app), nên chọn `ureq` đồng bộ cho khớp `run` đồng bộ, không cần `tokio`.

```rust
pub struct ComfyClient { base: String, timeout: Duration, client_id: String }

impl ComfyClient {
    pub fn health(&self) -> Result<(), AiError>;                      // GET /system_stats
    fn upload(&self, png: &[u8], name: &str) -> Result<String, AiError>; // POST /upload/image (multipart "image")
    fn queue(&self, workflow: &Value) -> Result<String, AiError>;     // POST /prompt {"prompt", "client_id"} → prompt_id
    fn wait(&self, prompt_id: &str) -> Result<Vec<ImageRef>, AiError>; // poll GET /history/{id} mỗi 500 ms tới timeout
    fn download(&self, r: &ImageRef) -> Result<Vec<u8>, AiError>;     // GET /view?filename&subfolder&type
    fn inpaint(&self, image_png: &[u8], mask_png: &[u8], params: &InpaintParams, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError>; // AiBackend
    fn upscale(&self, image_png: &[u8], model: &str, cancel: &dyn Fn() -> bool) -> Result<Vec<u8>, AiError>; // AiBackend
}
```

### Workflow mẫu

- Dựng trong ComfyUI, bấm **Export (API)**, lưu vào `workflows/`.
- Thay giá trị cần điền bằng placeholder dạng chuỗi: `"{{IMAGE}}"`, `"{{MASK}}"`, `"{{PROMPT}}"`, `"{{NEGATIVE}}"`, `"{{SEED}}"`, `"{{CHECKPOINT}}"`, `"{{UPSCALE_MODEL}}"`. `workflow.rs` duyệt JSON và thay giá trị (seed đổi sang số). Không có `{{SCALE}}`: mức phóng do model quyết định.
- Xóa vật thể (LaMa): cần node pack `comfyui-inpaint-nodes` (GPL-3.0) và file `big-lama.pt` trong `models/inpaint`. Luồng: `LoadImage` + `LoadImageMask` (channel red) → `Load Inpaint Model` → `Inpaint (using Model)` → `SaveImage`. Không có `{{PROMPT}}`, `{{SEED}}`.
- Vẽ thêm (SD 1.5): `LoadImage` + `LoadImageMask` → checkpoint SD 1.5 inpaint → `VAEEncodeForInpaint` → `KSampler` (denoise 1.0) → `VAEDecode` → `PreviewImage`. Ảnh gửi đi có cạnh dài `inpaint_work_side` (512 px).
- Upscale: `LoadImage` + `UpscaleModelLoader` → `ImageUpscaleWithModel` → `PreviewImage`.
- Test bắt buộc: mọi placeholder đều được thay, không còn `{{` trong JSON gửi đi.

## 6. Cấu hình

File `ai.toml` trong thư mục cấu hình của app (cạnh `config.toml`), không viết cứng trong code:

```toml
[comfy]
endpoint = "http://127.0.0.1:8188"
allow_remote = false                 # true mới cho phép endpoint ngoài loopback (GPU thuê)
timeout_secs = 300                   # GPU tích hợp chậm
# Bỏ trống = dùng workflow nhúng sẵn. Đường dẫn tương đối tính theo thư mục chứa ai.toml.
# remove_workflow = "workflows/remove_lama_api.json"
# upscale_workflow = "workflows/upscale_api.json"
# inpaint_workflow = "workflows/inpaint_sd15_api.json"
max_work_side = 768                  # cạnh dài tối đa ảnh gửi đi khi xóa bằng LaMa

# ai.generativeFill với engine diffusion: checkpoint (tên file trong ComfyUI models/checkpoints)
inpaint_checkpoint = "sd-v1-5-inpainting.ckpt"
inpaint_negative = "blurry, lowres, deformed, watermark, text"   # dùng khi lệnh không có "negative"
inpaint_work_side = 512              # cạnh dài ảnh gửi đi (64–2048); 768 chậm hơn khoảng 3 lần

# ai.upscale: model (tên file trong ComfyUI models/upscale_models), thời gian và giới hạn ảnh đầu vào
upscale_model_2x = "RealESRGAN_x2plus.pth"
upscale_model_4x = "RealESRGAN_x4plus.pth"
upscale_timeout_secs = 900           # upscale lâu hơn các lệnh khác
upscale_max_megapixels_2x = 2.0      # ảnh đầu vào tối đa khi scale = 2
upscale_max_megapixels_4x = 1.0      # ảnh đầu vào tối đa khi scale = 4

[score]
enabled = true
model = "C:/AI/models/aesthetic/aesthetic_clip_l14.onnx"
device = "directml"                  # "directml" (GPU Intel qua DirectX 12) | "cpu" | "cuda" (máy NVIDIA)
```

Mỗi biến thể diffusion có thời hạn `timeout_secs` riêng. Trên GPU Intel phải chạy ComfyUI với `--lowvram`: không có cờ này, bước mã hóa prompt làm GPU báo lỗi và ComfyUI ngừng xử lý cho tới khi khởi động lại.

Mặc định chỉ chấp nhận endpoint `127.0.0.1` / `localhost` để giữ local-first và tránh gửi ảnh ra ngoài do cấu hình nhầm. Muốn dùng GPU thuê thì phải bật `allow_remote = true` một cách có chủ ý, và khi đó lệnh trả về thêm cảnh báo `"remote": true`.

## 7. Chấm điểm thẩm mỹ (`score.rs`)

- Model: bộ mã hóa ảnh CLIP ViT-L/14 + đầu MLP (kiểu LAION aesthetic predictor), xuất ONNX thành **một** file (embedding → chuẩn hóa L2 → MLP → điểm). Kiểm tra license model trước khi dùng.
- Tiền xử lý: resize cạnh ngắn 224, center crop 224×224, chuẩn hóa theo mean/std của CLIP, NCHW float32.
- Runtime: crate `ort` với execution provider **DirectML** trên Windows (chạy được trên GPU Intel tích hợp), fallback CPU; `cuda` chỉ là tùy chọn cho máy NVIDIA. Nạp model một lần (lazy, `OnceLock`).
- Bộ nhớ: khoảng 1–2 GB trong RAM dùng chung. Trên máy này, chấm 4 biến thể chỉ tốn vài giây, kể cả chạy CPU.
- Không chạy chấm điểm cùng lúc với một job ComfyUI: GPU tích hợp chỉ có một, chạy song song sẽ làm cả hai chậm đi.
- Giới hạn: điểm phản ánh thẩm mỹ chung, **không** phát hiện vết nối inpaint. Chỉ dùng để xếp hạng, người dùng quyết định cuối.

## 8. Đăng ký lệnh (chỗ cần sửa trong code gốc)

Giữ phần sửa code gốc nhỏ nhất có thể để merge upstream ít xung đột:

1. `Cargo.toml` (workspace): thêm `crates/ai`, `crates/engine-ai` vào dependencies nội bộ; `members` đã dùng `crates/*`.
2. `xtask/src/layers.rs`: khai báo lớp cho `ai` (L0 độc lập) và `engine-ai` (L5), thêm vào chuỗi engine.
3. `crates/engine/src/install.rs`: thêm `photocraft_engine_ai::command_tables()` vào `crate_tables()` và gọi `photocraft_engine_ai::register(&mut install)`.
4. `crates/engine/src/install/command_ids.txt`: thêm `ai.generativeFill` sau `edit.contentAwareFill`, `ai.upscale` và `ai.scoreImage` ở vị trí hợp lý trong nhóm Image.
5. `crates/ui-egui/src/menu_catalog.rs`: thêm mục menu cho `ai.generativeFill` (Edit) và `ai.upscale` (Image) để menu "sống".
6. `crates/ui-egui/src/menus/parity.rs`: cập nhật dấu headless nếu `cargo xtask parity` yêu cầu (không tự ghi `yes`).
7. Bản web: bọc `engine-ai` sau feature `ai` (mặc định bật cho desktop, tắt cho `photocraft-web`) vì WASM không gọi được HTTP đồng bộ hay ONNX CUDA.

## 9. Lỗi và giới hạn

- Mọi lỗi trả `Err` có thông điệp dễ hiểu cho agent, không `panic` (quy tắc repo):
  - ComfyUI không chạy → "Không kết nối được ComfyUI ở http://127.0.0.1:8188. Hãy mở Comfy Desktop."
  - Thiếu vùng chọn, vượt giới hạn megapixel, timeout, workflow thiếu placeholder, model ONNX không có.
- Không dùng `unsafe` (workspace đặt `unsafe_code = "forbid"`).
- `run` đồng bộ: trong app desktop, một lần inpaint 5–30 giây sẽ chặn luồng gọi. Bản đầu chấp nhận (chủ yếu dùng qua MCP). Xem mục 12.

## 10. Kiểm thử

| Test | Ở đâu | Cách làm |
| --- | --- | --- |
| Thay placeholder workflow | `crates/ai` | JSON mẫu, kiểm tra không còn `{{`, seed là số |
| Luồng ComfyClient | `crates/ai` | Server HTTP giả trên 127.0.0.1 (trả prompt_id, history, ảnh PNG cố định) |
| Tiền xử lý điểm | `crates/ai` | Ảnh 1×1, 4000×3000; kích thước tensor đúng 1×3×224×224 |
| Generative fill ghép đúng chỗ | `crates/engine-ai` | Session test, mock client trả ảnh màu đỏ, kiểm tra chỉ vùng mask đổi màu, có đúng N layer, undo một lần là sạch |
| Upscale tạo tài liệu mới | `crates/engine-ai` | Kích thước = gốc × scale; vượt giới hạn megapixel bị từ chối |
| Lệnh có trong registry | `crates/engine` | `photocraft_engine::find("ai.generativeFill").is_some()` |

Lệnh kiểm tra theo `AGENTS.md`:

```powershell
cargo test -p photocraft-ai
cargo test -p photocraft-engine-ai
cargo clippy -p photocraft-ai -p photocraft-engine-ai --all-targets -- -D warnings
cargo xtask layers
```

Để `engine-ai` test được mà không cần ComfyUI thật: định nghĩa trait `AiBackend` trong `crates/ai` (inpaint, upscale, score), `cmds.rs` nhận backend qua session slot hoặc một `OnceLock<Box<dyn AiBackend>>`, test cài backend giả.

## 11. Thứ tự làm

- [ ] Dựng `crates/ai` rỗng, đăng ký layers, `cargo xtask layers` xanh
- [ ] `config.rs` + `ComfyClient::health`
- [ ] `workflow.rs` + test placeholder
- [ ] Cài ComfyUI với PyTorch XPU, `torch.xpu.is_available()` in `True`, chạy tay workflow LaMa
- [ ] `ComfyClient::inpaint` + test server giả
- [ ] `crates/engine-ai` + `ai.generativeFill` với `engine = lama` (xóa vật thể) + đăng ký install/command_ids/menu
- [ ] Thêm `engine = diffusion` (SD 1.5) cho thay nền / vẽ thêm
- [ ] Thử qua `photocraft-cli run ... --cmd ai.generativeFill` và qua Claude Desktop
- [ ] Nhiều biến thể + group layer
- [ ] `ComfyClient::upscale` + `ai.upscale` (tái sử dụng client)
- [ ] `score.rs` (ONNX) + `ai.scoreImage`
- [ ] `autoPick` trong `ai.generativeFill`
- [ ] Cập nhật mục "Lệnh AI" trong hướng dẫn Project "Sửa ảnh"

## 12. Câu hỏi mở

- **Chạy nền:** MCP của PhotoCraft có cơ chế job/progress (`crates/automation/src/server/progress.rs`, tool `jobs_list`). Cần đọc xem command dài có thể chạy như job không, để không chặn UI và để Claude thấy tiến trình.
- **Dependency mới:** `AGENTS.md` yêu cầu license của dependency mới phải có trong danh sách chuẩn của dự án. Fork cá nhân thì không bắt buộc, nhưng nếu gửi PR lên upstream thì `ort`/ONNX Runtime cần được duyệt.
- **Selection → mask:** xác định API lấy mask từ `doc.selection` (đã thấy `content_bounds()` trong `edit_cmds.rs`) và cách đọc giá trị mask theo pixel.
- **Tạo layer từ pixel:** tìm hàm tạo layer mới từ buffer RGBA mà `edit.contentAwareFill` hoặc `layer.new.layerViaCopy` đang dùng để tái sử dụng, kể cả ghi lịch sử.
- **Upstream:** nhóm PhotoCraft xếp AI vào khoảng trống G15 và đang chờ quyết định về license model, local hay remote. Mở issue trước khi gửi PR.