# Video Overlayers Runtime Engine

A real-time video overlay engine that renders syntax-highlighted source-code fragments over video frames. The `native_d3d11_bridge` branch contains a GPU-resident NVDEC → CUDA compositor → native Direct3D 11 preview path designed to avoid copying decoded video frames back to system RAM.

> **Branch scope:** This document describes only the `native_d3d11_bridge` branch. It does not assume that files or features from other branches are present.

## Contents

- [English](#english)
- [Українська](#українська)
- [Русский](#русский)

---

# English

## 1. Project overview

The project is a Python video-processing pipeline for displaying animated, syntax-highlighted code overlays on top of video. It supports local video files and camera input, creates transparent code images from source-code text, composites them into video frames, and displays a live preview.

The primary high-performance file-input path is:

```text
Video file
   │
   ▼
PyNvVideoCodec / NVIDIA NVDEC
   │  NV12 frame remains in CUDA device memory
   ▼
Numba CUDA sparse alpha compositor
   │  modifies Y and UV planes on the GPU
   ▼
Native CUDA ↔ Direct3D 11 bridge
   │  device-to-device copies into registered D3D11 textures
   ▼
D3D11 pixel shader (NV12 / YUV → RGB)
   │
   ▼
Native Win32 preview window
```

The CPU still performs orchestration, file and metadata I/O, source-code loading, syntax highlighting and text rasterization, window/event coordination, and compatibility input paths. The native preview path avoids a full-frame CUDA-to-host readback; it does not mean that the entire application runs on the GPU.

## 2. Current implementation

### 2.1 Code overlay generation

`OverlayersStorage` reads source snippets from:

- `data/test/code_written/C.allcodestringsdump`
- `data/test/code_written/python.allcodestringsdump`
- `data/test/code_written/csharp.allcodestringsdump`

It selects random chunks, highlights them with Pygments, and rasterizes transparent RGBA images using Pillow. Supported style presets are selected from the list in the Python source. The generated overlays are converted to BGRA arrays for OpenCV/NumPy processing.

The current startup code initializes a storage of 12 overlays with font sizes in the range 12–16. The command-line `--overlayers` setting controls how many overlays are active in a rotation, not the number of source files.

### 2.2 Sparse overlay representation

The compositor does not need to process every pixel in a transparent code-image rectangle. `OverlayParams` stores only non-transparent pixel coordinates and alpha values, together with precomputed color data:

- active luma pixel coordinates (`active_x`, `active_y`);
- alpha values and premultiplied luma values;
- compact chroma-block coordinates for the four possible even/odd overlay-origin parities;
- precomputed alpha, Cb, and Cr accumulations for each NV12 2×2 chroma block.

This preprocessing is performed when an overlay is generated, not on every video frame. It reduces repeated per-frame work and keeps the overlay metadata reusable.

### 2.3 NV12 compositing

The main GPU compositor is `_CudaNV12Compositor`. It caches each overlay's metadata on the GPU and launches a fused Numba CUDA kernel for each active layer. The kernel updates:

- the full-resolution Y (luma) plane, one active overlay pixel at a time;
- the subsampled interleaved UV (chroma) plane, one occupied 2×2 chroma sample at a time.

The four parity-specific chroma maps account for overlays whose X/Y origins are odd or even. Kernel launches for successive overlays are ordered on the compositor stream, preserving layer compositing order where overlays overlap.

For a CUDA-resident NVDEC frame, `apply_device()` operates directly on the decoder's device planes. Its upload and readback counters are zero. The compositor synchronizes the producer before reading the decoded surface and synchronizes its own stream before handing the frame to preview.

A host NV12 compatibility path (`apply_host()`) also exists. It uploads host planes to CUDA, composites them, and downloads them again; this path is not zero-copy.

### 2.4 Native CUDA–D3D11 preview bridge

The native bridge is implemented in:

- `src/code_overlayer_d3d11_cuda_preview/co_d3d11_cuda_preview.c`
- `src/code_overlayer_d3d11_cuda_preview/CMakeLists.txt`
- `src/code_overlayer_d3d11_cuda_preview/build_windows.bat`

It builds the `co_d3d11_cuda_preview.dll` library. Python loads that DLL through `ctypes.WinDLL` in `_D3D11CudaPreview`.

The native library:

1. Loads `nvcuda.dll` and resolves the required CUDA Driver API functions dynamically. The bridge does not require CUDA Toolkit headers or CUDA import libraries to build.
2. Requires a current CUDA context on the preview worker thread.
3. Identifies the DXGI adapter corresponding to the active Numba CUDA device. It fails rather than silently choosing another GPU.
4. Creates a Win32 window, a D3D11 device/swap chain, an R8 luma texture, and an R8G8 interleaved chroma texture.
5. Registers both D3D11 textures as CUDA graphics resources.
6. For each frame, maps the textures into CUDA, copies the supplied CUDA Y and UV planes into the mapped arrays with `cuMemcpy2D`, and unmaps the resources.
7. Draws a full-screen triangle. The pixel shader samples Y and UV and converts them to RGB.
8. Presents the swap chain.

The native path transfers pixels between GPU allocations; it does not download the video frame to a NumPy host array and does not upload an SDL texture. The bridge uses synchronous `cuMemcpy2D` calls today, prioritizing correctness over asynchronous overlap.

The Python wrapper passes device pointers and row pitches from the CUDA Array Interface. The decoder frame wrapper and exported plane views are kept alive while the frame is being consumed.

**Important preview behavior:**

- Native D3D11 preview is used for CUDA-resident NV12 frames from PyNvVideoCodec.
- `preview_scale` sets the initial preview window size. The native bridge still transfers full-resolution NV12 planes; scaling is performed by the D3D11 viewport/sampler.
- The D3D11 path expects full-resolution NV12 planes and compatible even dimensions.
- The Numba CUDA context must be current on the preview worker thread. The Python bridge synchronizes CUDA before native initialization/use.
- Runtime validation is required on the target Windows/NVIDIA system.

### 2.5 Preview worker and compatibility paths

`_AsyncPreviewWorker` separates frame processing from display work. Its ready queue has a capacity of one: when the preview falls behind, stale frames may be dropped so that the window shows a recent frame rather than building up latency.

The code also contains alternative display/input paths:

| Path | Input / output behavior |
|---|---|
| PyNvVideoCodec + CUDA + native D3D11 | Preferred GPU-resident file path; no video-frame host readback for presentation |
| FFmpeg NVDEC + host NV12 | Explicit compatibility path; FFmpeg uses `hwdownload`, then host buffers are uploaded to CUDA for compositing |
| OpenCV camera input | Camera frames arrive in host memory; this is not a zero-copy NVDEC path |
| SDL2 YUV / IYUV and BGR display | Compatibility/display paths used where the native CUDA–D3D11 path is not applicable |

The `ffmpeg_host` backend is useful for compatibility and comparison, but it should not be described as the zero-host-copy path.

### 2.6 Metrics and execution modes

`VideoEngine` tracks frame count and elapsed time and reports stage averages for input, compositing, and preview submission. CUDA compositor details include upload, kernel, and readback time. These CUDA sub-stage values are included inside the composite stage and are not additional independent stages.

The Python entry point supports these internal modes:

- `debug`: deterministic random seed and stage metrics;
- `metrics`: stage metrics with a different overlay-rotation interval;
- `simple`: regular processing loop;
- `decode`: decode and preview without overlay compositing.

The current command-line entry point invokes the debug mode for its selected input.

## 3. Repository layout (this branch)

```text
.
├── README.md
├── data/
│   └── test/
│       ├── code_written/
│       │   ├── C.allcodestringsdump
│       │   ├── csharp.allcodestringsdump
│       │   └── python.allcodestringsdump
│       └── videos/
│           └── your_test_videos_here
└── src/
    ├── code_overlayer_cuda_d3d11_preview.py
    ├── code_overlayer_cuda_gpu_pipeline.py
    ├── cuda_test.py
    ├── debug_utils.py
    ├── install_cuda.bat
    ├── install_py_packets.bat
    └── code_overlayer_d3d11_cuda_preview/
        ├── CMakeLists.txt
        ├── README.md
        ├── build_windows.bat
        └── co_d3d11_cuda_preview.c
```

The preview script imports `debug_utils.py` from the same `src` directory. The native DLL is built in the native bridge folder; the Python loader searches several locations, including that folder.

## 4. Requirements

### Hardware and operating system

For the intended native path:

- Windows 10/11, 64-bit.
- NVIDIA GPU with a supported NVDEC video-decoding capability.
- NVIDIA display driver with CUDA Driver API support (`nvcuda.dll`).
- The NVIDIA GPU selected by Numba CUDA must correspond to the DXGI adapter used by D3D11.

A CUDA-capable GPU and driver are required for the CUDA compositor. The native D3D11 bridge is Windows-only.

### Build tools for the native DLL

- Visual Studio Build Tools / MSVC x64 C compiler.
- Windows SDK with Direct3D 11 and DXGI headers/libraries.
- CMake 3.20 or newer if using the CMake build instructions below.

The C source resolves CUDA Driver API symbols at runtime, so the CUDA Toolkit is not required to compile the bridge itself. The NVIDIA driver is still required at runtime.

### Python packages and external tools

The install script in this branch installs:

- `numpy`
- `opencv-python`
- `cv2-enumerate-cameras`
- `Pygments`
- `Pillow`
- `pygame-ce`
- `numba-cuda[cu12]`

The preferred decoder additionally requires **PyNvVideoCodec**, which is not installed by `install_py_packets.bat`:

```powershell
python -m pip install -U PyNvVideoCodec
```

The script calls `ffprobe` to read video dimensions, including on the PyNvVideoCodec path. Install FFmpeg (including `ffprobe`) and make sure both commands are available on `PATH`. The `ffmpeg_host` compatibility backend also requires the FFmpeg executable.

There is no dependency lockfile or `requirements.txt` in this branch. The install batch file is a convenience script, not a reproducible pinned environment specification.

## 5. Setup

Open PowerShell in the repository root.

### 5.1 Clone the required branch

```powershell
git clone --branch native_d3d11_bridge --single-branch https://github.com/kawaiigamer/video-overlayers-runtime-engine.git
cd video-overlayers-runtime-engine
```

If the repository is already cloned:

```powershell
git switch native_d3d11_bridge
git pull
```

### 5.2 Create and activate a virtual environment

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If PowerShell blocks activation, use the Python executable directly as `.venv\Scripts\python.exe` or adjust the local execution policy according to your environment's security requirements.

### 5.3 Install Python dependencies

From the repository root:

```powershell
python -m pip install numpy opencv-python cv2-enumerate-cameras Pygments Pillow pygame-ce
python -m pip install -U "numba-cuda[cu12]"
python -m pip install -U PyNvVideoCodec
```

The branch's `src/install_py_packets.bat` can also be used, but run it only after activating the intended virtual environment. It force-reinstalls NumPy in a version range and does not install PyNvVideoCodec.

### 5.4 Install and verify FFmpeg

Check that both commands are discoverable:

```powershell
ffmpeg -version
ffprobe -version
```

### 5.5 Verify the NVIDIA driver and CUDA

```powershell
nvidia-smi
python -c "from numba import cuda; print('CUDA available:', cuda.is_available()); cuda.detect()"
python src/cuda_test.py
```

The CUDA test prints the Python/Numba/numba-cuda versions, selected GPU and compute capability, then runs a small CUDA kernel. Continue only when CUDA is detected and the kernel test succeeds.

## 6. Build the native D3D11 bridge

The preferred reproducible route is CMake from the repository root:

```powershell
cmake -S src/code_overlayer_d3d11_cuda_preview -B build/d3d11-preview -A x64
cmake --build build/d3d11-preview --config Release
```

The CMake target writes `co_d3d11_cuda_preview.dll` into:

```text
src/code_overlayer_d3d11_cuda_preview/
```

That is one of the locations searched by `_D3D11CudaPreview`.

Alternatively, open an **x64 Native Tools Command Prompt for Visual Studio** and run:

```bat
cd path\to\video-overlayers-runtime-engine\src\code_overlayer_d3d11_cuda_preview
build_windows.bat
```

**Batch-file caveat:** the checked-in `build_windows.bat` contains a machine-specific Visual Studio Build Tools path and a hard-coded copy destination (`W:\PROJECTS\...`). On another machine, that copy step can fail even if compilation succeeded. Prefer the CMake commands above, or edit the batch file's VS setup path and copy destination for your installation. The Python loader only needs the resulting DLL in one of its searched locations.

The native bridge's own README is at [src/code_overlayer_d3d11_cuda_preview/README.md](src/code_overlayer_d3d11_cuda_preview/README.md).

## 7. Add a test video

The repository contains a placeholder in `data/test/videos/`, not a bundled `FHD_60.mp4`, `4K_30.mp4`, or `4K_60.mp4` sample. Put a supported local video in that folder or use an absolute path.

For the NV12 path, video width and height must be even. The file must be decodable by the installed NVIDIA driver / NVDEC and PyNvVideoCodec.

Example:

```text
data/test/videos/sample.mp4
```

## 8. Run the preview

Run commands from the repository root with the virtual environment active.

### 8.1 Run a video through the preferred GPU-resident path

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --no-debug --video data/test/videos/sample.mp4
```

The default decoder is `pynvvideocodec`, and the CUDA compositor is enabled by default. This is the intended route for the NVDEC → CUDA → D3D11 pipeline.

### 8.2 Run the built-in debug benchmark

The script defaults to `--debug`. In this mode it uses the hard-coded path `data/test/videos/4K_60.mp4`, runs the test sequence `--attempts` times, then runs a final preview/measurement pass. Supply that file yourself before using the default command.

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --debug --attempts 5 --stop_at 1920
```

To use a different video, disable the built-in debug sequence with `--no-debug` and pass `--video` as shown above. The debug flag does not automatically redirect the built-in benchmark to the `--video` argument.

### 8.3 Run a camera

First, inspect the camera names as detected by OpenCV/cv2-enumerate-cameras, then pass a matching substring:

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --no-debug --camera "Camera Name"
```

Camera input is captured through OpenCV into host memory. It is a compatibility path, not the GPU-resident NVDEC path.

### 8.4 Use FFmpeg host-buffer compatibility mode

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --no-debug --video data/test/videos/sample.mp4 --decode_backend ffmpeg_host
```

This mode uses FFmpeg with CUDA decode followed by `hwdownload` into host NV12 buffers. It is not zero-host-copy and is not the preferred native D3D11 path.

## 9. Command-line options

| Option | Default | Description |
|---|---:|---|
| `-v, --video` | unset | Path to a local video file (used with `--no-debug`) |
| `-c, --camera` | unset | Camera-name substring (used with `--no-debug`) |
| `-d, --debug / --no-debug` | `--debug` | Run or skip the built-in benchmark sequence |
| `-a, --attempts` | `5` | Number of debug test-sequence repetitions |
| `--overlayers` | `8` | Active overlay count in the debug run |
| `--preview_scale` | `1` | Initial preview-window scale; range is greater than 0 and at most 1 |
| `--preview_every_n` | `1` | Submit every Nth frame to preview |
| `--decode_queue_size` | `8` | Decoder queue/cache sizing parameter; must be at least 1 |
| `--stop_at` | `1920` | Stop after this many rendered frames in the debug run |
| `--decode_backend` | `pynvvideocodec` | `pynvvideocodec` or `ffmpeg_host` |
| `--gpu_id` | `0` | NVIDIA CUDA/NVDEC GPU ordinal |
| `--use_cuda_compositor / --no-use_cuda_compositor` | enabled | Enable/disable CUDA compositor; GPU-resident NVDEC frames require it |

Press **Q** or **Esc** in the native preview window to stop the preview.

## 10. Troubleshooting

| Symptom | Checks |
|---|---|
| `CUDA is unavailable` | Check `nvidia-smi`, driver installation, active virtual environment, and `python src/cuda_test.py`. |
| `No module named PyNvVideoCodec` | Install it with `python -m pip install -U PyNvVideoCodec` in the active environment. |
| `ffprobe` not found | Install FFmpeg and add its `bin` directory to `PATH`. |
| Native bridge DLL not found | Build the DLL and place it in `src/code_overlayer_d3d11_cuda_preview/` or another path listed by the Python loader. |
| `nvcuda.dll` / CUDA Driver API symbol error | Update/check the NVIDIA display driver. The bridge loads the driver library at runtime. |
| No DXGI adapter maps to the active CUDA device | Check `--gpu_id`, Numba's selected device, and which GPU owns the display. The bridge intentionally rejects a mismatched adapter. |
| No current CUDA context on preview thread | Use the supported Numba CUDA initialization path; do not remove the synchronization/context setup in the bridge. |
| NV12 shape/pitch error | Confirm even video dimensions and that the decoder exports NV12 planes in the expected layout. |
| Default run cannot find `4K_60.mp4` | Add that file under `data/test/videos/`, or use `--no-debug --video path\to\video.mp4`. |
| Build batch fails while copying to `W:\PROJECTS\...` | This destination is hard-coded in the batch file; use CMake or update the path. |

For CUDA debugging, the branch's `src/install_cuda.bat` documents `NUMBA_ENABLE_CUDASIM` and `CUDA_LAUNCH_BLOCKING`. The CUDA simulator is useful for some kernel development but does not validate NVDEC, CUDA–D3D11 interop, or actual GPU performance.

## 11. Current limitations and engineering notes

- The native CUDA–D3D11 bridge targets Windows only.
- The preferred GPU-resident decode path depends on PyNvVideoCodec, NVDEC, a working NVIDIA driver, and a compatible CUDA device.
- The native presenter accepts full-resolution NV12 planes; `preview_scale` changes the window dimensions, not the texture transfer dimensions.
- Native texture copies use synchronous `cuMemcpy2D`. A future optimization could use asynchronous copies and explicit stream/interop synchronization.
- The host FFmpeg and camera paths necessarily involve system memory.
- The preview worker uses a one-frame latest-frame queue and may drop frames under load.
- No prebuilt native DLL, sample video, pinned Python dependency file, or automated runtime validation suite is included in this branch.
- Performance depends on the GPU, decoder, driver, video format, overlay count, CPU, and display configuration. The repository does not guarantee a fixed FPS figure.

## 12. Source files

- Main pipeline: [src/code_overlayer_cuda_d3d11_preview.py](src/code_overlayer_cuda_d3d11_preview.py)
- Native bridge implementation: [co_d3d11_cuda_preview.c](src/code_overlayer_d3d11_cuda_preview/co_d3d11_cuda_preview.c)
- Native bridge build: [CMakeLists.txt](src/code_overlayer_d3d11_cuda_preview/CMakeLists.txt)
- Native bridge notes: [bridge README](src/code_overlayer_d3d11_cuda_preview/README.md)
- Python package installer: [install_py_packets.bat](src/install_py_packets.bat)
- CUDA setup/check: [install_cuda.bat](src/install_cuda.bat), [cuda_test.py](src/cuda_test.py)

---

# Українська

## 1. Огляд проєкту

Це конвеєр обробки відео на Python, який накладає на відеокадри анімовані фрагменти вихідного коду з підсвічуванням синтаксису. Проєкт підтримує локальні відеофайли та камери, створює прозорі зображення коду, компонує їх із відео та показує результат у вікні попереднього перегляду.

Основний високопродуктивний шлях для відеофайлів:

```text
Відеофайл
   │
   ▼
PyNvVideoCodec / NVIDIA NVDEC
   │  кадр NV12 залишається в пам'яті CUDA
   ▼
Розріджений CUDA-композитор альфа-каналу
   │  змінює площини Y та UV на GPU
   ▼
Нативний міст CUDA ↔ Direct3D 11
   │  копіювання між ресурсами GPU у зареєстровані текстури D3D11
   ▼
Піксельний шейдер D3D11 (NV12 / YUV → RGB)
   │
   ▼
Нативне вікно попереднього перегляду Win32
```

CPU відповідає за керування конвеєром, файлове введення-виведення та читання метаданих, завантаження фрагментів коду, підсвічування синтаксису й растеризацію тексту, обробку подій вікна та сумісні шляхи введення. Нативний шлях показу не виконує повного копіювання відеокадру з CUDA назад у системну пам'ять. Це не означає, що вся програма працює на GPU.

## 2. Поточна реалізація

### 2.1. Генерація накладень із кодом

`OverlayersStorage` читає фрагменти з файлів:

- `data/test/code_written/C.allcodestringsdump`
- `data/test/code_written/python.allcodestringsdump`
- `data/test/code_written/csharp.allcodestringsdump`

Випадкові фрагменти підсвічуються Pygments і перетворюються Pillow на прозорі RGBA-зображення. Доступні стилі підсвічування визначені в Python-коді. Для обробки OpenCV/NumPy зображення конвертуються в масиви BGRA.

Під час запуску створюється сховище з 12 накладень і розміром шрифту в діапазоні 12–16. Параметр `--overlayers` задає кількість активних шарів у ротації, а не кількість файлів із кодом.

### 2.2. Розріджене представлення накладень

Композитору не потрібно обробляти кожен піксель прямокутника прозорого зображення. `OverlayParams` зберігає лише координати непрозорих/активних пікселів та значення альфа-каналу, а також попередньо обчислені колірні дані:

- координати активних пікселів яскравості (`active_x`, `active_y`);
- значення alpha та premultiplied Y;
- компактні координати блоків кольоровості для чотирьох комбінацій парності X/Y;
- попередньо обчислені суми alpha, Cb і Cr для кожного блока NV12 розміром 2×2.

Ці обчислення виконуються під час створення накладення, а не для кожного відеокадру. Завдяки цьому зменшується повторювана робота на кадр, а метадані накладень можна використовувати повторно.

### 2.3. Композитинг NV12

Основний GPU-композитор — `_CudaNV12Compositor`. Він кешує метадані накладень у пам'яті GPU та запускає об'єднане ядро Numba CUDA для кожного активного шару. Ядро оновлює:

- повнорозмірну площину Y (яскравість), по одному активному пікселю накладення;
- субдискретизовану черговану площину UV (кольоровість), по одному зайнятому зразку 2×2.

Чотири карти парності враховують непарні та парні координати початку накладення. Запуски ядер для послідовних шарів упорядковані в одному CUDA stream, тому порядок альфа-композиції зберігається і в місцях перетину шарів.

Для NVDEC-кадру, який уже перебуває в CUDA-пам'яті, `apply_device()` працює безпосередньо з площинами декодера. Лічильники завантаження та зчитування назад дорівнюють нулю. Перед читанням кадру композитор синхронізує виробника, а перед передаванням кадру до попереднього перегляду — власний stream.

Також є сумісний шлях для NV12 у пам'яті CPU (`apply_host()`). Він завантажує площини на CUDA, виконує композитинг і копіює їх назад. Це не zero-copy шлях.

### 2.4. Нативний міст CUDA–D3D11

Нативний міст реалізовано у файлах:

- `src/code_overlayer_d3d11_cuda_preview/co_d3d11_cuda_preview.c`
- `src/code_overlayer_d3d11_cuda_preview/CMakeLists.txt`
- `src/code_overlayer_d3d11_cuda_preview/build_windows.bat`

Вони створюють бібліотеку `co_d3d11_cuda_preview.dll`. Python завантажує DLL через `ctypes.WinDLL` у класі `_D3D11CudaPreview`.

Нативна бібліотека:

1. Завантажує `nvcuda.dll` і динамічно знаходить потрібні функції CUDA Driver API. Для компіляції самого моста не потрібні заголовки CUDA Toolkit або import libraries CUDA.
2. Вимагає, щоб на потоці попереднього перегляду був поточний CUDA context.
3. Знаходить DXGI-адаптер, який відповідає активному пристрою Numba CUDA. Якщо відповідного адаптера немає, ініціалізація завершується помилкою, а не вибирає інший GPU.
4. Створює вікно Win32, пристрій і swap chain D3D11, текстуру яскравості R8 та текстуру кольоровості R8G8.
5. Реєструє обидві текстури D3D11 як CUDA graphics resources.
6. Для кожного кадру відображає текстури в CUDA, копіює площини Y та UV у відповідні масиви через `cuMemcpy2D`, після чого від'єднує ресурси.
7. Малює повноекранний трикутник. Піксельний шейдер зчитує Y та UV і перетворює їх на RGB.
8. Показує кадр через swap chain.

Пікселі копіюються між ресурсами GPU. Відеокадр не завантажується в NumPy-масив у системній пам'яті та не передається через SDL texture upload. Наразі міст використовує синхронні виклики `cuMemcpy2D`: пріоритетом є коректність, а не асинхронне перекриття операцій.

Python-обгортка передає вказівники пристрою та pitch рядків із CUDA Array Interface. Об'єкт кадру декодера та експортовані представлення площин зберігаються живими, поки кадр використовується.

**Важливі особливості попереднього перегляду:**

- Нативний D3D11 використовується для CUDA-resident NV12 кадрів від PyNvVideoCodec.
- `preview_scale` задає початковий розмір вікна. Міст усе одно передає NV12 площини повної роздільності; масштабування виконується viewport/sampler D3D11.
- Нативний шлях очікує NV12 площини повної роздільності та сумісні парні розміри.
- CUDA context Numba має бути поточним на потоці попереднього перегляду. Python-міст синхронізує CUDA перед нативною ініціалізацією та використанням.
- На цільовій системі Windows/NVIDIA потрібна перевірка під час виконання.

### 2.5. Потік попереднього перегляду та сумісні шляхи

`_AsyncPreviewWorker` відокремлює обробку кадрів від показу. Черга готових кадрів має місткість один: якщо показ не встигає за обробкою, застарілі кадри можуть відкидатися, щоб у вікні відображався актуальний кадр, а не накопичувалася затримка.

У коді також є альтернативні шляхи:

| Шлях | Поведінка |
|---|---|
| PyNvVideoCodec + CUDA + нативний D3D11 | Основний GPU-resident шлях для файлів; без зчитування відеокадру в RAM для показу |
| FFmpeg NVDEC + host NV12 | Сумісний шлях; FFmpeg використовує `hwdownload`, потім host-площини завантажуються на CUDA |
| Камера OpenCV | Кадри камери надходять у системну пам'ять; це не zero-copy NVDEC |
| SDL2 YUV / IYUV та BGR | Сумісні шляхи показу, коли нативний CUDA–D3D11 шлях не застосовується |

Режим `ffmpeg_host` корисний для сумісності та порівняння, але його не слід називати шляхом без копіювання через системну пам'ять.

### 2.6. Метрики та режими виконання

`VideoEngine` рахує кадри й час виконання та виводить середні значення для етапів введення, композиції та передавання до попереднього перегляду. Деталізація CUDA містить час завантаження, виконання ядра та зчитування назад. Ці підетапи вже входять у час композиції й не додаються до нього вдруге.

У Python-коді передбачені режими:

- `debug` — фіксований seed випадкових значень і метрики етапів;
- `metrics` — метрики з іншим інтервалом ротації накладень;
- `simple` — звичайний цикл обробки;
- `decode` — декодування та попередній перегляд без композиції накладень.

Поточна точка входу командного рядка запускає debug-режим для вибраного джерела.

## 3. Структура репозиторію цієї гілки

```text
.
├── README.md
├── data/
│   └── test/
│       ├── code_written/
│       │   ├── C.allcodestringsdump
│       │   ├── csharp.allcodestringsdump
│       │   └── python.allcodestringsdump
│       └── videos/
│           └── your_test_videos_here
└── src/
    ├── code_overlayer_cuda_d3d11_preview.py
    ├── code_overlayer_cuda_gpu_pipeline.py
    ├── cuda_test.py
    ├── debug_utils.py
    ├── install_cuda.bat
    ├── install_py_packets.bat
    └── code_overlayer_d3d11_cuda_preview/
        ├── CMakeLists.txt
        ├── README.md
        ├── build_windows.bat
        └── co_d3d11_cuda_preview.c
```

Скрипт попереднього перегляду імпортує `debug_utils.py` із тієї самої теки `src`. Нативна DLL збирається в теці моста; Python-завантажувач шукає її в кількох місцях, зокрема в цій теці.

## 4. Вимоги

### Обладнання та ОС

Для нативного шляху потрібні:

- Windows 10/11, 64-bit.
- GPU NVIDIA із підтримкою потрібного режиму декодування NVDEC.
- Драйвер NVIDIA з підтримкою CUDA Driver API (`nvcuda.dll`).
- Відповідність GPU, вибраного Numba CUDA, DXGI-адаптеру, який використовує D3D11.

Для CUDA-композитора потрібні CUDA-сумісний GPU та драйвер. Нативний міст D3D11 працює лише у Windows.

### Інструменти збирання DLL

- Visual Studio Build Tools / компілятор MSVC x64.
- Windows SDK із заголовками та бібліотеками Direct3D 11 і DXGI.
- CMake 3.20 або новіший, якщо використовується наведений нижче спосіб збирання через CMake.

C-код динамічно завантажує функції CUDA Driver API під час виконання, тому CUDA Toolkit не потрібен для компіляції самого моста. Драйвер NVIDIA все одно потрібен під час запуску.

### Python-пакети та зовнішні інструменти

Скрипт встановлення цієї гілки встановлює:

- `numpy`
- `opencv-python`
- `cv2-enumerate-cameras`
- `Pygments`
- `Pillow`
- `pygame-ce`
- `numba-cuda[cu12]`

Для основного декодера додатково потрібен **PyNvVideoCodec**. Його немає в `install_py_packets.bat`:

```powershell
python -m pip install -U PyNvVideoCodec
```

Скрипт викликає `ffprobe` для читання розмірів відео, зокрема й у режимі PyNvVideoCodec. Встановіть FFmpeg разом із `ffprobe` та додайте обидві програми до `PATH`. Для сумісного режиму `ffmpeg_host` також потрібен виконуваний файл FFmpeg.

У цій гілці немає lock-файла залежностей або `requirements.txt`. BAT-файл встановлення — це допоміжний скрипт, а не специфікація відтворюваного середовища з фіксованими версіями.

## 5. Підготовка

Відкрийте PowerShell у корені репозиторію.

### 5.1. Клонування потрібної гілки

```powershell
git clone --branch native_d3d11_bridge --single-branch https://github.com/kawaiigamer/video-overlayers-runtime-engine.git
cd video-overlayers-runtime-engine
```

Якщо репозиторій уже клоновано:

```powershell
git switch native_d3d11_bridge
git pull
```

### 5.2. Створення та активація віртуального середовища

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Якщо PowerShell блокує активацію, використовуйте Python безпосередньо з `.venv\Scripts\python.exe` або налаштуйте локальну політику виконання відповідно до вимог безпеки вашого середовища.

### 5.3. Встановлення Python-залежностей

Із кореня репозиторію:

```powershell
python -m pip install numpy opencv-python cv2-enumerate-cameras Pygments Pillow pygame-ce
python -m pip install -U "numba-cuda[cu12]"
python -m pip install -U PyNvVideoCodec
```

Також можна запустити `src/install_py_packets.bat`, але лише після активації потрібного віртуального середовища. Скрипт примусово перевстановлює NumPy в заданому діапазоні версій і не встановлює PyNvVideoCodec.

### 5.4. Встановлення та перевірка FFmpeg

Перевірте доступність команд:

```powershell
ffmpeg -version
ffprobe -version
```

### 5.5. Перевірка драйвера NVIDIA та CUDA

```powershell
nvidia-smi
python -c "from numba import cuda; print('CUDA available:', cuda.is_available()); cuda.detect()"
python src/cuda_test.py
```

CUDA-тест виводить версії Python/Numba/numba-cuda, вибраний GPU та compute capability, а потім запускає невелике CUDA-ядро. Продовжуйте, лише якщо CUDA виявлено та тест ядра успішний.

## 6. Збирання нативного моста D3D11

Рекомендований відтворюваний спосіб — CMake із кореня репозиторію:

```powershell
cmake -S src/code_overlayer_d3d11_cuda_preview -B build/d3d11-preview -A x64
cmake --build build/d3d11-preview --config Release
```

Ціль CMake записує `co_d3d11_cuda_preview.dll` у:

```text
src/code_overlayer_d3d11_cuda_preview/
```

Це одне з місць, які перевіряє `_D3D11CudaPreview`.

Альтернативно відкрийте **x64 Native Tools Command Prompt for Visual Studio** і виконайте:

```bat
cd path\to\video-overlayers-runtime-engine\src\code_overlayer_d3d11_cuda_preview
build_windows.bat
```

**Зауваження щодо BAT-файла:** наявний `build_windows.bat` містить машинно-залежний шлях до Visual Studio Build Tools і жорстко задану адресу копіювання (`W:\PROJECTS\...`). На іншому комп'ютері крок копіювання може завершитися помилкою, навіть якщо компіляція пройшла успішно. Рекомендується CMake або редагування шляху VS та адреси призначення у BAT-файлі. Python-завантажувачу потрібна лише готова DLL в одному з каталогів пошуку.

Опис самого моста: [src/code_overlayer_d3d11_cuda_preview/README.md](src/code_overlayer_d3d11_cuda_preview/README.md).

## 7. Додавання тестового відео

У репозиторії є лише файл-заглушка в `data/test/videos/`, а не готові `FHD_60.mp4`, `4K_30.mp4` або `4K_60.mp4`. Додайте власне відео в цю теку або передайте абсолютний шлях.

Приклад:

```text
data/test/videos/sample.mp4
```

Для NV12 ширина та висота відео мають бути парними. Відео повинно декодуватися встановленим драйвером NVIDIA / NVDEC і PyNvVideoCodec.

## 8. Запуск попереднього перегляду

Виконуйте команди з кореня репозиторію з активним віртуальним середовищем.

### 8.1. Запуск відео основним GPU-resident шляхом

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --no-debug --video data/test/videos/sample.mp4
```

За замовчуванням використовується декодер `pynvvideocodec`, а CUDA-композитор увімкнений. Це цільовий шлях NVDEC → CUDA → D3D11.

### 8.2. Запуск вбудованого debug-бенчмарка

Скрипт за замовчуванням працює з `--debug`. У цьому режимі він використовує жорстко заданий шлях `data/test/videos/4K_60.mp4`, запускає тестову послідовність `--attempts` разів, а потім виконує фінальний прохід попереднього перегляду/вимірювання. Перед запуском потрібно самостійно додати цей файл.

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --debug --attempts 5 --stop_at 1920
```

Щоб використати інше відео, вимкніть вбудований debug-режим через `--no-debug` і передайте `--video`, як у прикладі вище. Параметр debug не перенаправляє автоматично вбудований бенчмарк на файл із `--video`.

### 8.3. Запуск із камери

Спочатку перевірте назви камер, які бачать OpenCV/cv2-enumerate-cameras, потім передайте відповідну частину назви:

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --no-debug --camera "Camera Name"
```

Камера захоплюється через OpenCV у системну пам'ять. Це сумісний шлях, а не GPU-resident NVDEC.

### 8.4. Сумісний режим FFmpeg із host-буферами

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --no-debug --video data/test/videos/sample.mp4 --decode_backend ffmpeg_host
```

Цей режим використовує FFmpeg із CUDA-декодуванням, після чого `hwdownload` копіює NV12 у системну пам'ять. Це не zero-host-copy і не рекомендований нативний шлях D3D11.

## 9. Параметри командного рядка

| Параметр | За замовчуванням | Опис |
|---|---:|---|
| `-v, --video` | не задано | Шлях до локального відеофайлу (використовується з `--no-debug`) |
| `-c, --camera` | не задано | Частина назви камери (використовується з `--no-debug`) |
| `-d, --debug / --no-debug` | `--debug` | Запустити або пропустити вбудовану тестову послідовність |
| `-a, --attempts` | `5` | Кількість повторів debug-тесту |
| `--overlayers` | `8` | Кількість активних шарів у debug-запуску |
| `--preview_scale` | `1` | Початковий масштаб вікна; більше 0 і не більше 1 |
| `--preview_every_n` | `1` | Передавати на попередній перегляд кожен N-й кадр |
| `--decode_queue_size` | `8` | Параметр розміру черги/кешу декодера; не менше 1 |
| `--stop_at` | `1920` | Зупинитися після цієї кількості кадрів у debug-запуску |
| `--decode_backend` | `pynvvideocodec` | `pynvvideocodec` або `ffmpeg_host` |
| `--gpu_id` | `0` | Індекс GPU NVIDIA для CUDA/NVDEC |
| `--use_cuda_compositor / --no-use_cuda_compositor` | увімкнено | Увімкнути/вимкнути CUDA-композитор; GPU-resident NVDEC потребує його |

Щоб зупинити показ, натисніть **Q** або **Esc** у нативному вікні попереднього перегляду.

## 10. Усунення несправностей

| Симптом | Що перевірити |
|---|---|
| `CUDA is unavailable` | Перевірте `nvidia-smi`, драйвер, активне віртуальне середовище та `python src/cuda_test.py`. |
| `No module named PyNvVideoCodec` | Встановіть пакет командою `python -m pip install -U PyNvVideoCodec` у потрібному середовищі. |
| Не знайдено `ffprobe` | Встановіть FFmpeg і додайте теку `bin` до `PATH`. |
| Не знайдено DLL нативного моста | Зберіть DLL і розмістіть її в `src/code_overlayer_d3d11_cuda_preview/` або в іншому каталозі, який перевіряє Python-завантажувач. |
| Помилка `nvcuda.dll` / символу CUDA Driver API | Перевірте та оновіть драйвер NVIDIA. Міст завантажує бібліотеку драйвера під час виконання. |
| DXGI-адаптер не відповідає активному CUDA-пристрою | Перевірте `--gpu_id`, пристрій Numba та GPU, до якого підключено дисплей. Міст навмисно відхиляє невідповідний адаптер. |
| Немає поточного CUDA context на потоці preview | Використовуйте підтримувану ініціалізацію Numba CUDA; не видаляйте синхронізацію/context setup моста. |
| Помилка форми/pitch NV12 | Перевірте парність розмірів відео та формат площин, які експортує декодер. |
| Стандартний запуск не знаходить `4K_60.mp4` | Додайте файл у `data/test/videos/` або використовуйте `--no-debug --video path\to\video.mp4`. |
| BAT-файл завершується помилкою копіювання до `W:\PROJECTS\...` | Ця адреса жорстко задана у BAT-файлі; використовуйте CMake або змініть шлях. |

Для налагодження CUDA у `src/install_cuda.bat` наведені змінні `NUMBA_ENABLE_CUDASIM` та `CUDA_LAUNCH_BLOCKING`. CUDA simulator корисний для частини розробки ядер, але не перевіряє NVDEC, CUDA–D3D11 interop або реальну продуктивність GPU.

## 11. Поточні обмеження та технічні примітки

- Нативний міст CUDA–D3D11 працює лише у Windows.
- Основний GPU-resident шлях декодування залежить від PyNvVideoCodec, NVDEC, справного драйвера NVIDIA та сумісного CUDA-пристрою.
- Нативний presenter приймає NV12 площини повної роздільності; `preview_scale` змінює розмір вікна, а не розмір текстур, що передаються.
- Копіювання текстур нативного моста виконується синхронним `cuMemcpy2D`. Подальша оптимізація може використовувати асинхронні копії та явну синхронізацію stream/interop.
- Шляхи FFmpeg host та камери неминуче використовують системну пам'ять.
- Preview worker має чергу останнього кадру місткістю один і може відкидати кадри під навантаженням.
- У цій гілці немає готової DLL, тестового відео, зафіксованого файлу Python-залежностей або автоматизованого набору runtime-перевірок.
- Продуктивність залежить від GPU, декодера, драйвера, формату відео, кількості накладень, CPU та конфігурації дисплея. Репозиторій не гарантує фіксований FPS.

## 12. Основні файли

- Основний конвеєр: [src/code_overlayer_cuda_d3d11_preview.py](src/code_overlayer_cuda_d3d11_preview.py)
- Реалізація нативного моста: [co_d3d11_cuda_preview.c](src/code_overlayer_d3d11_cuda_preview/co_d3d11_cuda_preview.c)
- Збирання моста: [CMakeLists.txt](src/code_overlayer_d3d11_cuda_preview/CMakeLists.txt)
- Примітки до моста: [README моста](src/code_overlayer_d3d11_cuda_preview/README.md)
- Встановлення Python-пакетів: [install_py_packets.bat](src/install_py_packets.bat)
- Налаштування/перевірка CUDA: [install_cuda.bat](src/install_cuda.bat), [cuda_test.py](src/cuda_test.py)

---

# Русский

## 1. Обзор проекта

Это конвейер обработки видео на Python, который накладывает на видеокадры анимированные фрагменты исходного кода с подсветкой синтаксиса. Проект поддерживает локальные видеофайлы и камеры, создаёт прозрачные изображения кода, композитит их с видео и показывает результат в окне предпросмотра.

Основной высокопроизводительный путь для видеофайлов:

```text
Видеофайл
   │
   ▼
PyNvVideoCodec / NVIDIA NVDEC
   │  кадр NV12 остаётся в памяти CUDA
   ▼
Разреженный CUDA-композитор альфа-канала
   │  изменяет плоскости Y и UV на GPU
   ▼
Нативный мост CUDA ↔ Direct3D 11
   │  копирование между ресурсами GPU в зарегистрированные текстуры D3D11
   ▼
Пиксельный шейдер D3D11 (NV12 / YUV → RGB)
   │
   ▼
Нативное окно предпросмотра Win32
```

CPU отвечает за оркестрацию конвейера, файловый ввод-вывод и чтение метаданных, загрузку фрагментов кода, подсветку синтаксиса и растеризацию текста, обработку событий окна и совместимые пути ввода. Нативный путь отображения не выполняет полное копирование видеокадра из CUDA обратно в системную память. Это не означает, что всё приложение работает на GPU.

## 2. Текущая реализация

### 2.1. Генерация оверлеев с кодом

`OverlayersStorage` читает фрагменты из файлов:

- `data/test/code_written/C.allcodestringsdump`
- `data/test/code_written/python.allcodestringsdump`
- `data/test/code_written/csharp.allcodestringsdump`

Случайные фрагменты подсвечиваются Pygments и преобразуются Pillow в прозрачные RGBA-изображения. Доступные стили подсветки определены в Python-коде. Для обработки OpenCV/NumPy изображения конвертируются в массивы BGRA.

При запуске создаётся хранилище из 12 оверлеев с размером шрифта в диапазоне 12–16. Параметр `--overlayers` задаёт количество активных слоёв в ротации, а не количество файлов с исходным кодом.

### 2.2. Разреженное представление оверлеев

Композитору не нужно обрабатывать каждый пиксель прямоугольника прозрачного изображения. `OverlayParams` хранит только координаты активных пикселей и значения альфа-канала, а также предварительно рассчитанные цветовые данные:

- координаты активных пикселей яркости (`active_x`, `active_y`);
- значения alpha и premultiplied Y;
- компактные координаты блоков цветности для четырёх комбинаций чётности X/Y;
- предварительно рассчитанные суммы alpha, Cb и Cr для каждого блока NV12 размером 2×2.

Эти вычисления выполняются при создании оверлея, а не для каждого видеокадра. Это сокращает повторяющуюся работу на кадр и позволяет повторно использовать метаданные оверлеев.

### 2.3. Композитинг NV12

Основной GPU-композитор — `_CudaNV12Compositor`. Он кэширует метаданные оверлеев в памяти GPU и запускает объединённое ядро Numba CUDA для каждого активного слоя. Ядро обновляет:

- полноразмерную плоскость Y (яркость), по одному активному пикселю оверлея;
- субдискретизированную чередующуюся плоскость UV (цветность), по одному занятому образцу 2×2.

Четыре карты чётности учитывают нечётные и чётные координаты начала оверлея. Запуски ядер для последовательных слоёв упорядочены в одном CUDA stream, поэтому порядок альфа-композиции сохраняется и в местах пересечения слоёв.

Для NVDEC-кадра, уже находящегося в памяти CUDA, `apply_device()` работает непосредственно с плоскостями декодера. Счётчики загрузки и чтения обратно равны нулю. Перед чтением кадра композитор синхронизирует производителя, а перед передачей кадра в предпросмотр — собственный stream.

Также существует совместимый путь для NV12 в памяти CPU (`apply_host()`). Он загружает плоскости в CUDA, выполняет композитинг и копирует их обратно. Это не zero-copy путь.

### 2.4. Нативный мост CUDA–D3D11

Нативный мост реализован в файлах:

- `src/code_overlayer_d3d11_cuda_preview/co_d3d11_cuda_preview.c`
- `src/code_overlayer_d3d11_cuda_preview/CMakeLists.txt`
- `src/code_overlayer_d3d11_cuda_preview/build_windows.bat`

Они собирают библиотеку `co_d3d11_cuda_preview.dll`. Python загружает DLL через `ctypes.WinDLL` в классе `_D3D11CudaPreview`.

Нативная библиотека:

1. Загружает `nvcuda.dll` и динамически находит необходимые функции CUDA Driver API. Для компиляции самого моста не нужны заголовки CUDA Toolkit или import libraries CUDA.
2. Требует, чтобы на потоке предпросмотра был текущий CUDA context.
3. Находит DXGI-адаптер, соответствующий активному устройству Numba CUDA. Если соответствующего адаптера нет, инициализация завершается ошибкой, а не выбирает другой GPU.
4. Создаёт окно Win32, устройство и swap chain D3D11, текстуру яркости R8 и текстуру цветности R8G8.
5. Регистрирует обе текстуры D3D11 как CUDA graphics resources.
6. Для каждого кадра отображает текстуры в CUDA, копирует плоскости Y и UV в соответствующие массивы через `cuMemcpy2D`, затем отключает ресурсы.
7. Рисует полноэкранный треугольник. Пиксельный шейдер считывает Y и UV и преобразует их в RGB.
8. Показывает кадр через swap chain.

Пиксели копируются между ресурсами GPU. Видеокадр не загружается в NumPy-массив в системной памяти и не передаётся через SDL texture upload. Сейчас мост использует синхронные вызовы `cuMemcpy2D`: приоритетом является корректность, а не асинхронное перекрытие операций.

Python-обёртка передаёт указатели устройства и pitch строк из CUDA Array Interface. Объект кадра декодера и экспортированные представления плоскостей остаются живыми, пока кадр используется.

**Важные особенности предпросмотра:**

- Нативный D3D11 используется для CUDA-resident NV12 кадров от PyNvVideoCodec.
- `preview_scale` задаёт начальный размер окна. Мост всё равно передаёт NV12-плоскости полного разрешения; масштабирование выполняется viewport/sampler D3D11.
- Нативный путь ожидает NV12-плоскости полного разрешения и совместимые чётные размеры.
- CUDA context Numba должен быть текущим на потоке предпросмотра. Python-мост синхронизирует CUDA перед нативной инициализацией и использованием.
- На целевой системе Windows/NVIDIA необходима проверка во время выполнения.

### 2.5. Поток предпросмотра и совместимые пути

`_AsyncPreviewWorker` отделяет обработку кадров от отображения. Очередь готовых кадров имеет ёмкость один: если отображение отстаёт, устаревшие кадры могут отбрасываться, чтобы окно показывало актуальный кадр, а не накапливало задержку.

В коде также есть альтернативные пути:

| Путь | Поведение |
|---|---|
| PyNvVideoCodec + CUDA + нативный D3D11 | Основной GPU-resident путь для файлов; без чтения видеокадра в RAM для отображения |
| FFmpeg NVDEC + host NV12 | Совместимый путь; FFmpeg использует `hwdownload`, затем host-плоскости загружаются в CUDA |
| Камера OpenCV | Кадры камеры поступают в системную память; это не zero-copy NVDEC |
| SDL2 YUV / IYUV и BGR | Совместимые пути отображения, когда нативный CUDA–D3D11 путь неприменим |

Режим `ffmpeg_host` полезен для совместимости и сравнения, но его не следует называть путём без копирования через системную память.

### 2.6. Метрики и режимы выполнения

`VideoEngine` считает кадры и время выполнения и выводит средние значения для этапов ввода, композиции и передачи в предпросмотр. Детализация CUDA содержит время загрузки, выполнения ядра и чтения обратно. Эти подэтапы уже входят во время композиции и не должны прибавляться к нему повторно.

В Python-коде предусмотрены режимы:

- `debug` — фиксированный seed случайных значений и метрики этапов;
- `metrics` — метрики с другим интервалом ротации оверлеев;
- `simple` — обычный цикл обработки;
- `decode` — декодирование и предпросмотр без композиции оверлеев.

Текущая точка входа командной строки запускает debug-режим для выбранного источника.

## 3. Структура репозитория этой ветки

```text
.
├── README.md
├── data/
│   └── test/
│       ├── code_written/
│       │   ├── C.allcodestringsdump
│       │   ├── csharp.allcodestringsdump
│       │   └── python.allcodestringsdump
│       └── videos/
│           └── your_test_videos_here
└── src/
    ├── code_overlayer_cuda_d3d11_preview.py
    ├── code_overlayer_cuda_gpu_pipeline.py
    ├── cuda_test.py
    ├── debug_utils.py
    ├── install_cuda.bat
    ├── install_py_packets.bat
    └── code_overlayer_d3d11_cuda_preview/
        ├── CMakeLists.txt
        ├── README.md
        ├── build_windows.bat
        └── co_d3d11_cuda_preview.c
```

Скрипт предпросмотра импортирует `debug_utils.py` из той же папки `src`. Нативная DLL собирается в папке моста; Python-загрузчик ищет её в нескольких местах, включая эту папку.

## 4. Требования

### Оборудование и ОС

Для нативного пути необходимы:

- Windows 10/11, 64-bit.
- GPU NVIDIA с поддержкой нужного режима декодирования NVDEC.
- Драйвер NVIDIA с поддержкой CUDA Driver API (`nvcuda.dll`).
- Соответствие GPU, выбранного Numba CUDA, DXGI-адаптеру, который использует D3D11.

Для CUDA-композитора нужны CUDA-совместимые GPU и драйвер. Нативный мост D3D11 работает только в Windows.

### Инструменты сборки DLL

- Visual Studio Build Tools / компилятор MSVC x64.
- Windows SDK с заголовками и библиотеками Direct3D 11 и DXGI.
- CMake 3.20 или новее, если используется приведённый ниже способ сборки через CMake.

C-код динамически загружает функции CUDA Driver API во время выполнения, поэтому CUDA Toolkit не требуется для компиляции самого моста. Драйвер NVIDIA всё равно нужен при запуске.

### Python-пакеты и внешние инструменты

Скрипт установки этой ветки устанавливает:

- `numpy`
- `opencv-python`
- `cv2-enumerate-cameras`
- `Pygments`
- `Pillow`
- `pygame-ce`
- `numba-cuda[cu12]`

Для основного декодера дополнительно нужен **PyNvVideoCodec**. Он не устанавливается через `install_py_packets.bat`:

```powershell
python -m pip install -U PyNvVideoCodec
```

Скрипт вызывает `ffprobe` для чтения размеров видео, в том числе в режиме PyNvVideoCodec. Установите FFmpeg вместе с `ffprobe` и добавьте обе программы в `PATH`. Для совместимого режима `ffmpeg_host` также нужен исполняемый файл FFmpeg.

В этой ветке нет lock-файла зависимостей или `requirements.txt`. BAT-файл установки — вспомогательный скрипт, а не спецификация воспроизводимого окружения с фиксированными версиями.

## 5. Подготовка

Откройте PowerShell в корне репозитория.

### 5.1. Клонирование нужной ветки

```powershell
git clone --branch native_d3d11_bridge --single-branch https://github.com/kawaiigamer/video-overlayers-runtime-engine.git
cd video-overlayers-runtime-engine
```

Если репозиторий уже клонирован:

```powershell
git switch native_d3d11_bridge
git pull
```

### 5.2. Создание и активация виртуального окружения

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Если PowerShell блокирует активацию, используйте Python напрямую из `.venv\Scripts\python.exe` или настройте локальную политику выполнения в соответствии с требованиями безопасности вашей среды.

### 5.3. Установка Python-зависимостей

Из корня репозитория:

```powershell
python -m pip install numpy opencv-python cv2-enumerate-cameras Pygments Pillow pygame-ce
python -m pip install -U "numba-cuda[cu12]"
python -m pip install -U PyNvVideoCodec
```

Также можно запустить `src/install_py_packets.bat`, но только после активации нужного виртуального окружения. Скрипт принудительно переустанавливает NumPy в заданном диапазоне версий и не устанавливает PyNvVideoCodec.

### 5.4. Установка и проверка FFmpeg

Проверьте доступность команд:

```powershell
ffmpeg -version
ffprobe -version
```

### 5.5. Проверка драйвера NVIDIA и CUDA

```powershell
nvidia-smi
python -c "from numba import cuda; print('CUDA available:', cuda.is_available()); cuda.detect()"
python src/cuda_test.py
```

CUDA-тест выводит версии Python/Numba/numba-cuda, выбранный GPU и compute capability, а затем запускает небольшое CUDA-ядро. Продолжайте только в том случае, если CUDA обнаружена и тест ядра прошёл успешно.

## 6. Сборка нативного моста D3D11

Рекомендуемый воспроизводимый способ — CMake из корня репозитория:

```powershell
cmake -S src/code_overlayer_d3d11_cuda_preview -B build/d3d11-preview -A x64
cmake --build build/d3d11-preview --config Release
```

Цель CMake записывает `co_d3d11_cuda_preview.dll` в:

```text
src/code_overlayer_d3d11_cuda_preview/
```

Это один из каталогов, которые проверяет `_D3D11CudaPreview`.

В качестве альтернативы откройте **x64 Native Tools Command Prompt for Visual Studio** и выполните:

```bat
cd path\to\video-overlayers-runtime-engine\src\code_overlayer_d3d11_cuda_preview
build_windows.bat
```

**Примечание о BAT-файле:** имеющийся `build_windows.bat` содержит зависящий от конкретной машины путь к Visual Studio Build Tools и жёстко заданный адрес копирования (`W:\PROJECTS\...`). На другом компьютере шаг копирования может завершиться ошибкой, даже если компиляция прошла успешно. Рекомендуется использовать CMake или изменить путь VS и адрес назначения в BAT-файле. Python-загрузчику нужна только готовая DLL в одном из каталогов поиска.

Описание самого моста: [src/code_overlayer_d3d11_cuda_preview/README.md](src/code_overlayer_d3d11_cuda_preview/README.md).

## 7. Добавление тестового видео

В репозитории есть только файл-заглушка в `data/test/videos/`, а не готовые `FHD_60.mp4`, `4K_30.mp4` или `4K_60.mp4`. Добавьте собственное видео в эту папку или передайте абсолютный путь.

Пример:

```text
data/test/videos/sample.mp4
```

Для NV12 ширина и высота видео должны быть чётными. Видео должно декодироваться установленным драйвером NVIDIA / NVDEC и PyNvVideoCodec.

## 8. Запуск предпросмотра

Выполняйте команды из корня репозитория с активным виртуальным окружением.

### 8.1. Запуск видео основным GPU-resident путём

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --no-debug --video data/test/videos/sample.mp4
```

По умолчанию используется декодер `pynvvideocodec`, а CUDA-композитор включён. Это целевой путь NVDEC → CUDA → D3D11.

### 8.2. Запуск встроенного debug-бенчмарка

Скрипт по умолчанию работает с `--debug`. В этом режиме он использует жёстко заданный путь `data/test/videos/4K_60.mp4`, запускает тестовую последовательность `--attempts` раз, а затем выполняет финальный проход предпросмотра/измерения. Перед запуском необходимо самостоятельно добавить этот файл.

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --debug --attempts 5 --stop_at 1920
```

Чтобы использовать другое видео, отключите встроенный debug-режим через `--no-debug` и передайте `--video`, как в примере выше. Параметр debug автоматически не перенаправляет встроенный бенчмарк на файл из `--video`.

### 8.3. Запуск с камеры

Сначала проверьте названия камер, которые видят OpenCV/cv2-enumerate-cameras, затем передайте подходящую часть названия:

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --no-debug --camera "Camera Name"
```

Камера захватывается через OpenCV в системную память. Это совместимый путь, а не GPU-resident NVDEC.

### 8.4. Совместимый режим FFmpeg с host-буферами

```powershell
python src/code_overlayer_cuda_d3d11_preview.py --no-debug --video data/test/videos/sample.mp4 --decode_backend ffmpeg_host
```

Этот режим использует FFmpeg с CUDA-декодированием, после чего `hwdownload` копирует NV12 в системную память. Это не zero-host-copy и не рекомендуемый нативный путь D3D11.

## 9. Параметры командной строки

| Параметр | По умолчанию | Описание |
|---|---:|---|
| `-v, --video` | не задан | Путь к локальному видеофайлу (используется с `--no-debug`) |
| `-c, --camera` | не задан | Часть названия камеры (используется с `--no-debug`) |
| `-d, --debug / --no-debug` | `--debug` | Запустить или пропустить встроенную тестовую последовательность |
| `-a, --attempts` | `5` | Количество повторов debug-теста |
| `--overlayers` | `8` | Количество активных слоёв в debug-запуске |
| `--preview_scale` | `1` | Начальный масштаб окна; больше 0 и не больше 1 |
| `--preview_every_n` | `1` | Передавать на предпросмотр каждый N-й кадр |
| `--decode_queue_size` | `8` | Параметр размера очереди/кеша декодера; не меньше 1 |
| `--stop_at` | `1920` | Остановиться после этого количества кадров в debug-запуске |
| `--decode_backend` | `pynvvideocodec` | `pynvvideocodec` или `ffmpeg_host` |
| `--gpu_id` | `0` | Индекс GPU NVIDIA для CUDA/NVDEC |
| `--use_cuda_compositor / --no-use_cuda_compositor` | включён | Включить/выключить CUDA-композитор; GPU-resident NVDEC требует его |

Чтобы остановить отображение, нажмите **Q** или **Esc** в нативном окне предпросмотра.

## 10. Устранение неполадок

| Симптом | Что проверить |
|---|---|
| `CUDA is unavailable` | Проверьте `nvidia-smi`, драйвер, активное виртуальное окружение и `python src/cuda_test.py`. |
| `No module named PyNvVideoCodec` | Установите пакет командой `python -m pip install -U PyNvVideoCodec` в активном окружении. |
| Не найден `ffprobe` | Установите FFmpeg и добавьте папку `bin` в `PATH`. |
| Не найдена DLL нативного моста | Соберите DLL и поместите её в `src/code_overlayer_d3d11_cuda_preview/` или другой каталог, проверяемый Python-загрузчиком. |
| Ошибка `nvcuda.dll` / символа CUDA Driver API | Проверьте и обновите драйвер NVIDIA. Мост загружает библиотеку драйвера во время выполнения. |
| DXGI-адаптер не соответствует активному CUDA-устройству | Проверьте `--gpu_id`, устройство Numba и GPU, к которому подключён дисплей. Мост намеренно отклоняет несовпадающий адаптер. |
| Нет текущего CUDA context на потоке preview | Используйте поддерживаемую инициализацию Numba CUDA; не удаляйте синхронизацию/context setup моста. |
| Ошибка формы/pitch NV12 | Проверьте чётность размеров видео и формат плоскостей, экспортируемых декодером. |
| Стандартный запуск не находит `4K_60.mp4` | Добавьте файл в `data/test/videos/` или используйте `--no-debug --video path\to\video.mp4`. |
| BAT-файл завершается ошибкой копирования в `W:\PROJECTS\...` | Этот адрес жёстко задан в BAT-файле; используйте CMake или измените путь. |

Для отладки CUDA в `src/install_cuda.bat` описаны переменные `NUMBA_ENABLE_CUDASIM` и `CUDA_LAUNCH_BLOCKING`. CUDA simulator полезен для разработки некоторых ядер, но не проверяет NVDEC, CUDA–D3D11 interop или реальную производительность GPU.

## 11. Текущие ограничения и технические замечания

- Нативный мост CUDA–D3D11 работает только в Windows.
- Основной GPU-resident путь декодирования зависит от PyNvVideoCodec, NVDEC, исправного драйвера NVIDIA и совместимого CUDA-устройства.
- Нативный presenter принимает NV12-плоскости полного разрешения; `preview_scale` меняет размер окна, а не размер передаваемых текстур.
- Копирование текстур нативного моста выполняется синхронным `cuMemcpy2D`. В дальнейшем можно использовать асинхронные копии и явную синхронизацию stream/interop.
- Пути FFmpeg host и камеры неизбежно используют системную память.
- Preview worker имеет очередь последнего кадра ёмкостью один и может отбрасывать кадры под нагрузкой.
- В этой ветке нет готовой DLL, тестового видео, зафиксированного файла Python-зависимостей или автоматизированного набора runtime-проверок.
- Производительность зависит от GPU, декодера, драйвера, формата видео, количества оверлеев, CPU и конфигурации дисплея. Репозиторий не гарантирует фиксированный FPS.

## 12. Основные файлы

- Основной конвейер: [src/code_overlayer_cuda_d3d11_preview.py](src/code_overlayer_cuda_d3d11_preview.py)
- Реализация нативного моста: [co_d3d11_cuda_preview.c](src/code_overlayer_d3d11_cuda_preview/co_d3d11_cuda_preview.c)
- Сборка моста: [CMakeLists.txt](src/code_overlayer_d3d11_cuda_preview/CMakeLists.txt)
- Примечания к мосту: [README моста](src/code_overlayer_d3d11_cuda_preview/README.md)
- Установка Python-пакетов: [install_py_packets.bat](src/install_py_packets.bat)
- Настройка/проверка CUDA: [install_cuda.bat](src/install_cuda.bat), [cuda_test.py](src/cuda_test.py)

---

## Branch reference

All implementation details and setup notes above were checked against the `native_d3d11_bridge` branch. Start from that branch when following the instructions.
