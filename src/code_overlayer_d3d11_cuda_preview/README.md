
# Native CUDA–D3D11 Preview bridge (C11)

This bridge replaces the SDL2 YUV upload path for CUDA/NVDEC frames.

## Build

Requirements:
- Windows 10/11 x64
- Visual Studio Build Tools with MSVC x64 and Windows SDK
- CMake on PATH
- NVIDIA display driver exposing `nvcuda.dll`

No CUDA Toolkit headers or CUDA import libraries are required: the C DLL resolves
the CUDA Driver API symbols dynamically from `nvcuda.dll`.

Run `build_windows.bat`. It creates `co_d3d11_cuda_preview.dll` in this folder. The CMake target links `dxguid.lib`, which defines the DirectX IID symbols used by the source.
Place the DLL beside `code_overlayer_cuda_d3d11_preview.py`, or leave it in this
folder when the Python file is in the parent directory.

## Data path

- Python passes the CUDA-array-interface device pointers and row pitches.
- C maps two registered D3D11 textures (R8 Y and R8G8 UV) into the current CUDA
  context and performs device-to-device `cuMemcpy2D` copies into those textures.
- D3D11 samples those textures and performs YUV-to-RGB in a pixel shader.
- No CUDA frame is copied to host RAM; no SDL texture upload is used.

The bridge selects the DXGI adapter matching the currently active Numba CUDA
device. It intentionally fails rather than silently selecting a different GPU.

## Important constraints

- The Numba CUDA context must be current on the preview worker thread. The Python
  bridge calls `numba.cuda.synchronize()` before native initialization and frame use.
- The decoder frame wrapper must remain alive until `present()` returns.
- The native path currently accepts full-resolution NV12 planes and performs
  display scaling in the D3D11 viewport/sampler. `preview_scale` controls the
  initial window size, not an extra CUDA downscale.
- `cuMemcpy2D` is synchronous. This is a correctness-first interop implementation;
  a later optimization can use a dedicated CUDA stream and asynchronous copies
  with explicit interop synchronization.
- Runtime GPU validation is required on the target Windows/NVIDIA system.
