# video-overlayers-runtime-engine

A high-performance, real-time engine for overlaying dynamic code-based content onto a video stream, utilizing **CUDA** hardware acceleration and zero-copy memory output via **Direct3D 11 (D3D11)**.

---

## Key Features

* **GPU-Accelerated Rendering (CUDA):** Generation and compositing of text-based overlays are performed directly on the graphics card.
* **Low-Latency Preview (D3D11 Interop):** Direct output of frames from CUDA video memory to a preview window via Direct3D 11.
* **Flexible Video Sources:** Supports real-time camera capture as well as the processing of local video files.
* **Dynamic Content Generation:** Automatic loading of source code snippets (`*.allcodestringsdump`) to create multi-layered visual effects.
* **Built-in Profiler:** Tracks performance metrics across various pipeline stages (conversion, rendering, frame wait times).

---