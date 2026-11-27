#define WIN32_LEAN_AND_MEAN
#define COBJMACROS
#include <windows.h>
#include <d3d11.h>
#include <dxgi.h>
#include <d3dcompiler.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma comment(lib, "d3d11.lib")
#pragma comment(lib, "dxgi.lib")
#pragma comment(lib, "d3dcompiler.lib")
#pragma comment(lib, "user32.lib")

typedef int CUresult;
typedef int CUdevice;
typedef struct CUctx_st *CUcontext;
typedef struct CUarray_st *CUarray;
typedef struct CUgraphicsResource_st *CUgraphicsResource;
typedef struct CUstream_st *CUstream;
typedef unsigned long long CUdeviceptr;

typedef enum CUmemorytype_enum {
    CU_MEMORYTYPE_HOST = 1,
    CU_MEMORYTYPE_DEVICE = 2,
    CU_MEMORYTYPE_ARRAY = 3,
    CU_MEMORYTYPE_UNIFIED = 4
} CUmemorytype;

typedef struct CUDA_MEMCPY2D_st {
    size_t srcXInBytes, srcY;
    CUmemorytype srcMemoryType;
    const void *srcHost;
    CUdeviceptr srcDevice;
    CUarray srcArray;
    size_t srcPitch;

    size_t dstXInBytes, dstY;
    CUmemorytype dstMemoryType;
    void *dstHost;
    CUdeviceptr dstDevice;
    CUarray dstArray;
    size_t dstPitch;

    size_t WidthInBytes, Height;
} CUDA_MEMCPY2D;

typedef CUresult (__stdcall *PFN_cuCtxGetCurrent)(CUcontext *);
typedef CUresult (__stdcall *PFN_cuCtxGetDevice)(CUdevice *);
typedef CUresult (__stdcall *PFN_cuD3D11GetDevices)(unsigned int *, CUdevice *, unsigned int, ID3D11Device *, int);
typedef CUresult (__stdcall *PFN_cuD3D11GetDevice)(CUdevice *, IDXGIAdapter *);
typedef CUresult (__stdcall *PFN_cuGraphicsD3D11RegisterResource)(CUgraphicsResource *, ID3D11Resource *, unsigned int);
typedef CUresult (__stdcall *PFN_cuGraphicsMapResources)(unsigned int, CUgraphicsResource *, CUstream);
typedef CUresult (__stdcall *PFN_cuGraphicsSubResourceGetMappedArray)(CUarray *, CUgraphicsResource, unsigned int, unsigned int);
typedef CUresult (__stdcall *PFN_cuGraphicsUnmapResources)(unsigned int, CUgraphicsResource *, CUstream);
typedef CUresult (__stdcall *PFN_cuGraphicsUnregisterResource)(CUgraphicsResource);
typedef CUresult (__stdcall *PFN_cuMemcpy2D)(const CUDA_MEMCPY2D *);

typedef struct CudaApi {
    HMODULE module;
    PFN_cuCtxGetCurrent ctx_get_current;
    PFN_cuCtxGetDevice ctx_get_device;
    PFN_cuD3D11GetDevices d3d11_get_devices;
    PFN_cuD3D11GetDevice d3d11_get_device;
    PFN_cuGraphicsD3D11RegisterResource register_resource;
    PFN_cuGraphicsMapResources map_resources;
    PFN_cuGraphicsSubResourceGetMappedArray get_mapped_array;
    PFN_cuGraphicsUnmapResources unmap_resources;
    PFN_cuGraphicsUnregisterResource unregister_resource;
    PFN_cuMemcpy2D memcpy2d;
} CudaApi;

typedef struct Preview {
    HWND hwnd;
    UINT width, height;
    UINT client_width, client_height;
    ID3D11Device *device;
    ID3D11DeviceContext *context;
    IDXGISwapChain *swapchain;
    ID3D11RenderTargetView *rtv;
    ID3D11Texture2D *tex_y;
    ID3D11Texture2D *tex_uv;
    ID3D11ShaderResourceView *srv_y;
    ID3D11ShaderResourceView *srv_uv;
    ID3D11VertexShader *vs;
    ID3D11PixelShader *ps;
    ID3D11SamplerState *sampler;
    CUgraphicsResource cuda_y;
    CUgraphicsResource cuda_uv;
    CudaApi cuda;
    int quit;
    int key;
    char error[1024];
} Preview;

static char g_error[1024];

static void set_error(Preview *p, const char *where, HRESULT hr) {
    if (p) snprintf(p->error, sizeof(p->error), "%s failed (HRESULT=0x%08lx)", where, (unsigned long)hr);
    else snprintf(g_error, sizeof(g_error), "%s failed (HRESULT=0x%08lx)", where, (unsigned long)hr);
}

static int cuda_load(CudaApi *a, Preview *p) {
    memset(a, 0, sizeof(*a));
    a->module = LoadLibraryW(L"nvcuda.dll");
    if (!a->module) { snprintf(p->error, sizeof(p->error), "LoadLibrary(nvcuda.dll) failed: %lu", GetLastError()); return 0; }
#define LOAD_CUDA(field, name) do { a->field = (void *)GetProcAddress(a->module, name); if (!a->field) { snprintf(p->error, sizeof(p->error), "Missing CUDA driver symbol: %s", name); return 0; } } while (0)
    LOAD_CUDA(ctx_get_current, "cuCtxGetCurrent");
    LOAD_CUDA(ctx_get_device, "cuCtxGetDevice");
    LOAD_CUDA(d3d11_get_devices, "cuD3D11GetDevices");
    LOAD_CUDA(d3d11_get_device, "cuD3D11GetDevice");
    LOAD_CUDA(register_resource, "cuGraphicsD3D11RegisterResource");
    LOAD_CUDA(map_resources, "cuGraphicsMapResources");
    LOAD_CUDA(get_mapped_array, "cuGraphicsSubResourceGetMappedArray");
    LOAD_CUDA(unmap_resources, "cuGraphicsUnmapResources");
    LOAD_CUDA(unregister_resource, "cuGraphicsUnregisterResource");	

	LOAD_CUDA(memcpy2d, "cuMemcpy2D_v2");
#undef LOAD_CUDA
    return 1;
}

static void release_rtv(Preview *p) {
    if (p->rtv) { ID3D11RenderTargetView_Release(p->rtv); p->rtv = NULL; }
}

static int create_rtv(Preview *p) {
    ID3D11Texture2D *back = NULL;
    HRESULT hr = IDXGISwapChain_GetBuffer(p->swapchain, 0, &IID_ID3D11Texture2D, (void **)&back);
    if (FAILED(hr)) { set_error(p, "IDXGISwapChain::GetBuffer", hr); return 0; }
    hr = ID3D11Device_CreateRenderTargetView(p->device, (ID3D11Resource *)back, NULL, &p->rtv);
    ID3D11Texture2D_Release(back);
    if (FAILED(hr)) { set_error(p, "CreateRenderTargetView", hr); return 0; }
    return 1;
}

static int resize_swapchain(Preview *p, UINT w, UINT h) {
    if (!w || !h || !p->swapchain) return 1;
    release_rtv(p);
    HRESULT hr = IDXGISwapChain_ResizeBuffers(p->swapchain, 0, w, h, DXGI_FORMAT_UNKNOWN, 0);
    if (FAILED(hr)) { set_error(p, "ResizeBuffers", hr); return 0; }
    p->client_width = w; p->client_height = h;
    return create_rtv(p);
}

static LRESULT CALLBACK preview_wndproc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    Preview *p = (Preview *)GetWindowLongPtrW(hwnd, GWLP_USERDATA);
    if (msg == WM_NCCREATE) {
        CREATESTRUCTW *cs = (CREATESTRUCTW *)lp;
        p = (Preview *)cs->lpCreateParams;
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, (LONG_PTR)p);
    }
    if (p) {
        if (msg == WM_SIZE) {
            UINT w = LOWORD(lp), h = HIWORD(lp);
            if (w && h && p->swapchain) resize_swapchain(p, w, h);
            return 0;
        }
        if (msg == WM_KEYDOWN) {
            if (wp == 'Q' || wp == VK_ESCAPE) p->key = 'q';
            return 0;
        }
        if (msg == WM_CLOSE) { p->quit = 1; DestroyWindow(hwnd); return 0; }
        if (msg == WM_DESTROY) { p->quit = 1; PostQuitMessage(0); return 0; }
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

static int create_window(Preview *p, const wchar_t *title, UINT w, UINT h) {
    static int registered = 0;
    HINSTANCE inst = GetModuleHandleW(NULL);
    if (!registered) {
        WNDCLASSW wc;
        memset(&wc, 0, sizeof(wc));
        wc.lpfnWndProc = preview_wndproc;
        wc.hInstance = inst;
        wc.hCursor = LoadCursor(NULL, IDC_ARROW);
        wc.lpszClassName = L"CodeOverlayerCudaD3D11Preview";
        if (!RegisterClassW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS) {
            snprintf(p->error, sizeof(p->error), "RegisterClassW failed: %lu", GetLastError()); return 0;
        }
        registered = 1;
    }
    RECT r = {0, 0, (LONG)w, (LONG)h};
    AdjustWindowRect(&r, WS_OVERLAPPEDWINDOW, FALSE);
    p->hwnd = CreateWindowExW(0, L"CodeOverlayerCudaD3D11Preview", title,
        WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT,
        r.right-r.left, r.bottom-r.top, NULL, NULL, inst, p);
    if (!p->hwnd) { snprintf(p->error, sizeof(p->error), "CreateWindowExW failed: %lu", GetLastError()); return 0; }
    p->width = w; p->height = h; p->client_width = w; p->client_height = h;
    ShowWindow(p->hwnd, SW_SHOW);
    UpdateWindow(p->hwnd);
    return 1;
}

static int create_shaders(Preview *p) {
    static const char hlsl[] =
        "Texture2D<float> YTex : register(t0);"
        "Texture2D<float2> UVTex : register(t1);"
        "SamplerState Samp : register(s0);"
        "struct VOut { float4 pos:SV_Position; float2 uv:TEXCOORD0; };"
        "VOut VSMain(uint id:SV_VertexID) {"
        " float2 pos=float2((id==2)?3.0:-1.0,(id==1)?3.0:-1.0);"
        " VOut o; o.pos=float4(pos,0,1); o.uv=float2((pos.x+1)*0.5,1-(pos.y+1)*0.5); return o; }"
        "float4 PSMain(VOut i):SV_Target {"
        " float y=YTex.Sample(Samp,i.uv); float2 uv=UVTex.Sample(Samp,i.uv);"
        " float cb=uv.x-(128.0/255.0); float cr=uv.y-(128.0/255.0);"
        " float3 rgb=float3(y+1.402*cr, y-0.344136*cb-0.714136*cr, y+1.772*cb);"
        " return float4(saturate(rgb),1.0); }";
    ID3DBlob *vsb = NULL, *psb = NULL, *err = NULL;
    HRESULT hr = D3DCompile(hlsl, sizeof(hlsl)-1, NULL, NULL, NULL, "VSMain", "vs_4_0",
        D3DCOMPILE_ENABLE_STRICTNESS, 0, &vsb, &err);
    if (FAILED(hr)) {
        snprintf(p->error, sizeof(p->error), "D3DCompile VS failed: %s", err ? (char *)ID3D10Blob_GetBufferPointer(err) : "unknown");
        if (err) ID3D10Blob_Release(err); return 0;
    }
    hr = D3DCompile(hlsl, sizeof(hlsl)-1, NULL, NULL, NULL, "PSMain", "ps_4_0",
        D3DCOMPILE_ENABLE_STRICTNESS, 0, &psb, &err);
    if (FAILED(hr)) {
        snprintf(p->error, sizeof(p->error), "D3DCompile PS failed: %s", err ? (char *)ID3D10Blob_GetBufferPointer(err) : "unknown");
        if (err) ID3D10Blob_Release(err); ID3D10Blob_Release(vsb); return 0;
    }
    hr = ID3D11Device_CreateVertexShader(p->device, ID3D10Blob_GetBufferPointer(vsb),
        ID3D10Blob_GetBufferSize(vsb), NULL, &p->vs);
    if (SUCCEEDED(hr)) hr = ID3D11Device_CreatePixelShader(p->device,
        ID3D10Blob_GetBufferPointer(psb), ID3D10Blob_GetBufferSize(psb), NULL, &p->ps);
    ID3D10Blob_Release(vsb); ID3D10Blob_Release(psb);
    if (FAILED(hr)) { set_error(p, "CreateShader", hr); return 0; }
    D3D11_SAMPLER_DESC sd;
    memset(&sd, 0, sizeof(sd));
    sd.Filter = D3D11_FILTER_MIN_MAG_LINEAR_MIP_POINT;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_CLAMP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    hr = ID3D11Device_CreateSamplerState(p->device, &sd, &p->sampler);
    if (FAILED(hr)) { set_error(p, "CreateSamplerState", hr); return 0; }
    return 1;
}

static int create_shared_textures(Preview *p) {
    /* CUDA overwrites every pixel of both textures on each present.
       WRITE_DISCARD (2) lets the interop driver optimize this usage pattern. */
    D3D11_TEXTURE2D_DESC d;
    memset(&d, 0, sizeof(d));
    d.Width = p->width; d.Height = p->height; d.MipLevels = 1; d.ArraySize = 1;
    d.Format = DXGI_FORMAT_R8_UNORM; d.SampleDesc.Count = 1;
    d.Usage = D3D11_USAGE_DEFAULT; d.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    HRESULT hr = ID3D11Device_CreateTexture2D(p->device, &d, NULL, &p->tex_y);
    if (FAILED(hr)) { set_error(p, "CreateTexture2D(Y)", hr); return 0; }
    d.Width = p->width / 2; d.Height = p->height / 2; d.Format = DXGI_FORMAT_R8G8_UNORM;
    hr = ID3D11Device_CreateTexture2D(p->device, &d, NULL, &p->tex_uv);
    if (FAILED(hr)) { set_error(p, "CreateTexture2D(UV)", hr); return 0; }
    hr = ID3D11Device_CreateShaderResourceView(p->device, (ID3D11Resource *)p->tex_y, NULL, &p->srv_y);
    if (SUCCEEDED(hr)) hr = ID3D11Device_CreateShaderResourceView(p->device, (ID3D11Resource *)p->tex_uv, NULL, &p->srv_uv);
    if (FAILED(hr)) { set_error(p, "CreateShaderResourceView", hr); return 0; }
    CUresult cr = p->cuda.register_resource((CUgraphicsResource *)&p->cuda_y, (ID3D11Resource *)p->tex_y, 0u);
    if (cr != 0) {
        snprintf(p->error, sizeof(p->error), "cuGraphicsD3D11RegisterResource(Y) failed (CUresult=%d, w=%u, h=%u)", cr, p->width, p->height);
        return 0;
    }
    cr = p->cuda.register_resource((CUgraphicsResource *)&p->cuda_uv, (ID3D11Resource *)p->tex_uv, 0u);
    if (cr != 0) {
        snprintf(p->error, sizeof(p->error), "cuGraphicsD3D11RegisterResource(UV) failed (CUresult=%d)", cr);
        return 0;
    }
    return 1;
}

__declspec(dllexport) void *__cdecl co_preview_create(const wchar_t *title, int width, int height) {
    Preview *p = (Preview *)calloc(1, sizeof(Preview));
    if (!p) { snprintf(g_error, sizeof(g_error), "Out of memory"); return NULL; }
    if (!cuda_load(&p->cuda, p)) goto fail;
    CUcontext current = NULL; CUdevice current_dev = -1;
    if (p->cuda.ctx_get_current(&current) != 0 || !current) {
        snprintf(p->error, sizeof(p->error), "No current CUDA context on preview thread; call numba.cuda.synchronize() first"); goto fail;
    }
    if (p->cuda.ctx_get_device(&current_dev) != 0) {
        snprintf(p->error, sizeof(p->error), "cuCtxGetDevice failed"); goto fail;
    }
    if (!create_window(p, title, (UINT)width, (UINT)height)) goto fail;

    /* Select the DXGI adapter that belongs to the active Numba CUDA device.
       This avoids accidentally creating the D3D device on an Intel iGPU. */
    IDXGIFactory *factory = NULL;
    IDXGIAdapter *chosen_adapter = NULL;
    HRESULT hr = CreateDXGIFactory(&IID_IDXGIFactory, (void **)&factory);
    if (FAILED(hr)) { set_error(p, "CreateDXGIFactory", hr); goto fail; }
    for (UINT ai = 0; ; ++ai) {
        IDXGIAdapter *candidate = NULL;
        HRESULT ahr = IDXGIFactory_EnumAdapters(factory, ai, &candidate);
        if (ahr == DXGI_ERROR_NOT_FOUND) break;
        if (FAILED(ahr)) break;
        CUdevice adapter_cuda = -1;
        if (p->cuda.d3d11_get_device(&adapter_cuda, candidate) == 0 &&
            adapter_cuda == current_dev) {
            chosen_adapter = candidate;
            break;
        }
        IDXGIAdapter_Release(candidate);
    }
    IDXGIFactory_Release(factory);
    if (!chosen_adapter) {
        snprintf(p->error, sizeof(p->error),
            "No DXGI adapter maps to the active Numba CUDA device ordinal %d", current_dev);
        goto fail;
    }

    DXGI_SWAP_CHAIN_DESC scd;
    memset(&scd, 0, sizeof(scd));
    scd.BufferDesc.Width = (UINT)width; scd.BufferDesc.Height = (UINT)height;
    scd.BufferDesc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    scd.SampleDesc.Count = 1; scd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    scd.BufferCount = 2; scd.OutputWindow = p->hwnd;
    scd.Windowed = TRUE; scd.SwapEffect = DXGI_SWAP_EFFECT_DISCARD;
    D3D_FEATURE_LEVEL fl;
    hr = D3D11CreateDeviceAndSwapChain(chosen_adapter, D3D_DRIVER_TYPE_UNKNOWN, NULL,
        D3D11_CREATE_DEVICE_BGRA_SUPPORT, NULL, 0, D3D11_SDK_VERSION, &scd,
        &p->swapchain, &p->device, &fl, &p->context);
    IDXGIAdapter_Release(chosen_adapter);
    if (FAILED(hr)) { set_error(p, "D3D11CreateDeviceAndSwapChain(CUDA adapter)", hr); goto fail; }

    CUdevice d3d_cuda[8]; unsigned int count = 0;
    CUresult cr = p->cuda.d3d11_get_devices(&count, d3d_cuda, 8, p->device, 1);
    if (cr != 0 || count == 0) { snprintf(p->error, sizeof(p->error), "cuD3D11GetDevices failed (%d): no CUDA device for D3D11 adapter", cr); goto fail; }
    if (!create_rtv(p) || !create_shaders(p) || !create_shared_textures(p)) goto fail;
    ShowWindow(p->hwnd, SW_SHOW);
    return p;
fail:
    strncpy_s(g_error, sizeof(g_error), p->error[0] ? p->error : "Preview initialization failed", _TRUNCATE);
    /* use the common destructor after partial initialization */
    if (p->cuda_y && p->cuda.unregister_resource) p->cuda.unregister_resource(p->cuda_y);
    if (p->cuda_uv && p->cuda.unregister_resource) p->cuda.unregister_resource(p->cuda_uv);
    if (p->srv_y) ID3D11ShaderResourceView_Release(p->srv_y);
    if (p->srv_uv) ID3D11ShaderResourceView_Release(p->srv_uv);
    if (p->tex_y) ID3D11Texture2D_Release(p->tex_y);
    if (p->tex_uv) ID3D11Texture2D_Release(p->tex_uv);
    if (p->sampler) ID3D11SamplerState_Release(p->sampler);
    if (p->vs) ID3D11VertexShader_Release(p->vs);
    if (p->ps) ID3D11PixelShader_Release(p->ps);
    release_rtv(p);
    if (p->swapchain) IDXGISwapChain_Release(p->swapchain);
    if (p->context) ID3D11DeviceContext_Release(p->context);
    if (p->device) ID3D11Device_Release(p->device);
    if (p->hwnd) DestroyWindow(p->hwnd);
    if (p->cuda.module) FreeLibrary(p->cuda.module);
    free(p);
    return NULL;
}

__declspec(dllexport) int __cdecl co_preview_present(void *handle,
    unsigned long long y_ptr, int y_pitch, unsigned long long uv_ptr, int uv_pitch) {
    Preview *p = (Preview *)handle;
    if (!p || p->quit) return -1;
    if (!y_ptr || !uv_ptr || y_pitch < (int)p->width || uv_pitch < (int)p->width) {
        snprintf(p->error, sizeof(p->error), "Invalid CUDA NV12 pointer/pitch"); return -2;
    }
    CUgraphicsResource resources[2] = { p->cuda_y, p->cuda_uv };
    CUresult cr = p->cuda.map_resources(2, resources, NULL);
    if (cr != 0) { snprintf(p->error, sizeof(p->error), "cuGraphicsMapResources failed (%d)", cr); return -3; }
    CUarray ay = NULL, auv = NULL;
    cr = p->cuda.get_mapped_array(&ay, p->cuda_y, 0, 0);
    if (cr == 0) cr = p->cuda.get_mapped_array(&auv, p->cuda_uv, 0, 0);
    if (cr == 0) {
        CUDA_MEMCPY2D cp;
        memset(&cp, 0, sizeof(cp));
        cp.srcMemoryType = CU_MEMORYTYPE_DEVICE; cp.srcDevice = (CUdeviceptr)y_ptr;
        cp.srcPitch = (size_t)y_pitch; cp.dstMemoryType = CU_MEMORYTYPE_ARRAY; cp.dstArray = ay;
        cp.WidthInBytes = p->width; cp.Height = p->height;
        cr = p->cuda.memcpy2d(&cp);
        if (cr == 0) {
            memset(&cp, 0, sizeof(cp));
            cp.srcMemoryType = CU_MEMORYTYPE_DEVICE; cp.srcDevice = (CUdeviceptr)uv_ptr;
            cp.srcPitch = (size_t)uv_pitch; cp.dstMemoryType = CU_MEMORYTYPE_ARRAY; cp.dstArray = auv;
            cp.WidthInBytes = p->width; cp.Height = p->height / 2;
            cr = p->cuda.memcpy2d(&cp);
        }
    }
    CUresult unmap = p->cuda.unmap_resources(2, resources, NULL);
    if (cr != 0 || unmap != 0) {
        snprintf(p->error, sizeof(p->error), "CUDA D3D11 texture copy/unmap failed (copy=%d, unmap=%d)", cr, unmap);
        return -4;
    }
    ID3D11DeviceContext_OMSetRenderTargets(p->context, 1, &p->rtv, NULL);
    D3D11_VIEWPORT vp = {0};
    vp.Width = (FLOAT)p->client_width; vp.Height = (FLOAT)p->client_height; vp.MaxDepth = 1.0f;
    ID3D11DeviceContext_RSSetViewports(p->context, 1, &vp);
    ID3D11DeviceContext_IASetPrimitiveTopology(p->context, D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    ID3D11DeviceContext_VSSetShader(p->context, p->vs, NULL, 0);
    ID3D11DeviceContext_PSSetShader(p->context, p->ps, NULL, 0);
    ID3D11DeviceContext_PSSetShaderResources(p->context, 0, 1, &p->srv_y);
    ID3D11DeviceContext_PSSetShaderResources(p->context, 1, 1, &p->srv_uv);
    ID3D11DeviceContext_PSSetSamplers(p->context, 0, 1, &p->sampler);
    ID3D11DeviceContext_Draw(p->context, 3, 0);
    ID3D11ShaderResourceView *null_srvs[2] = {NULL, NULL};
    ID3D11DeviceContext_PSSetShaderResources(p->context, 0, 2, null_srvs);
    HRESULT hr = IDXGISwapChain_Present(p->swapchain, 0, 0);
    if (FAILED(hr)) { set_error(p, "IDXGISwapChain::Present", hr); return -5; }
    return 0;
}

__declspec(dllexport) int __cdecl co_preview_pump(void *handle) {
    Preview *p = (Preview *)handle;
    if (!p) return 'q';
    MSG msg;
    while (PeekMessageW(&msg, NULL, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_QUIT) p->quit = 1;
        TranslateMessage(&msg); DispatchMessageW(&msg);
    }
    int key = p->key; p->key = 0;
    if (p->quit) return 'q';
    return key;
}

__declspec(dllexport) const char *__cdecl co_preview_error(void *handle) {
    Preview *p = (Preview *)handle;
    return p ? p->error : g_error;
}

__declspec(dllexport) void __cdecl co_preview_destroy(void *handle) {
    Preview *p = (Preview *)handle;
    if (!p) return;
    if (p->cuda_y && p->cuda.unregister_resource) p->cuda.unregister_resource(p->cuda_y);
    if (p->cuda_uv && p->cuda.unregister_resource) p->cuda.unregister_resource(p->cuda_uv);
    if (p->srv_y) ID3D11ShaderResourceView_Release(p->srv_y);
    if (p->srv_uv) ID3D11ShaderResourceView_Release(p->srv_uv);
    if (p->tex_y) ID3D11Texture2D_Release(p->tex_y);
    if (p->tex_uv) ID3D11Texture2D_Release(p->tex_uv);
    if (p->sampler) ID3D11SamplerState_Release(p->sampler);
    if (p->vs) ID3D11VertexShader_Release(p->vs);
    if (p->ps) ID3D11PixelShader_Release(p->ps);
    release_rtv(p);
    if (p->swapchain) IDXGISwapChain_Release(p->swapchain);
    if (p->context) ID3D11DeviceContext_Release(p->context);
    if (p->device) ID3D11Device_Release(p->device);
    if (p->hwnd && IsWindow(p->hwnd)) DestroyWindow(p->hwnd);
    if (p->cuda.module) FreeLibrary(p->cuda.module);
    free(p);
}
