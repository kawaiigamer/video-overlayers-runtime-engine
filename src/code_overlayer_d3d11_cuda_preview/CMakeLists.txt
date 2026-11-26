
cmake_minimum_required(VERSION 3.20)
project(code_overlayer_d3d11_cuda_preview C)

if(NOT WIN32)
    message(FATAL_ERROR "This native preview bridge currently targets Windows only.")
endif()

add_library(co_d3d11_cuda_preview SHARED co_d3d11_cuda_preview.c)
target_compile_options(co_d3d11_cuda_preview PRIVATE /W4 /O2)
target_link_libraries(co_d3d11_cuda_preview PRIVATE d3d11 dxgi dxguid d3dcompiler user32)
set_target_properties(co_d3d11_cuda_preview PROPERTIES
    C_STANDARD 11
    C_STANDARD_REQUIRED YES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
    LIBRARY_OUTPUT_DIRECTORY_RELEASE "${CMAKE_CURRENT_SOURCE_DIR}"
)
