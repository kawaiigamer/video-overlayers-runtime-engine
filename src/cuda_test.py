import sys
import numpy as np
if not hasattr(np, "row_stack"):
    np.row_stack = np.vstack
import numba
from numba import cuda
from importlib.metadata import version

def CUDA_test():
    print("Python:", sys.executable)
    print("Numba:", numba.__version__)
    print("Numba-CUDA:", version("numba-cuda"))
    print("CUDA available:", cuda.is_available())
    if not cuda.is_available():
        print("CUDA detection:")
        try:
            cuda.detect()
        except Exception as exc:
            print(type(exc).__name__, exc)
        raise SystemExit("CUDA initialization failed")
    device = cuda.get_current_device()
    print("GPU:", device.name)
    print("Compute capability:", device.compute_capability)

    @cuda.jit
    def add_one(data):
        i = cuda.grid(1)
        if i < data.size:
            data[i] += 1

    host = np.arange(1024, dtype=np.int32)
    gpu = cuda.to_device(host)
    add_one[4, 256](gpu)
    cuda.synchronize()
    result = gpu.copy_to_host()
    print(f"CUDA KERNEL TEST: {'SUCCESS' if np.array_equal(result, host + 1) else 'FAILED'}")
    print("Result:", result[:10])


if __name__ == "__main__":
    CUDA_test()