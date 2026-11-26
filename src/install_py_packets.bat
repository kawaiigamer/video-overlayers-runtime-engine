python -c "import sys; print('Current interpritator: ', sys.executable)"
python -m pip check
python -m pip install numpy opencv-python cv2-enumerate-cameras Pygments Pillow pygame-ce
python -m pip install -U "numba-cuda[cu12]"
python -m pip install "numpy>=2.0.0,<2.8" --force-reinstall --no-cache-dir
python -c "import cv2, numpy, numba; print(cv2.__version__, numpy.__version__, numba.__version__)"
python -c "from numba import cuda; print('cuda.is_available: ',cuda.is_available())"
::$env:NUMBA_ENABLE_CUDASIM=1 :: Это позволяет для включить симулятор CUDA в библиотеке Numba и разрабатывать и отлаживать GPU-код на обычном процессоре (CPU) без наличия видеокарты NVIDIA.
::$env:CUDA_LAUNCH_BLOCKING=1 ::Переводит выполнение всех операций CUDA на реальном GPU в синхронный (блокирующий) режим. Это главный инструмент для поиска точной строки кода, в которой происходит сбой.