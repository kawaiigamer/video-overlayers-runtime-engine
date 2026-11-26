python -m pip install -U "numba-cuda[cu12]"
python -c "from numba import cuda; print('cuda.is_available: ',cuda.is_available())"
python cuda_test.py
nvidia-smi
::$env:NUMBA_ENABLE_CUDASIM=1 :: Это позволяет для включить симулятор CUDA в библиотеке Numba и разрабатывать и отлаживать GPU-код на обычном процессоре (CPU) без наличия видеокарты NVIDIA.
::$env:CUDA_LAUNCH_BLOCKING=1 ::Переводит выполнение всех операций CUDA на реальном GPU в синхронный (блокирующий) режим. Это главный инструмент для поиска точной строки кода, в которой происходит сбой.