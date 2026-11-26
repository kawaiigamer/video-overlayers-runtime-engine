from typing import Callable, Any


def run_test_seq(test_func: Callable, count: int):
    for i in range(count):
        print(f"\n\n----------- TEST #{i}  -----------\n\n")
        test_func()
