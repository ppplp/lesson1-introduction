import time
import torch


SHAPES = ((64, 1024, 1024), (128, 512, 512), (256, 256, 256))


def create_data(shape, device="cpu"):
    if not isinstance(shape, tuple) or len(shape) != 3 or any(size <= 0 for size in shape):
        raise ValueError("shape должен быть кортежем из трех положительных размеров")
    generator_device = device if device == "cpu" else "cuda"
    generator = torch.Generator(device=generator_device).manual_seed(42)
    a = torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
    b = torch.randn(shape, dtype=torch.float32, device=device, generator=generator)
    return a, b


def measure_time(operation, a, b, device="cpu", runs=3):
    if runs < 1:
        raise ValueError("runs должно быть положительным")
    with torch.no_grad():
        operation(a, b) 
        if device == "cuda":
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(runs):
                operation(a, b)
            end.record()
            torch.cuda.synchronize()
            return start.elapsed_time(end) / runs

        start_time = time.perf_counter()
        for _ in range(runs):
            operation(a, b)
        return (time.perf_counter() - start_time) * 1000 / runs


def compare_operations(runs=3):
    operations = (
        ("Матричное умножение", lambda a, b: torch.matmul(a, b)),
        ("Сложение", lambda a, b: a + b),
        ("Поэлементное умножение", lambda a, b: a * b),
        ("Транспонирование", lambda a, b: a.transpose(1, 2).contiguous()),
        ("Сумма элементов", lambda a, b: a.sum()),
    )
    has_cuda = torch.cuda.is_available()

    for shape in SHAPES:
        print(f"\\nРазмер батча: {shape}")
        a_cpu, b_cpu = create_data(shape, "cpu")
        if has_cuda:
            a_gpu, b_gpu = a_cpu.to("cuda"), b_cpu.to("cuda")

        print(f"{'Операция':<25} | {'CPU (мс)':>10} | {'GPU (мс)':>10} | {'Ускорение':>10}")
        print("-" * 67)
        for name, operation in operations:
            cpu_ms = measure_time(operation, a_cpu, b_cpu, "cpu", runs)
            if has_cuda:
                gpu_ms = measure_time(operation, a_gpu, b_gpu, "cuda", runs)
                speedup = cpu_ms / gpu_ms if gpu_ms > 0 else float("inf")
                print(f"{name:<25} | {cpu_ms:>10.2f} | {gpu_ms:>10.2f} | {speedup:>9.2f}x")
            else:
                print(f"{name:<25} | {cpu_ms:>10.2f} | {'N/A':>10} | {'N/A':>10}")

        if has_cuda:
            del a_gpu, b_gpu
            torch.cuda.empty_cache()
        del a_cpu, b_cpu

    if not has_cuda:
        print("\\nCUDA недоступна: приведены только измерения CPU.")


def main():
    compare_operations()


if __name__ == "__main__":
    main()

# Анализ результатов:
# 1. На GPU обычно лучше ускоряются ресурсоемкие параллельные операции, например матричное умножение.
# 2. Для небольших операций запуск CUDA-ядер и синхронизация могут занимать больше времени, чем сама операция на CPU.
# 3. При увеличении объема вычислений накладные расходы распределяются на большее число операций, поэтому ускорение часто возрастает.
# 4. Передача данных между RAM и видеопамятью занимает время; для честного сравнения отдельно учитывают вычисления и копирование данных.
