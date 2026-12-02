import torch, time

def bench(n=4096, dtype=torch.bfloat16, iters=50):
    a = torch.randn(n, n, device="cuda", dtype=dtype)
    b = torch.randn(n, n, device="cuda", dtype=dtype)
    for _ in range(10):          # warmup: прогрев ядер и кэшей
        c = a @ b
    torch.cuda.synchronize()     # GPU асинхронен: без этого замер врёт
    t0 = time.perf_counter()
    for _ in range(iters):
        c = a @ b
    torch.cuda.synchronize()
    dt = (time.perf_counter() - t0) / iters
    tflops = 2 * n**3 / dt / 1e12   # матричное умножение = 2*n^3 операций
    print(f"{str(dtype):16s} n={n}  {dt*1e3:7.2f} ms  {tflops:6.1f} TFLOPS")

print(torch.cuda.get_device_name(0))
for dt in (torch.bfloat16, torch.float16, torch.float32):
    bench(4096, dt)

torch.cuda.reset_peak_memory_stats()
bench(8192, torch.bfloat16, iters=20)
print("peak VRAM, GB:", round(torch.cuda.max_memory_allocated() / 1e9, 2))