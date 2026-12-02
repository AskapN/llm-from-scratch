import torch
print("torch:", torch.__version__, "| CUDA build:", torch.version.cuda)
print("available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))
print("capability:", torch.cuda.get_device_capability(0))   # ожидаем (12, 0)
print("VRAM, GB:", round(torch.cuda.get_device_properties(0).total_memory/1e9, 1))
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", torch.isfinite((x @ x).float().sum()).item())