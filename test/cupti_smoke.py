"""Minimal CUDA workload for testing CUPTI kernel attribution.

Run directly:
    python test/cupti_smoke.py

Profile with Scalene (requires Volta+ GPU and a built CUPTI backend):
    scalene run --gpu -o /tmp/cupti-smoke.json test/cupti_smoke.py
"""

from __future__ import annotations

# Lines annotated below are intentionally simple so integration tests can check
# that kernel time lands on the matmul line rather than on imports.

def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this smoke test")

    device = torch.device("cuda")
    size = 2048
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    # CUPTI_CHUNK_A_TARGET_LINE — kernels launched here should be attributed here.
    for _ in range(5):
        c = a @ b
    torch.cuda.synchronize()
    print(c[0, 0].item())


if __name__ == "__main__":
    main()
