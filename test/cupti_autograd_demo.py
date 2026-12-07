"""Small eager-CUDA example for Scalene's opt-in backward source attribution.

python -m scalene run --gpu --no-gpu-pm --gpu-attribution torch \
    --no-memory --no-stacks -o autograd-demo.json test/cupti_autograd_demo.py
"""

import torch


def train_step(x, a, b):
    one = x @ a
    two = x @ b
    (one.sum() + two.sum()).backward()
    a.grad = None
    b.grad = None


def main():
    if not torch.cuda.is_available():
        raise SystemExit("This example requires a CUDA GPU")
    torch.set_num_threads(1)
    x = torch.randn(256, 256, device="cuda")
    a = torch.randn(256, 256, device="cuda", requires_grad=True)
    b = torch.randn(256, 256, device="cuda", requires_grad=True)
    for _ in range(10):
        train_step(x, a, b)
    torch.cuda.synchronize()
    print("Completed ten steps with two independent forward matmuls and backward")


if __name__ == "__main__":
    main()
