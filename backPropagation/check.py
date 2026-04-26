# --- 验证代码 ---
import math

# 设置使用双精度浮点数，因为数值微分对精度极其敏感
# 工业界做 gradcheck 必须用 float64
torch.set_default_dtype(torch.float64)

# 模拟 LLM 输入: batch=2, seq_len=4, hidden=8
input_tensor = torch.randn(2, 4, 8, requires_grad=True)
weight_tensor = torch.randn(16, 8, requires_grad=True)  # out=16, in=8
bias_tensor = torch.randn(16, requires_grad=True)

# 使用 PyTorch 提供的 gradcheck 工具
test_passed = torch.autograd.gradcheck(
    CustomLinear.apply, 
    (input_tensor, weight_tensor, bias_tensor), 
    eps=1e-6, 
    atol=1e-4
)

print(f"Gradient Check Passed: {test_passed}")