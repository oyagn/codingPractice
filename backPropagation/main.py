import torch

class CustomLinear(torch.autograd.Function):
    
    @staticmethod
    def forward(ctx, input, weight, bias=None):
        # 1. 保存反向传播需要的变量 (仅保存需要的，以节省显存)
        ctx.save_for_backward(input, weight, bias)
        
        # 2. 前向计算: Y = X @ W^T + b
        output = input.matmul(weight.t())
        if bias is not None:
            output += bias
            
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # 1. 取出前向传播保存的变量
        input, weight, bias = ctx.saved_tensors
        
        # 初始化梯度为 None
        grad_input = grad_weight = grad_bias = None
        
        # 获取输入维度信息 (针对 LLM 常用的 3D Tensor: [batch, seq_len, dim])
        # 将 input 和 grad_output 展平为 2D 矩阵进行统一计算，保证通用性
        input_flat = input.reshape(-1, input.shape[-1])
        grad_output_flat = grad_output.reshape(-1, grad_output.shape[-1])

        # 2. 按需计算梯度 (工业界极看重这点，避免无用功)
        
        # 求解输入梯度: dL/dX = dL/dY @ W
        if ctx.needs_input_grad[0]:
            grad_input = grad_output.matmul(weight)
            
        # 求解权重梯度: dL/dW = (dL/dY)^T @ X
        if ctx.needs_input_grad[1]:
            grad_weight = grad_output_flat.t().matmul(input_flat)
            
        # 求解偏置梯度: dL/db = sum(dL/dY)
        if bias is not None and ctx.needs_input_grad[2]:
            # 对除了最后一维(hidden_dim)之外的所有维度求和
            # 例如 3D Tensor [batch, seq_len, hidden_dim]，就在第 0 和 1 维上求和
            dims_to_sum = tuple(range(grad_output.dim() - 1))
            grad_bias = grad_output.sum(dim=dims_to_sum)

        # 返回的梯度顺序必须与 forward 的输入参数顺序完全一致
        return grad_input, grad_weight, grad_bias

# 封装为 `nn.Module`，方便在模型中使用
class MyLinearLayer(torch.nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = torch.nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = torch.nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            torch.nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input):
        # 调用自定义的 Function
        return CustomLinear.apply(input, self.weight, self.bias)