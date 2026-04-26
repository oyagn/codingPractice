import torch
import torch.nn.functional as F


"""
    总结
Prompt 并没有在计算时被忽略，如果不看 Prompt，模型就不知道上下文，算出来的 Response 概率就是错的。

它是作为上下文参与了前向传播，并且模型也“顺手”算出了 Prompt 内部词与词之间的预测概率。

但在最后，我们用张量切片（Tensor Slicing），就像用剪刀剪裁照片一样，
把前面那段我们不需要优化的 LogProb 喀嚓一刀剪掉了，只把属于 Response 长度的那一段张量交给了 GRPO 的 Loss 函数。
"""

# 一个简易实现，如何在已知输出的情况下如何通过teaching forcing的方式一次性输出所有概率？

def get_logprobs(model, prompts, responses):
    """
    假设 prompt 长度为 4: ["1", "+", "1", "="]
    假设 response 长度为 2: ["2", "<EOS>"]
    """
    # 1. 拼接！把 Prompt 和 Response 拼成一个完整的长句子
    # full_seq: ["1", "+", "1", "=", "2", "<EOS>"] (总长度 = 6)
    full_seq = torch.cat([prompts, responses], dim=1) 
    prompt_len = prompts.shape[1]  # prompt_len = 4
    
    # 2. 一次性前向传播！(极其高效，没有 for 循环)
    # 因为有 Causal Mask (下三角掩码)，算 "=" 的时候，模型绝对看不到 "2"
    # logits 形状: [Batch, 6, Vocab_Size]
    logits = model(full_seq) 
    
    # 3. 错位对齐 (Shift) —— 这是语言模型的核心灵魂
    # 输入的第 t 个词，预测的是第 t+1 个词
    # 输入 X: ["1", "+", "1", "=", "2"]     (砍掉最后一个词)
    # 目标 Y: ["+", "1", "=", "2", "<EOS>"] (砍掉第一个词)
    shift_logits = logits[:, :-1, :]  # 预测输出
    shift_labels = full_seq[:, 1:]    # 真实目标
    
    # 4. 计算所有 Token 的 LogProb
    # log_softmax 将 logits 变为 log 概率分布
    log_probs_dist = F.log_softmax(shift_logits, dim=-1)
    
    # gather 操作：就像查字典，只把目标词 (shift_labels) 对应的概率提取出来
    # all_logprobs 长度为 5
    all_logprobs = torch.gather(log_probs_dist, dim=2, index=shift_labels.unsqueeze(2)).squeeze(2)
    
    # ==========================================
    # 5. 见证奇迹的时刻：如何忽略 Prompt？
    # ==========================================
    # all_logprobs 里面包含了 5 个值：
    # idx 0: 用 "1" 预测 "+" 的对数概率     <-- 这是 Prompt 的内部结构，我们不关心！
    # idx 1: 用 "+" 预测 "1" 的对数概率     <-- 不关心！
    # idx 2: 用 "1" 预测 "=" 的对数概率     <-- 不关心！
    # idx 3: 用 "=" 预测 "2" 的对数概率     <-- 重点！这是 Response 的第一个词
    # idx 4: 用 "2" 预测 "<EOS>" 的对数概率 <-- 重点！这是 Response 的最后一个词
    
    # 想要忽略 Prompt，只需要一行简单的切片：
    # 因为 shift 操作错位了 1 格，所以我们要切掉前面 prompt_len - 1 个元素
    response_logprobs = all_logprobs[:, prompt_len - 1:]
    
    # 最终返回的 response_logprobs 长度刚好是 2，完美对应 Response！
    return response_logprobs