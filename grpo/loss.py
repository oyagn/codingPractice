import torch
import torch.nn.functional as F

def compute_grpo_loss(
    current_logprobs: torch.Tensor,  # [B, G, L] 当前模型正在生成的 token 概率对数
    old_logprobs: torch.Tensor,      # [B, G, L] 采样时旧模型的 token 概率对数
    ref_logprobs: torch.Tensor,      # [B, G, L] 原始参考模型的 token 概率对数
    rewards: torch.Tensor,           # [B, G]    环境/规则给出的标量奖励
    epsilon: float = 0.2,            # PPO 的截断超参数
    beta: float = 0.01               # KL 散度惩罚系数
):
    """
    B: Batch Size (有几个不同的问题/Prompt)
    G: Group Size (每个问题采样了几个不同的回答，比如 G=4 或 G=8)
    L: Sequence Length (回答的长度)
    """
    B, G, L = current_logprobs.shape

    # ==========================================
    # 1. 魔法发生的地方：Group 内部相对优势计算 (取代 Critic)
    # ==========================================
    # 沿着 G 这个维度计算均值和标准差
    mean_rewards = rewards.mean(dim=1, keepdim=True) # [B, 1]
    std_rewards = rewards.std(dim=1, unbiased=False, keepdim=True)   # [B, 1]

    # 加一个极小值防止除以 0 导致 Nan
    std_rewards = torch.clamp(std_rewards, min=1e-4)

    # 计算 Advantage（优势）：我比同组的兄弟们强多少？
    advantages = (rewards - mean_rewards) / std_rewards # [B, G]
    
    # 为什么要扩展到 L？因为一个回答的最终得分，要分配给生成这个回答的每一步动作（Token）
    # 在这个简化的 GRPO 中，我们给每一个 token 赋予相同的句子级别 advantage
    advantages = advantages.unsqueeze(-1).expand(-1, -1, L) # [B, G, L]

    # 就是说，GRPO中，一个response中每一个token的advantage，都被设置成和总体的advantage一样。
    """
        扩展维度里的数据到底是什么？简单直接的回答：
        扩展出来的数据，就是把原来那个唯一的 Advantage（优势分），一模一样地“复制”了 $L$ 份。
        为什么这么做（业务逻辑）？在 GRPO 中，系统是通过“最后的结果是否正确”来打分的。
        比如，模型写了一段 100 个 Token 的代码，最后跑通了，系统给了这整个回答一个 Advantage = 2.5。
        但是，我们的 PPO Loss 是作用在每一个 Token 的生成概率上的（针对每一个词算 Ratio）。
        所以，我们要把这 2.5 分“平摊”给这句话里的每一个词。模型默认：既然这 100 个词组合起来跑通了，
        那我就认为这 100 个词每一个都棒极了，每个词的动作奖励都是 2.5。


        在物理内存（GPU 显存）中，张量其实是一维线性排列的连续数据。
        上面那个例子中，物理内存里从头到尾其实就只存了两个数字：[2.5, -1.2]
        那么，当张量变成 [1, 2, 3] 的形状时，GPU 是怎么读出 [2.5, 2.5, 2.5] 的呢？
        答案是：expand 把最后一个维度（$L$ 维度）的读取步长（Stride）设置成了 0！
    """

    # ==========================================
    # 2. PPO 祖传手艺：重要性采样 Ratio 与截断 Surrogate Loss
    # ==========================================
    # exp(log(p_current) - log(p_old)) = p_current / p_old
    ratios = torch.exp(current_logprobs - old_logprobs) # [B, G, L]

    # min 比较中的第一项
    surr1 = ratios * advantages
    # clamp 限制了模型每一步更新的幅度不要太大 (1-epsilon 到 1+epsilon 之间)
    surr2 = torch.clamp(ratios, 1.0 - epsilon, 1.0 + epsilon) * advantages
    
    # 取 min 的原因：
    # 如果 advantage > 0，我们鼓励 ratio 变大，但不要超过 1+eps (见好就收)
    # 如果 advantage < 0，我们惩罚 ratio 变小，但不要低于 1-eps (别太自暴自弃)
    # 加负号是因为 PyTorch 优化器默认是梯度下降 (Minimize)，而我们要最大化奖励
    policy_loss = -torch.min(surr1, surr2).mean()

    """
        我开始在疑问，为什么两个loss 都有mean？
        显然，mean对应期望。而期望可以拆开，所以两项分别期望，在合起来。

        第二，怎么能对全部元素平均呢？
        当你在代码中直接写 .mean() 而不加任何参数时，PyTorch 会把这个多维矩阵中“所有”的元素全部加起来，
        然后除以元素的“总个数”，最终缩成唯一的一个标量
            首先这是pytorch的要求，backward（） 要求一定要是标量才能运行
            其次，去看GRPO的原始LOSS公式，分别对应三个运算： 期望运算，对G求平均，以及对所有输出token o_i 求平均。
            正好mean的三个维度是，B，G，L
    """

    # ==========================================
    # 3. 护航编队：KL 散度惩罚
    # ==========================================
    # 我们希望现在的策略不要偏离最初始的 Reference 模型太远，防止把模型“训崩了”（比如开始说胡话只为了骗奖励）
    # 这里使用的是 DeepSeek 论文中推荐的无偏 KL 估计器
    # KL = (p_ref / p_current) - log(p_ref / p_current) - 1
    
    log_diff = ref_logprobs - current_logprobs
    # 原始论文中 KL 散度的计算公式
    kl_div = torch.exp(log_diff) - log_diff - 1.0 # [B, G, L]
    
    kl_loss = kl_div.mean()

    # ==========================================
    # 4. 终极 Loss 合体
    # ==========================================
    loss = policy_loss + beta * kl_loss

    return loss, policy_loss, kl_loss