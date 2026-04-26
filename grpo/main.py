import torch
from torch.optim import AdamW

# 假设我们已经有了以下组件：
# actor_model: 当前正在训练的大模型（策略模型）
# ref_model: 原始的参考大模型（冻结参数，只读，用来防止 actor 走火入魔）
# optimizer: 优化器
# compute_grpo_loss: 刚才我们手写的那一段核心 Loss 函数

def rule_based_reward_function(prompts, responses):
    """
    【可验证奖励 (Verifiable Reward) 的灵魂】
    这里没有任何神经网络 Critic 模型！全靠硬编码的规则来打分。
    """
    rewards = []
    for prompt, response in zip(prompts, responses):
        score = 0.0
        # 规则 1：格式分（比如要求必须把答案放在 \boxed{} 里）
        if "\\boxed{" in response:
            score += 1.0
            
        # 规则 2：正确性分（提取 \boxed{} 里的内容，和标准答案比对）, 具体的函数这里没有实现哈
        extracted_answer = extract_answer(response)
        ground_truth = get_ground_truth(prompt)
        if extracted_answer == ground_truth:
            score += 10.0 # 算对了给大分
            
        rewards.append(score)
    return torch.tensor(rewards, dtype=torch.float32)

def train_grpo_step(prompts, G=8):
    """
    执行一次完整的 GRPO 训练步
    prompts: 一个 Batch 的问题，比如包含 4 道奥数题 (B=4)
    G: Group Size，每道题生成 8 个不同的回答
    """
    B = len(prompts)
    
    # ==========================================
    # 阶段一：Rollout (闭卷考试阶段，不算梯度，省显存)
    # ==========================================
    actor_model.eval() # 切换到评估模式，准备生成
    
    with torch.no_grad(): # 绝对不能记录梯度！
        # 1. 给每道题复制 G 份
        # prompts 从 ["1+1=?", "2+2=?"] 变成 ["1+1=?", "1+1=?", ..., "2+2=?", "2+2=?", ...]
        duplicated_prompts = [p for p in prompts for _ in range(G)] 
        
        # 2. 模型开始做题（开启采样模式，温度 temp > 0，保证每次生成的都不一样）
        # responses 长度为 B * G
        responses = actor_model.generate(duplicated_prompts, temperature=0.7, max_tokens=512)
        
        # 3. 计算 Reference 模型的概率分布 (用作 KL 散度的锚点)
        # 这一步只要算概率，不用再生成文本了，直接把文本喂进去算 logits
        # 为什么要算logprob呢？从数学等效性上，对原本loss function的比值取对数，就是这两个logprob相减。然后在LOSS 计算中torch.exp变回来
        """
            从计算原理上讲，模型不仅更容易给出 LogProb（对数概率），而且在很多情况下，它根本“不敢”给出原始的 Prob（概率）

            1. 存储原理上：致命的 FP16 精度限制与“下溢出 (Underflow)”现在的大模型（如 DeepSeek, LLaMA）为了省显存，
            推理和训练都是在 FP16 (半精度浮点数) 或 BF16 下进行的。FP16 能表示的最小正数大约是 $6 \times 10^{-5}$（即 0.00006）。
            如果是原始概率 $p$：假设模型在生成某个生僻字时，极其不自信，给出的真实概率是 $10^{-7}$。但在 FP16 的世界里，这个数字太小了，
            显卡会直接把它截断成 $0.0$。灾难发生：如果 $p_{old} = 0.0$，你去算 Ratio = $p_{current} / 0.0$，直接除以零报错（NaN）。
            即使你去算 $\log(0.0)$，也会得到负无穷大（-Infinity）。LogProb 的救赎：
            如果我们在对数空间里看，$10^{-7}$ 的对数概率 $\ln(10^{-7})$ 大约是 -16.11。-16.11 是一个极其健康的、在 FP16 范围里绝对安全的正常数字！

            2. 模型机制上：
            神经网络的最后一层，输出既不是概率也不是对数概率，而是没有归一化的logits得分（怎么理解？），需要进一步softmax 得到概率p，然后取对数

                首先，我们平时说，LLM最终输出对词表中每个词的概率得分。这里的logit得分，就是没有归一化的，原始的能量的饭呢，范围时-inf-inf, 
            。。。。
        """


        ref_logprobs = ref_model.get_logprobs(duplicated_prompts, responses)
        
        # 4. 记录 Actor 生成这些答案时的原始概率 (旧策略的概率)
        old_logprobs = actor_model.get_logprobs(duplicated_prompts, responses)

    # ==========================================
    # 阶段二：Verification (阅卷老师打分阶段)
    # ==========================================
    # 这一步发生在 CPU 或者外部沙箱环境（比如真的去跑一下生成的 Python 代码）
    # rewards 形状: [B * G]
    rewards = rule_based_reward_function(duplicated_prompts, responses)
    
    # 把一维的奖励 reshape 成 [B, G]，方便后续算组内平均
    rewards = rewards.view(B, G)
    
    # ==========================================
    # 阶段三：Update (考后复盘阶段，真正的 Off-policy 威力)
    # ==========================================
    actor_model.train() 
    
    # 工业界常识：对同一批 Rollout 数据，我们会重复更新 2 到 4 轮 (PPO Epochs)
    # 在极大规模训练中（如 DeepSeek-R1），可能会设置 mu = 1 (即1轮)，或者引入严格的 Mini-batch
    num_update_epochs = 3 
    
    for epoch in range(num_update_epochs):
        # 注意：在真实的分布式训练中，这里还会把 B*G 条数据打乱，
        # 切分成更小的 Mini-batch 进行更新，这里为了演示清晰省略了 batch 划分。
        
        optimizer.zero_grad() 
        
        # 1. 核心变化发生在这里！
        # 随着 epoch 增加，actor_model 的参数在上一轮 backward() 中已经改变了！
        # 所以，在第 2 轮、第 3 轮时，算出来的 current_logprobs 会和第 1 轮不一样！
        current_logprobs = actor_model.get_logprobs(duplicated_prompts, responses)
        
        current_logprobs = current_logprobs.view(B, G, -1)
        # old_logprobs 永远不变！它就像一张刻录好的光盘，记录着模型当初做题时的状态。
        old_logprobs = old_logprobs.view(B, G, -1) 
        ref_logprobs = ref_logprobs.view(B, G, -1)
        
        # 2. 召唤 Loss 函数
        loss, policy_loss, kl_loss = compute_grpo_loss(
            current_logprobs=current_logprobs,
            old_logprobs=old_logprobs,
            ref_logprobs=ref_logprobs,
            rewards=rewards
        )
        
        # 3. 反向传播与参数更新
        loss.backward()
        optimizer.step()
        
        print(f"Epoch {epoch+1}: Policy Loss = {policy_loss.item():.4f}")



"""
2. 随着 Epoch 增加，发生了什么？（Clip 的封神时刻）这段看似简单的 for 循环，完美解释了我们为什么要煞费苦心地计算 $\frac{\pi_\theta}{\pi_{\theta_{old}}}$ 
以及为什么要加上那把 clamp(..., 1-eps, 1+eps) 的安全锁。我们假设 epsilon = 0.2（截断区间为 $0.8 \sim 1.2$），并且模型生成了一个非常惊艳的回答（高分，Advantage > 0）。

第 1 轮更新 (Epoch 1)：小心翼翼的试探此时，当前模型 $\pi_\theta$ 几乎等于做题时的模型 $\pi_{\theta_{old}}$。Ratio $\approx$ 1.0。模型计算梯度，朝着“以后多生成这种好回答”的方向，迈出了结实的一步。模型参数更新了。

第 2 轮更新 (Epoch 2)：吃到甜头因为参数变了，当前模型 $\pi_\theta$ 生成这个好回答的概率变大了！current_logprobs 变大，old_logprobs 不变。Ratio 变成了 1.1（意思是现在生成这个答案的概率比当初提高了 10%）。
1.1 还在安全区间 $[0.8, 1.2]$ 内，没有触发截断。模型继续贪婪地朝着这个方向又迈出了一步。参数再次更新。

第 3 轮更新 (Epoch 3)：悬崖勒马（Clip 生效）模型参数又变了，现在模型极其偏爱这个回答。Ratio 飙升到了 1.3（超出了 1.2 的限制）。触发截断！ 
clip(1.3, 0.8, 1.2) 强行把 Ratio 按在了 1.2。这时由于 $1.2 \times \text{Advantage}$ 成了一个常数，它对这部分参数的梯度直接变成了 0！
物理意义： 算法在警告模型：“行了行了，我知道这个答案很好，你也学得差不多了。不要再榨取这条数据的价值了，再学下去你会对这条数据过拟合，变成只会背题的书呆子！”
"""