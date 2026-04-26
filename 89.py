class Solution:
    def canPartion(self, nums)->bool:
        total = sum(nums) # 先计算总和
        if total%2 != 0:
            return False
        target = total//2
        # 优化后，只需要两行矩阵存储状态
        dp = [[False]*(target+1) for _ in range(2)]
        dp[0][0] = True
        for i in range(1, len(nums)):
            for j in range(target+1):
                # 但是注意，i % 2， 
                dp[i][j] = dp[i-1][j] # 如果不选第i个数字，直接继承之前的结果
                
                if j > nums[i-1]: # 如果当前元素不超过目标和，为什么，因为这是选择当前元素的分支，所以当前元素必须小于等于目标
                    dp[i][j] = dp[i][j] or dp[i-1][j - nums[i-1]]
                dp[0][:] = dp[1][:]  # 将第二行，当前行的计算结果，复制到第一行
        
        return dp[1][target]





if __name__ == "__main__":
    import sys
    nums = list(map(int, input().split()))
    s = Solution()
    print(True if s.canPartion(nums) else False)