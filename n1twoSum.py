def twoSum(nums, target):
    num_map = {}
    for i, num in enumerate(nums):
        complete = target - num
        # 如果找到了已经注册的互补数，就直接返回下标对；没有则注册
        if complete in num_map:
            return [num_map[complete], i]
        num_map[num] = i
    return [] # 注意没找到要返回空
