# 所谓的利用数组本身作为hash表，输入是元素的数值，输出是数组的index，这是一个现成的映射，前提是范围是一致的
# 而标记的方法就是把index对应位置的元素设置为相反数。
# 避免相反数影响index计算的办法就是绝对值
def findDisappear(nums,n):
    for num in nums:
        if num > 0 and num <=n :
            index = abs(num) -1 # 用num这个数值计算得到index这个下表
            nums[index] = -nums[index]
    result = []
    for i in range(n):
        if nums[i] > 0: #说明这个index i 对应的元素没出现过
            result.append(i+1)
    return result