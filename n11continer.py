def maxContainer(heights):
    n = len(heights)
    # heights.sort()
    left = 0
    right = n-1
    max_area = 0

    # # 这样就失去双指针的意义了，这是n方的复杂度了
    # for i in range(n):
    #     right = n - i
    #     while left < right:
    #         current = heights[left] * (right - left)
    #         if current > max:
    #             max = current

    while left < right:
        current_area = min(heights[left], heights[right]) * (right - left)
        # if current > max:
        #     max = current
        max_area = max(max_area, current_area)
        
        if heights[left] < heights[right]:
            left += 1
        else:
            right -= 1
    
    return max

# 我开始的想法，固定右边，遍历另一边，然后右边左移动一位，实际上复杂度是n^2/2,相当于一个矩形对角切
# 但是这里的解答，减枝
