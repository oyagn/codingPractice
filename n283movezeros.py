# 思路很简单啊，不要去考虑0，而是考虑非0，把所有非0元素领出来排到最左边就OK
def movezero(nums):
    left = 0
    for i in nums:
        if i != 0:
            nums[left] = i
            # 在这里你疑惑了：我怎么知道遍历结束之后，nums应该补充多少个0？
            # 用left指针记录啊
            left +=1
    # nums[left+1:] = 0
    # 不+1，最后一次循环已经+1了。目前的left作为index就是第一个0的位置,且python不能直接给一整段赋一个值
    nums[left:] = [0]*(len(nums) - left) 
    # left 作为index，0-（index-1）是index个数的元素，也就是index左侧一共index个元素，右侧一共（总个数）-（左侧个数）

# 但是还是交换更好，不用在复写0了
def swap(nums):
    left = 0
    right = 0
    # 仔细想，下面这种办法只能说如果第一个元素是0，可以一直移动到最后
    # while right < len(nums):
    #     if nums[left] == 0:
    #         nums[left], nums[right] = nums[right], nums[left]
    #         left +=1
    # 反过来思考一下，其实right！= 0，就交换.
    # 为什么这样就行？left 对应是当前左侧数组最后一个非零元素，也是修改发生位置。right则是遍历的指针，实际上也是双指针
    # 并且绝不会出现交换覆盖数值的情况，因为right一定在left右侧，而right遇到的每个非零元素都被交换了
    while right < len(nums):
        if nums[right] !=0:
            nums[left], nums[right] = nums[right], nums[left]
            left +=1


