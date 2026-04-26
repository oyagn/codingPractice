def threeSum(nums):
    nums.sort()

    record = []
    n = len(nums)

    # for i, val in enumerate(nums):
    i = 0
    while i < n-2:
        # if nums[i] == nums[i-1]:
        # 这里是为了确保 i-1 >0 ，不会出现负index
        if i > 0 and nums[i] == nums[i-1]:
            continue
        left = i+1
        right = n-1

        while left < right:
            sum = nums[i] + nums[left] + nums[right]
            if sum > 0:
                right -= 1
            elif sum < 0:
                left += 1
            else:
                record.append([nums[i], nums[left], nums[right]])

                # left += 1
                # right -= 1

                # while nums[left] == nums[left - 1]:
                #     left += 1
                # while nums[right] == nums[right + 1]:
                #     right += 1
                
                # so close! 但是的确需要保证在left和right去重的过程中不能交叉
                while left < right and nums[left] == nums[left - 1]:
                    left += 1
                while left < right and nums[right] == nums[right + 1]:
                    right += 1
                
                # 应该等去重完成之后，在给left right ++， 否则还是刚好停在最后一个重复位置
                left += 1
                right -= 1

    return record

# 如果是four sum呢？


