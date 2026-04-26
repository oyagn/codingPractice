def lngstPalindrome(s):
    def expandAroundCenter(left, right):
        while left >= 0 and right < len(s) and s[left] == s[right]:
            left -= 1
            right += 1
        return right - left - 1 # 返回当前回文串长度, 为啥是-1？
        # 因为判断逻辑是，当本次左右相同之后，在加2，但是这两位已经不是相同的了。原本是right - left +1, 再-2，正好
    
    # max_len = 0
    # for i in range(len(s)+1):
    # 。。。。

    #     # 根据两种情况的长度先判断并更新最大长度
    #     max_len = max(max_len, max(odd_len, even_len))

    # 区别是什么？如果你只记录max_len, 循环结束了你就丢失了center，怎么找到开头结尾？相反，记录开头结尾，也就记录了长度
    start = end = 0
    for i in range(len(s)+1):
        # 假设是奇数长度的string，则从当前index i 出发，得到left，right
        # left = i-1
        # right = i+1
        odd_len = expandAroundCenter(i-1, i+1)

        # 假设是偶数长度的string
        # left = i
        # right = i+1
        even_len = expandAroundCenter(i, i+1)

        # 根据两种情况的长度先判断最大长度，并根据当前最大长度更新
        max_len = max(odd_len, even_len)

        if max_len > end - start:
            # 这个在纸上写一下就归纳出来了
            end = i + max_len//2
            start = i - (max_len-1)//2










    
