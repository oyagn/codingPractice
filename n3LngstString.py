def lngstString(s):
    # 用来存储未重复的字符串
    char_set = set()
    left = 0
    max_len = 0
    n = len(s)

    for right in range(n):
        while s[right] in char_set:
            char_set.remove(left)
            left += 1
        char_set.add(s[right])
        max_len = max( (right - left + 1), max_len)
    
    return max_len

