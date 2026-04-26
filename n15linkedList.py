# 约瑟夫环
class linkedNode:
    def __init__(self, val=0): # 强制初始化的时候不传入next，但是要有这个元素
        self.val = val
        self.next = None

# def JoeLoop(n):
#     nodes = []
#     for i in range(n):
#         nodes.append(linkedNode(i, l))

def joeloop(n, m):
    # 为什么需要prev，这是单向链表的痛点，你要删除节点3，不能直接删，否则节点4就丢了，要让节点2抓住节点4
    # 所以需要current+prev
    head = linkedNode(1)
    prev = head 
    # 类似31行的错误，要n+1才能实例化7个节点
    for i in range(2, n+1):
        # 很巧妙，这里prev是一个游标，首先用他生成下一个节点的实例（注意，只要调用类，就实例化了一个对象，变量不过是钩子）
        # 并且，对于任意数量节点的链表实例化，不能直接在类初始化的时候赋值next，而是在循环中用两个变量名用游标的方式赋值 
        prev.next = linkedNode(i)
        prev = prev.next
    prev.next = head

    # 开始踢人，只要圈里不止一个人，就继续报数
    current = head
    prev = current
    while current != current.next:
        # 注意这里为什么是2--m  (或者直接range(m-1)),因为移动m-1次，让current到达m的位置
        # 错错错，range(2,m), 这是左闭右开区间，所以只有2，只循环了一次，range（m-1）则是 0,1, 两次
        for _ in range(m-1):
            prev = current
            current = current.next
        # 前一个节点的next连到当前节点的next，跳过了当前节点
        prev.next = current.next
        print(f"出局的是：{current.val}号")
        # 移向下一个报数起点
        current = current.next
    return current.val

n = 7
m = 3
survivor = joeloop(n, m)
print(f"\n最后剩下的王者是：{survivor} 号")



