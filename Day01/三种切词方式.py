import jieba

def dm01():
    content="华南理工大学是位于广东省内的一所985高校，地理位置优渥，环境宜人（果真吗？）。欢迎各位同学报考"

    list1=jieba.lcut(content,cut_all=True)
    print("全模式：",list1)

    list2=jieba.lcut(content,cut_all=False)
    print("精确模式：",list2)

    list3=jieba.lcut_for_search(content)
    print("搜索引擎模式：",list3)


def dm02():
    content="华南理工大学是位于广东省内的一所985高校，地理位置优渥，环境宜人（果真吗？）。欢迎各位同学报考"
    jieba.load_userdict('./data/Dict.txt')

    list1=jieba.lcut(content,cut_all=False)
    print("模式：",list1)

if __name__=="__main__":
    dm02()