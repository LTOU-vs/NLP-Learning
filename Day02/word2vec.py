import floret
import jieba
import os

def dm01():
    model=floret.train_supervised('./data/wh02ad')

    model.save_model('./model/wh02ad_model.bin')
    print('模型训练完毕')

def dm02():
    model=floret.load_model('./model/wh02ad_model.bin')

    results=model.get_nearest_neighbors('people')
    print(f'type: {type(results)}')  # Numpy数组
    print(f'results: {results}')  # 具体的值(词向量值)

def dm03_get_similarity():
    # 1. 加载训练好的fasttext模型
    model= floret.load_model('./model/wh02ad_model.bin')

    # 2. 查找某个单词的近义词.
    # 默认是10个, 可以用于: 检验模型的语义理解能力.
    # 返回的结果格式为: [(相似度分数, 近义词), (相似度分数, 近义词)...]
    results = model.get_nearest_neighbors('dog')

    # 3. 输出结果.
    print(f'results: {results}')



if __name__ == '__main__':
    #dm01()
    #dm02()
    dm03_get_similarity()


