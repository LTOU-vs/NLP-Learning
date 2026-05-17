import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import torch
import jieba
from tensorflow.keras.preprocessing.text import Tokenizer
from torch.utils.tensorboard import SummaryWriter               # 可视化 词向量
import torch.nn as nn

def dm01_embedding_show():
    # 1. 定义遍历, 记录: 待处理的文本.
    sentence1 = '传智教育是一家上市公司，旗下有黑马程序员品牌。我Ô在黑马这里学习人工智能'
    sentence2 = "我爱自然语言处理"

    sentences=[sentence1, sentence2]

    word_list=[jieba.lcut(sentence) for sentence in sentences]
    #print(f'分词结果: {word_list}')

    my_toknizeer=Tokenizer()
    # 拟合训练数据, 统计词频, 并构建: 词汇表
    my_toknizeer.fit_on_texts(word_list)
    #print(f'词和索引的映射关系: {my_toknizeer.word_index}')

    text2seq=my_toknizeer.texts_to_sequences(word_list)
    print(f'文本转成数字序列: {text2seq}')

    my_token_list = my_toknizeer.word_index.values()
    # 参1: 词汇表大小, 即: 唯一的词的个数.        参2: 词向量的维度
    embed=nn.Embedding(num_embeddings=len(my_token_list), embedding_dim=8)
    print(f'embed: {embed.weight.data}')
    print(f'embed.shape: {embed.weight.data.shape}')

if __name__ == '__main__':
    dm01_embedding_show()
