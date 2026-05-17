import joblib
from tensorflow.keras.preprocessing.text import Tokenizer
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import jieba

def onehot_gen():
    vocabs={'周杰伦', '陈奕迅', '王力宏', '夯哥', '李巍巍', '查成龙'}

    my_tokenizer=Tokenizer()
    my_tokenizer.fit_on_texts(vocabs)
    print(my_tokenizer.word_index)
    print('-.-'*6)

    for vocab in vocabs:
        zero_list=[0]*len(vocabs)
        idx=my_tokenizer.word_index[vocab]-1
        zero_list[idx]=1
        print(f'{vocab}的one-hot编码为: {zero_list}')

    joblib.dump(my_tokenizer, './model/onehot_tokenizer.pkl')
    print('one-hot编码器保存成功!')


if __name__ == '__main__':
    onehot_gen()