# word2vec : 대규모 텍스트에서 단어의 의미와 문맥적 관계를 실수 벡터(워드 임베딩)로 학습하는 자연어 처리(NLP) 기법
# CBOW (Continuous Bag of Words): 주변 단어들로 중심 단어를 예측하는 방식입니다.
# Skip-gram: 중심 단어로 주변 단어를 예측하는 방식입니다. 학습량이 큰 대신 희귀 단어나 세밀한 관계 표현에서 유리한 편으로 자주 쓰입니다.
# 의미 유사도·연산: 코사인 유사도로 단어 간 의미 거리를 재거나, 벡터 연산으로 유추 관계를 살펴볼 수 있습니다.
# 단어를 희소벡터 대신 의미를 반영한 밀집벡터로 표현 가는
# 예) 월요일
# onehot vector [ 1,0,0,0,0,0,0]   : 단어 사전 크기만큼 길이 - 단어의 의미 파악 불가
# dense vector  [0.25, -0.13, 0.78 ..., 0.02] : 차원은 동적. - 단어의 의미 파악 가능
# 의미가 비슷한 단어들이 벡터 공간에서 서로 가까운 위치에 오도록 학습하는 방법
! pip install gensim

from  gensim.models import Word2Vec

sentences = [['king', 'queen', 'man', 'woman'], ['apple', 'banana', 'fruit']]
model = Word2Vec(sentences=sentences, vector_size=10, window=2, min_count=1, sg=1)
#                                     벡터크기,    문맥윈도우 크기, 단어빈도수, 모델학습방법
# sg=1 : Skip Gram - 현재 단어를 이용해 주변단어를 예측
# sg=0 : CBOW(Continuous Bag of Words) - 주변 단어를 이용해 중심단어를 예측
print(model.wv)
print(model.wv['king'])
# print(model.wv['queen'])

print(model.wv.similarity('king', 'queen'))  # 두 단어 사이의 코사인 유사도 계산. -1 ~ 1 사이 값
print(model.wv.most_similar('king'))   # 해당 단어와 비슷한 단어 찾기
print()
sentences2 = [['python', 'lan', 'program', 'computer', 'say']]
model = Word2Vec(sentences=sentences2, vector_size=50, window=2, min_count=1, sg=1, alpha=0.025)
print(model.wv)
print('인덱스 사전 : ', model.wv.key_to_index)  # {'say': 0, 'computer': 1, 'program': 2, 'lan': 3, 'python': 4}
print('keys : ', model.wv.key_to_index.keys())
print('values : ', model.wv.key_to_index.values())
print('python 임베딩 벡터는 ', model.wv['python'])

print()
vocabs = model.wv.key_to_index.keys()
wordvec_list = [model.wv[i] for i in vocabs]
print(wordvec_list)
print(len(wordvec_list[0]))
print(wordvec_list[0])

# 두 단어의 임베딩 벡커 간 코사인 유사도 (1근사:서로 유사, 0이면 관련없음, -근사:반대성향)
print(model.wv.similarity(w1='python', w2='lan'))  # -0.20600514
print()
print(model.wv.most_similar('python', topn=2)) # 가장 유사한 단어 두 개 출력
# [('program', 0.16563551127910614), ('computer', 0.12486254423856735)]
import numpy as np
print(np.degrees(np.arccos(0.1656355)))    # cos theta를 degree로 표현 => 80.465846064

# 시각화
import matplotlib.pyplot as plt

def plotFunc(vocabs, x, y):
    plt.figure(figsize = (8, 6))
    plt.scatter(x, y)
    for i, v in enumerate(vocabs):
        plt.annotate(v, xy=(x[i], y[i]))

from sklearn.decomposition import PCA
pca = PCA(n_components=2)   # 50차원 -> 2차원
xytrans = pca.fit_transform(wordvec_list)
xs = xytrans[:, 0]
ys = xytrans[:, 1]
plotFunc(vocabs, xs, ys)
plt.show()

# 유사도 순으로 정렬하여 가까움 정도를 막대로 표현
target = 'python'
similarities = {w:model.wv.similarity(target, w) for w in vocabs if w != target}
sorted_sim = sorted(similarities.items(), key=lambda x:x[1], reverse=True)
print(f"'{target}' 기준 단어별 코사인 유사도\n")
for word, sim in sorted_sim:
    bar = '■' * int((sim + 1) * 10)
    print(f"{word:<10}|{bar:20} ({sim:.3f})")