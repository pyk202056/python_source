# 뉴스 정보(daum.net)를 읽어 단어 간 유사도 확인
# 형태소 분석, word2vec으로 밀집벡터 생성, 유사도 기반 시각화, 의미적 군집화, 의미있는 문장 생성

# !pip install gensim
# !pip install konlpy
# !pip install koreanize-matplotlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import koreanize_matplotlib
from sklearn.decomposition import PCA
from konlpy.tag import Okt
from gensim.models import word2vec

okt = Okt()

with open('daumnews.txt', 'r', encoding='utf8') as f:
    lines = f.read().splitlines()

print(lines)

word_freq = {}    # {'경제]:3 ...}
# 명사만 추출
for line in lines:
    nouns = [word for word, tag in okt.pos(line) if tag == 'Noun' and len(word) > 1]
    for noun in nouns:
        word_freq[noun] = word_freq.get(noun, 0) + 1

print(word_freq)   # {'미국': 9, '핵심': 1, '광물': 4, ...

# 단어 건수별 내림차순 정렬 후 DataFrame에 저장
sortData = sorted(
    word_freq.items(), key=lambda k:(-k[1], k[0])
)
# print(sortData)

df = pd.DataFrame(sortData, columns=['단어', '빈도수'])
print(df.head(5), len(df), df.shape)   # 콩고 16, ...   157 (157, 2)

# csv 파일로 저장
df.to_csv('nlp3word_freq.csv', index=False, encoding='utf-8-sig')

print('csv 파일 읽기 -----')
df = pd.read_csv('nlp3word_freq.csv', encoding='utf-8-sig')
print(df.head(5))

print('\nword2vec을 사용해 단어 간 유사도 확인하기')
# 명사, 동사 추출 후 파일로 저장
with open('word_freq.txt', 'w', encoding='utf-8') as f:
    for line in lines:
        tokens = okt.pos(line, stem=True)
        words = [word for word, tag in tokens if tag in ['Noun', 'Verb'] and len(word) > 1]
        if words:
            f.write(' '.join(words) + '\n')

sentences = word2vec.LineSentence('word_freq.txt')  # 텍스트 파일을 한줄씩 읽어 단어 리스트로 변환
print(sentences)
for sen in sentences:
    print(sen)  # ['미국', '핵심', '광물', '공급망',...

model = word2vec.Word2Vec(sentences=sentences, vector_size=100, window=10, min_count=1, sg=1)
print(model)

# 학습된 모델 저장
model.save('wordmodel.model')

# 저장된 모델 로딩
model = word2vec.Word2Vec.load('wordmodel.model')
print(model)
print(model.wv.index_to_key[:10])  # 학습된 단어 들 중 일부 출력
print('광산' in model.wv.key_to_index)   # True
print('부산' in model.wv.key_to_index)   # False
print(model.wv.most_similar('미국'))

# 두 단어의 벡터를 더한 결과에 가장 가까운 단어를 출력
print(model.wv.most_similar(positive=['미국', '사업'], topn=3))
print(model.wv.most_similar(negative=['미국', '사업'], topn=3))  # 두 단어와 반대 방향의 의미를 가진 단어

print(model.wv.most_similar(positive=['미국', '사업'], negative=['미국']))

# 단어 간 유사도 시각화
target_word = '미국'   # 기준 단어

similar_words = model.wv.most_similar(target_word, topn=10)
print('similar_words : ', similar_words[0])  #  ('지난해', 0.48745423555374146)

# 단어 목록
words = [target_word] + [word for word, _ in similar_words]
print(words)  # ['미국', '지난해', '체결', '사업', '구리', ...

# 단어 벡터
word_vectors = [model.wv[word] for word in words]
print('word_vectors : ', word_vectors[0])

# 벡터 차원을 축소(2차원)
pca = PCA(n_components=2)
points = pca.fit_transform(word_vectors)
print('points : ', points[0])

plt.figure(figsize=(8, 6))
for i, word in enumerate(words):
    x, y = points[i]
    plt.scatter(x, y, color='blue' if i == 0 else 'black')
    plt.annotate(word, xy=(x, y), xytext=(3, 3), textcoords='offset points', fontsize=10,
                 color='red' if i == 0 else 'black', ha='left', va='bottom')

plt.title(f'word2vec 유사단어 시각화(기준단어:{target_word})')
plt.grid()
plt.show()

# Word2Vec 임베딩 기반으로 단어들을 군집화
from sklearn.cluster import KMeans

# 모델에 있는 단어만 필터링
filtered_words = [word for word in words if word in model.wv.key_to_index]
vectors = [model.wv[word] for word in filtered_words]
print('vectors : ', vectors[0])

# KMeans 클러스터링
n_clusters = 3
kmeans = KMeans(n_clusters=n_clusters, random_state=42)
labels = kmeans.fit_predict(vectors)

# PCA로 차원 축소
pca = PCA(n_components=2)
reduced_vectors = pca.fit_transform(vectors)
centers = pca.transform(kmeans.cluster_centers_)

colors = ['red', 'blue', 'green', 'orange', 'purple']

plt.figure(figsize=(10, 7))

for i, word in enumerate(filtered_words):
    x, y = reduced_vectors[i]
    plt.scatter(x, y, color=colors[labels[i]], s=120, edgecolors='black')
    plt.annotate(word, xy=(x, y), xytext=(3, 3), textcoords='offset points', fontsize=10,
                 color=colors[labels[i]], ha='left', va='bottom')

for i, (cx, cy) in enumerate(centers):
    plt.scatter(cx, cy, color=colors[i], s=200, marker='X', \
                edgecolors='black', label=f'Cluster{i + 1}')

plt.title('word2vec 기반 군집화')
plt.legend(title='군집')
plt.grid()
plt.show()

# 군집별 단어 목록 출력
from collections import defaultdict

cluster_dict = defaultdict(list)
for word, label in zip(filtered_words, labels):
    cluster_dict[label].append(word)
# print(cluster_dict)

for cid, word_list in cluster_dict.items():
    print(f'Cluster {cid + 1} : {', '.join(word_list)}')

# 덴드로그램 : 계층적 군집분석
from scipy.cluster.hierarchy import dendrogram, linkage

linkage_matrix = linkage(vectors, method='ward')

plt.figure(figsize=(12,6))
dendrogram(linkage_matrix, labels=filtered_words, leaf_font_size=12)
plt.xlabel('단어')
plt.ylabel('거리')
plt.tight_layout()
plt.show()