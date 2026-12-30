# CountVectorizer는 텍스트 문서 모음(코퍼스)을 단어·토큰의 출현빈도행렬(BoW 기반 문서-단어 행렬)로 바꿔 주는 벡터화 도구

# 동작 방식
# 1. 전처리 및 토큰화: 기본적으로 소문자로 변환하고, 정규표현식(token_pattern)으로 2글자 이상의 단어 토큰을 뽑는다.
# 2. 어휘 사전(Vocabulary) 구축: 전체 문서에서 등장한 고유 토큰에 인덱스를 부여한다.
# 3. 빈도 행렬 생성: 행은 문서, 열은 토큰인 희소 행렬(scipy.sparse.csr_array)을 반환하며, .toarray()로 밀집 배열로 볼 수 있다.

from sklearn.feature_extraction.text import CountVectorizer

corpus = ["사과 바나나 사과", "바나나 딸기 바나나"]
vec = CountVectorizer()
X = vec.fit_transform(corpus)
print(vec.get_feature_names_out())  # ['딸기', '바나나', '사과']
print(X.toarray())
print('---------')

content = ['How to format my hard disk', 'Hard disk format format problems']
count_vec = CountVectorizer(analyzer='word')  # 'char', char_wb', 사용자정의함수
print(count_vec)
tran = count_vec.fit_transform(content)
print(tran)
print(count_vec.get_feature_names_out())  # ['disk' 'format' 'hard' 'how' 'my' 'problems' 'to']
print(count_vec.vocabulary_) # {'how': 3, 'to': 6, 'format': 1, 'my': 4, 'hard': 2, 'disk': 0, 'problems': 5}
print(tran.toarray())

from sklearn.metrics.pairwise import cosine_similarity
sim = cosine_similarity(tran)
print(sim)   # 0.6172134  두 문서의 코사인 유사도 값

# 새로운 문장과 유사한 문서 확인
query = ['hard disk format']
query_vec = count_vec.transform(query)  # 기존 단어 사전을 이용해 새롱눈 문장을 벡터화
sim_q = cosine_similarity(query_vec, tran)[0]

for doc, score in zip(content, sim_q):
    print(f'{score:.4f} : {doc}')
# 0.7071 : How to format my hard disk
# 0.8729 : Hard disk format format problems

# CountVectorizer 단점 : 단어의 등장 횟수만 고려하고 단어의 의미나 문맥, 순서는 고려하지 않는다는 한계
# 얘의 보완 기법으로 TF-IDF, Word2Vec, Transformer, BERT, ChatGPT, ...

# TfidfVectorizer는 문서 집합을 TF-IDF 가중치 행렬로 바꿔 주는 텍스트 벡터화 도구로,
# CountVectorizer로 단어 빈도를 센 뒤 TfidfTransformer를 적용한 것과 같다
# 문서 내 단어의 등장 횟수를 기반으로 텍스트를 숫자 벡터로 변환하는 기법.(단어의 상대적 중요도)

# 핵심 원리와 파라미터
# TF (단어 빈도): 한 문서 안에서 단어가 얼마나 자주 나오는지 반영한다.
# IDF (역문서 빈도): 여러 문서에 흔히 등장하는 단어의 점수를 낮추고, 특정 문서에만 나타나는 단어에 높은 가중치를 줌.
"""
1) Tf(Term Frequency) : 하나의 문서(문장)에서 특정 단어가 등장하는 횟수
2) Idf(Inverse Document Frequency)
   Df(Document Frequency)는 문서 빈도. 특정 단어가 몇 개의 문서(문장)에서 등장하는지를 수치화 한 것.
   그것의 역수가 idf다. 역수 개념을 사용하는 이유는, 적은 문서(문장)에 등장할수록 큰 숫자가 되게하고
   반대로 많은 문서(문장)에 등장할수록 숫자를 작아지게 함으로써 여러 문서(문장)에 의미 없이 사용되는
   단어의 가중치를 줄이기 위해서다.  여러 문서에 공통으로 등장하면 중요도 감소.

참고로 한국어 예제에서 올, 수와 같은 한 글자 단어는 기본 토큰화 설정에 의해 제외된다.
"""

from sklearn.feature_extraction.text import TfidfVectorizer

corpus = ["오늘 날씨가 좋고 맑다", "오늘 저녁에 비가 올 수 있다"]
vec = TfidfVectorizer()
X = vec.fit_transform(corpus)
print(vec.get_feature_names_out())
print(X.toarray().round(3))

print('----------')
content = ['How to format my hard disk', 'Hard disk format format problems']
tfidf_vec = TfidfVectorizer(analyzer='word')
print(tfidf_vec)

tran = tfidf_vec.fit_transform(content)  # 단어 사전 생성 및 TF-IDF 벡터화
print(tran)

print(tfidf_vec.get_feature_names_out())   # 단어 목록
print(tfidf_vec.vocabulary_)     # 단어별 인덱스
print(tfidf_vec.idf_.round(3))   # 단어별 IDF(역문서 빈도) 값
print(tran.toarray().round(3))   # TF-IDF 가중치 행렬
# ['disk' 'format' 'hard' 'how' 'my' 'problems' 'to']
# {'how': 3, 'to': 6, 'format': 1, 'my': 4, 'hard': 2, 'disk': 0, 'problems': 5}
# [1.    1.    1.    1.405 1.405 1.405 1.405]
# [[0.335 0.335 0.335 0.47  0.47  0.    0.47 ] [0.354 0.708 0.354 0.    0.    0.498 0.   ]]

# 단어별 TF-IDF 가중치를 DataFrame으로 확인
import pandas as pd
import numpy as np

df = pd.DataFrame(tran.toarray().round(3), columns=tfidf_vec.get_feature_names_out())
print(df)
#     disk  format   hard   how    my  problems    to
# 0  0.335   0.335  0.335  0.47  0.47     0.000  0.47
# 1  0.354   0.708  0.354  0.00  0.00     0.498  0.00

# 문서 간 코사인 유사도 계산
sim = cosine_similarity(tran)
print(sim)   # 0.47408612   두 문서의 코사인 유사도 값

# 새로운 문장과 유사한 문서 확인
query = ['hard disk format']
query_vec = tfidf_vec.transform(query)  # 기존 단어 사전을 이용해 새롱눈 문장을 벡터화
sim_q = cosine_similarity(query_vec, tran)[0]

for doc, score in zip(content, sim_q):
    print(f'{score:.4f} : {doc}')
# 0.5797 : How to format my hard disk
# 0.8178 : Hard disk format format problems

# 가장 유사한 문서 출력
best_idx = sim_q.argmax()
print('가장 유사한 문서 : ', content[best_idx])  # Hard disk format format problems

# TF-IDF 가중치가 높은 단어부터 정렬하여 각 문서의 핵심 키워드를 추출
words = tfidf_vec.get_feature_names_out()

for i, doc in enumerate(content):
    scores = tran[i].toarray()[0]  # 해당 문서의 TF-IDF 가중치
    top_indices = np.argsort(scores)[::-1][:3]   # 가중치가 높은 상위 3개 인덱스
    print(f'\n문서 : {doc}')
    print('주요 키워드 : ')
    for idx in top_indices:
        if scores[idx] > 0:
            print(f'{words[idx]} : {scores[idx]:.4f}')
"""
문서 : How to format my hard disk
주요 키워드 :
to : 0.4704
my : 0.4704
how : 0.4704

문서 : Hard disk format format problems
주요 키워드 :
format : 0.7082
problems : 0.4977
hard : 0.3541
"""

# TF-IDF 가중치 Heatmap 시각화
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 3))
sns.heatmap(tran.toarray(), annot=True, fmt='.3f', cmap='Blues',
            xticklabels=tfidf_vec.get_feature_names_out(),
            yticklabels=['document1', 'document2'])
plt.title('TF-IDF Weight Heatmap')
plt.xlabel('Words')
plt.ylabel('documents')
plt.tight_layout()
plt.show()

# ngram_range를 이용한 연속 단어 분석 : 단일 단어뿐만 아니라 연속된 두 단어의 조합도 분석할 수 있다.
# 단일 단어(Unigram)와 연속된 두 단어(Bigram)를 모두 추출하여 TF-IDF 가중치를 계산하도록 설정한다.
ngram_vec = TfidfVectorizer(ngram_range=(1, 2))
# 전체 문서에서 단일 단어와 연속된 두 단어로 단어 사전을 생성하고, 각각의 TF-IDF 가중치를 계산하여 희소 행렬화.
ngram_matrix = ngram_vec.fit_transform(content)
print(ngram_vec.get_feature_names_out())
print(ngram_matrix.shape)
# ['disk' 'disk format' 'format' 'format format' 'format my'
#  'format problems' 'hard' 'hard disk' 'how' 'how to' 'my' 'my hard'
#  'problems' 'to' 'to format']
# (2, 15)