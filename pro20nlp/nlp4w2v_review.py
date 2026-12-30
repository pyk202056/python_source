# Word2Vec 기반 패션 상품 유사도 및 상품 추천
# !pip install gensim

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from gensim.models import Word2Vec
from gensim.parsing.preprocessing import STOPWORDS

# 1. 환경 설정
CSV_PATH = 'commerce_reviews.csv'
VECTOR_SIZE = 100
MIN_REVIEWS = 3  # 리뷰가 3개 이상인 상품만 비교
TOP_N = 10
TARGET_ID = None  # None: 리뷰가 가장 많은 상품, 또는 원하는 Clothing ID 입력

# 2. 데이터 읽기 및 전처리
data = pd.read_csv(CSV_PATH, usecols=['Clothing ID', 'Review Text', 'Class Name'])
data = data.dropna(subset=['Clothing ID', 'Review Text']).copy()
data['Class Name'] = data['Class Name'].fillna('Unknown')

stopwords = STOPWORDS - {'not', 'no', 'nor'}  # 부정 표현은 보존

def tokenize(text):
    words = re.findall(r"[a-z]+", text.lower())  # 영문 소문자 단어 추출
    return [w for w in words if w not in stopwords]  # 불용어 제거

data['tokens'] = data['Review Text'].map(tokenize)
data = data[data['tokens'].map(bool)].copy()  # 빈 리뷰 제외

print('전처리된 리뷰 수 :', len(data))   # 22641

# 3. Word2Vec 모델 학습
model = Word2Vec(
    sentences=data['tokens'].tolist(),
    vector_size=VECTOR_SIZE,  # 단어 하나를 100차원 벡터로 표현
    window=5,                # 주변 5개 단어까지 문맥으로 사용
    min_count=2,             # 2번 이상 등장한 단어만 학습
    sg=1,                    # Skip-gram 방식
    epochs=20,
    workers=1,
    seed=42
)

print('학습된 단어 수 :', len(model.wv))  # 7663

# 4. 상품별 리뷰를 묶어서 하나의 상품 벡터 생성
products = data.groupby('Clothing ID').agg(
    class_name=('Class Name', 'first'),
    review_count=('tokens', 'size'),
    words=('tokens', lambda reviews: [w for review in reviews for w in review])
)

products = products[products['review_count'] >= MIN_REVIEWS].copy()

# 상품별 단어 벡터의 평균 계산
def product_vector(words):
    vectors = [model.wv[w] for w in words if w in model.wv]
    return np.mean(vectors, axis=0) if vectors else None

products['vector'] = products['words'].map(product_vector)
products = products.dropna(subset=['vector'])

if len(products) < 2:
    raise ValueError('비교 가능한 상품이 2개 이상 필요합니다.')

vectors = np.stack(products['vector'].to_numpy())  # (상품 수, 100)

print('상품 벡터 크기 :', vectors.shape)  # (510, 100)

# 5. 기준 상품 선택
if TARGET_ID is None:
    TARGET_ID = products['review_count'].idxmax()  # 리뷰가 가장 많은 상품

if TARGET_ID not in products.index:
    raise ValueError('비교 대상에 해당 상품 ID가 없습니다.')

target_vector = products.loc[TARGET_ID, 'vector']

print('\n기준 상품 ID :', TARGET_ID)
print('상품 종류 :', products.loc[TARGET_ID, 'class_name'])

# 6. 유클리드 거리 기반 상품 유사도 계산
distances = np.linalg.norm(vectors - target_vector, axis=1)

products['similarity'] = 1 / (1 + distances)  # 거리가 가까울수록 1에 근접

# 자기 자신 제외, 유사도가 높은 상품 10개 추출
top_products = products.drop(index=TARGET_ID).nlargest(TOP_N, 'similarity')

print('\n[유사 상품 TOP 10]')
print(top_products[['class_name', 'review_count', 'similarity']].round(4))

# 7. 추천된 상위 10개 상품끼리 유사도 계산
top_vectors = np.stack(top_products['vector'].to_numpy())

# 모든 상품 벡터 쌍의 유클리드 거리 계산
distance_matrix = np.linalg.norm(
    top_vectors[:, None, :] - top_vectors[None, :, :], axis=2
)

similarity_matrix = 1 / (1 + distance_matrix)

# 상품 ID와 종류를 결합하여 Heatmap의 라벨 생성
labels = [f'{i} ({name})' for i, name in
          zip(top_products.index, top_products['class_name'])]

# 8. 상품 간 유사도 Heatmap 시각화
plt.figure(figsize=(11, 8))

sns.heatmap(
    similarity_matrix,
    annot=True,                # 각 셀에 유사도 표시
    fmt='.3f',                 # 소수점 셋째 자리까지 출력
    cmap='YlGnBu',              # 색상 설정
    vmin=0, vmax=1,            # 색상 기준 범위
    square=True,               # 정사각형 셀
    xticklabels=labels,
    yticklabels=labels
)

plt.title(f'Word2Vec Product Similarity (Target ID: {TARGET_ID})')
plt.xlabel('Product')
plt.ylabel('Product')
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()