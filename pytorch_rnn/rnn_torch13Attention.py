# 이전 실습과 현재 실습의 차이
# 구분            이전 실습                현재 실습
# Attention 방식  Dot-Product Attention   Scaled Dot-Product Attention
# Query 개수      1개                     3개
# Key 개수        3개                     3개
# Context Vector  1개                     출력 단어마다 1개
# 스케일링        미적용                  적용
# 학습 목표       기본 Attention 계산     번역 과정의 Attention 이해
# 신경망 학습     없음                    없음


# 실습13) 번역 과정에서의 Scaled Dot-Product Attention 이해
"""
기계 번역 과정에서 Attention이 출력 단어를 생성할 때 입력 문장의 어떤 단어에 얼마나 집중하는지 이해하기 위한 예제
실제 번역 모델을 학습하는 것이 아니라, Transformer의 핵심 연산인 Scaled Dot-Product Attention의 계산 원리를 학습하는 것이 목적이다.
1) 핵심 학습 내용 --------------------------------
    - Query, Key, Value의 역할과 관계 이해
    - 내적을 이용한 단어 간 관련성 점수 계산
    - 스케일링(\(\sqrt{d_k}\))을 통한 내적 점수 조정
    - Softmax를 이용한 Attention Weight 계산
    - Value의 가중합을 이용한 Context Vector 생성
    - 번역 과정에서 입력 단어와 출력 단어의 관계 이해

2) 학습 목표: 번역 과정에서 입력 문장 전체를 동일하게 참고하는 것이 아니라, 
    출력 단어마다 관련성이 높은 입력 단어에 더 집중하는 Attention의 원리를 이해하고, 
    이를 통해 Transformer의 구조를 학습하기 위한 기초 지식을 습득한다.

참고로 이 예제는 Q, K, V를 직접 지정하므로 실제 신경망의 가중치 학습이나 번역 생성은 수행하지 않는다.

구성요소         역할                             
Query(Q)        현재 어떤 정보를 찾고 싶은가
Key(K)          입력 정보와 얼마나 관련성이 있는가
Value(V)        실제로 가져올 정보는 무엇인가
Scaling         내적 점수가 지나치게 커지는 현상 완화
Softmax         관련성 점수를 가중치로 변환
Context Vector  중요한 정보들을 가중합하여 생성한 문맥 벡터
"""

# "I love you" -> "난 너를 사랑해"
# 실제 번역 모델을 학습하는 것이 아니라 출력 단어별 Attention 계산을 확인한다.

import numpy as np
import math

src_tokens = ["I", "love", "you"]     # 입력 문장의 단어
tgt_tokens = ["난", "너를", "사랑해"]  # 미리 정의한 목표 문장의 단어

n_src = len(src_tokens)
K = np.eye(n_src)  # 입력 단어의 특징을 단순한 원-핫 벡터로 표현
V = np.eye(n_src)  # 계산을 단순하게 하기 위해 Key와 같은 Value 사용

n_tgt = len(tgt_tokens)

# 출력 단어마다 어느 입력 단어에 집중할지 Query를 직접 설정한다.
# 실제 모델에서는 학습된 디코더 상태 등을 이용하여 Query를 생성한다.
# 4.0은 높은 내적 점수를 유도하기 위한 예시 값이며 Attention Weight가 아니다.
Q = np.array([
    [4.0, 0.0, 0.0],  # '난'     -> 'I'에 집중
    [0.0, 0.0, 4.0],  # '너를'   -> 'you'에 집중
    [0.0, 4.0, 0.0]   # '사랑해' -> 'love'에 집중
])
print('Query :\n', Q)   # [[4. 0. 0.][0. 0. 4.][0. 4. 0.]]

# Query 하나를 입력받아 모든 Key, Value에 대한 Attention을 계산하는 함수
def scaled_atten_func(q, K, V):
    # Query와 각 Key의 내적을 계산한 후 Key 벡터의 차원에 대한 제곱근으로 나눈다.
    # 차원이 커질 때 내적 점수가 지나치게 커져 Softmax가 한쪽으로 치우치는 현상을 완화한다.
    scores = q.dot(K.T) / math.sqrt(K.shape[1])  # (입력 단어 수,)

    # 수치 계산의 안정성을 위해 최대 점수를 빼고 지수 함수를 적용한다.
    exp = np.exp(scores - np.max(scores))
    weights = exp / exp.sum()  # Attention Weight의 합이 1이 되도록 정규화

    # 각 Value에 해당 Attention Weight를 곱하고 열별로 합산한다.
    context = (weights[:, None] * V).sum(axis=0)  # 현재 출력 단어의 문맥 벡터
    # context = weights @ V  # 행렬곱을 이용해 동일한 계산 수행
    return context, weights

# 각 목표 단어마다 Attention을 실행한 후 결과 확인
for i, tgt in enumerate(tgt_tokens):
    context, weights = scaled_atten_func(Q[i], K, V)

    print(f'목표 단어 : {tgt}') 

    print('입력 단어별 Attention Weight:')
    for src_token, w in zip(src_tokens, weights):
        print(f'{src_token:>7} : {w:.3f}')

    # 가중치가 가장 높은 입력 단어 확인
    print('가장 집중한 입력 단어 :', src_tokens[np.argmax(weights)])
    print('Context Vector :', np.round(context, 3))
    print()

print('입력 문장 :', ' '.join(src_tokens))   # I love you
print('목표 문장 :', ' '.join(tgt_tokens))   # 난 너를 사랑해

# 실제 번역 모델에서는 Context Vector 등을 이용해 디코더가 다음 단어를 예측한다.
# 이 실습은 목표 단어가 주어진 상태에서 Attention의 작동 원리를 확인한다.
