# 실습) Transformer의 Multi-Head Attention 이해
# Multi-Head Self-Attention을 직접 구현하고, PyTorch의 내장 nn.MultiheadAttention과 비교하여 내부 동작 원리를 이해하는 실습

"""
실습 취지 : 하나의 Self-Attention을 여러 Head로 나누어 문장의 정보를 처리하는 원리를 이해한다.
학습 목표 : Q, K, V 생성 -> Head 분리 -> Attention 계산 -> Head 결합 -> 출력층
Single-Head는 하나의 Attention을 계산하고, Multi-Head는 서로 다른 투영으로 여러 Attention을 계산한다.
각 Head는 모든 입력 토큰을 참고한다. 토큰을 나누는 것이 아니라 각 토큰의 벡터 차원을 나눈다.
직접 계산한 결과를 PyTorch의 nn.MultiheadAttention과 비교한다.
학습 없이 초기 가중치로 연산 구조만 확인하는 예제이다.

이번 실습의 핵심
1. 동일한 입력 임베딩으로부터 Q, K, V를 생성한다.
2. Q, K, V의 벡터 차원을 여러 Head로 분리한다.
3. 각 Head에서 독립적으로 Attention을 계산한다.
4. 각 Head의 결과를 연결한다.
5. 출력 선형 계층을 통해 Head 간 정보를 결합한다.
"""

import math
import torch
import torch.nn as nn

torch.manual_seed(42)  # 실행 결과 재현을 위한 난수 고정
torch.set_printoptions(precision=3, sci_mode=False)  # 소수점 이하 3자리까지 표시

# 1. 입력 문장과 임베딩
tokens = ["I", "love", "deep", "learning"]  # 공백 단위로 토큰화했다고 가정한 입력 문장
input_ids = torch.tensor([[0, 1, 2, 3]])  # 각 단어의 번호를 한 문장(1, 4)으로 구성

embed_dim = 8    # 전체 임베딩 벡터의 차원
num_heads = 2    # Attention을 수행할 Head의 개수
head_dim = embed_dim // num_heads  # 각 Head의 벡터 차원: 8 / 2 = 4 (8은 2로 나누어떨어져야 한다.)

embedding = nn.Embedding(len(tokens), embed_dim)  # 4개 단어 각각을 8차원 실수 벡터로 표현
Wq = nn.Linear(embed_dim, embed_dim, bias=False)  # 입력 벡터를 조회할 정보(Query)로 변환
Wk = nn.Linear(embed_dim, embed_dim, bias=False)  # 입력 벡터를 Query와 비교할 정보(Key)로 변환
Wv = nn.Linear(embed_dim, embed_dim, bias=False)  # 입력 벡터를 가중합에 사용할 정보(Value)로 변환
Wo = nn.Linear(embed_dim, embed_dim, bias=False)  # Head를 연결한 8차원 벡터의 정보를 다시 선형 변환

# 2. Head 분리 함수
def split_heads(x):  # 8차원 벡터를 두 Head의 4차원 벡터로 나누는 함수
    # (배치, 토큰 수, 임베딩 차원) -> (배치, Head 수, 토큰 수, Head 차원)
    batch, seq_len, _ = x.shape  # 배치 크기 1, 토큰 수 4, 임베딩 차원 8
    # reshape: (1, 4, 8) -> (1, 4, 2, 4), 각 토큰의 8차원을 2개 Head로 분리
    # transpose(1, 2): (1, 4, 2, 4) -> (1, 2, 4, 4), 토큰 축과 Head 축을 교환
    # 이렇게 하면 각 Head가 모든 토큰을 대상으로 행렬곱을 수행할 수 있다.
    return x.reshape(batch, seq_len, num_heads, head_dim).transpose(1, 2)

# 3. Multi-Head Attention 직접 계산
with torch.no_grad():  # 이번 실습에서는 모델 학습을 수행하지 않는다.
    x = embedding(input_ids)  # 단어 번호 4개를 8차원 벡터로 변환. (1, 4, 8)

    # 동일한 입력으로부터 Q, K, V를 생성한 후 각각 2개의 Head로 분리한다.
    Q = split_heads(Wq(x))  # Query 변환 후 Head별 분리. (배치 1, Head 2, 토큰 4, 차원 4)
    K = split_heads(Wk(x))  # Key 변환 후 Head별 분리. (1, 2, 4, 4)
    V = split_heads(Wv(x))  # Value 변환 후 Head별 분리. (1, 2, 4, 4)

    # Head마다 독립적으로 Scaled Dot-Product Attention 수행
    # K.transpose(-2, -1): 마지막 두 축(토큰, Head 차원)만 교환한다.
    # Q와 K를 내적하여 모든 Query- Key 위치의 관련성 점수를 구한다.
    # Head 차원 4의 제곱근으로 나누어 점수 크기 조절
    scores = Q @ K.transpose(-2, -1) / math.sqrt(head_dim)  
    # scores.shape: (배치 1, Head 2, Query 토큰 4, Key 토큰 4)

    # 각 Head의 Query마다 Key 방향으로 정규화하여 가중치 합을 1로 설정
    weights = torch.softmax(scores, dim=-1)  
    context = weights @ V  # 각 Head에서 모든 Value를 가중합. (1, 2, 4, 4)

    # 여러 Head의 결과를 다시 하나의 벡터로 연결한다.
    # transpose(1, 2): 토큰 축을 앞으로 옮겨 동일한 토큰의 Head 결과를 나란히 배치한다.
    # reshape: 두 Head의 4차원 결과를 8차원으로 연결한다(더하는 것이 아님).
    combined = context.transpose(1, 2).reshape(1, len(tokens), embed_dim)  # (1, 4, 8)
    output = Wo(combined)  # 각 토큰의 8차원 결과에 선형 변환을 적용하여 Head 간 정보를 결합한다. (1, 4, 8)

    print("입력 shape:", x.shape)
    print("Q, K, V shape:", Q.shape, K.shape, V.shape)
    print("Attention Weight shape:", weights.shape)
    print("Head 결합 후 shape:", combined.shape)
    print("최종 출력 shape:", output.shape)

    # 'love'의 Query가 각 Head에서 어떤 입력 위치에 가중치를 주는지 확인
    for h in range(num_heads):  # Head 1과 Head 2의 결과를 각각 확인
        print(f"\n[Head {h + 1} : love의 Attention Weight]")

        # 배치 0, Head h, love(1번 Query)의 모든 Key 가중치 추출
        for word, weight in zip(tokens, weights[0, h, 1]):
            print(f"{word:>8} : {weight.item():.3f}")

    # 4. PyTorch의 내장 MultiheadAttention과 비교
    # 직접 구현한 것과 같은 설정
    mha = nn.MultiheadAttention(embed_dim, num_heads, bias=False, batch_first=True)  
    
    # 동일한 가중치를 복사하여 직접 구현한 결과와 비교한다.
    # 내장 계층은 Q, K, V의 8×8 가중치를 하나의 24×8 행렬로 관리한다.
    mha.in_proj_weight.copy_(torch.cat([Wq.weight, Wk.weight, Wv.weight], dim=0))  # 세 가중치를 행 방향으로 연결하여 복사
    mha.out_proj.weight.copy_(Wo.weight)  # 최종 출력 선형 계층의 가중치도 동일하게 맞춘다.

    # average_attn_weights=False: Head별 Attention Weight를 각각 반환한다.
    # 같은 입력 x를 Q, K, V의 원본으로 전달
    builtin_output, builtin_weights = mha(x, x, x, average_attn_weights=False)  
    # 작은 계산 오차를 허용하여 비교
    print("\n내장 함수와 출력 동일:", torch.allclose(output, builtin_output, atol=1e-6))  
    # Head별 Attention Weight도 비교
    print("내장 함수와 가중치 동일:", torch.allclose(weights, builtin_weights, atol=1e-6)) 

# 각 Head는 서로 다른 투영 가중치를 사용하므로 다른 Attention 분포를 만들 수 있다.
# 현재 가중치는 학습되지 않았으므로 단어의 의미나 문맥을 이해했다는 뜻은 아니다.
