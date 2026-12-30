# 실습12) Attention 개념 및 Q(Query)-K(Key)-V(Value) 구조 이해
# Dot-Product Attention 계산 과정(스케일링을 적용하지 않은 기본 방식)
# 1. Query와 각 Key의 내적을 계산하여 관련성 점수 구하기
# 2. 점수에 Softmax를 적용하여 Attention Weight 구하기AC
# 3. Attention Weight를 각 Value에 곱한 뒤 합산하기
#
# Query: 현재 찾고 싶은 정보 또는 현재 상태
# Key  : Query와 비교할 각 입력 토큰의 특징
# Value: Attention Weight를 적용하여 실제로 가져올 정보

# Attention은 여러 입력 정보 중 현재 필요한 정보에 더 높은 가중치를
# 부여하여 중요한 정보가 출력에 더 많이 반영되도록 하는 기법이다.
# Query와 Key의 내적을 통해 관련성을 계산하고,
# Softmax를 이용하여 각 정보의 중요도(Attention Weight)를 구한다.
# 계산된 중요도를 Value에 적용한 후 가중합을 구한다.
# 이 실습은 모델 학습 없이 Attention의 기본 계산 원리를 이해하는 예제이다.

import torch

# 출력 시 소수점 표시 설정(실제 계산값은 반올림하지 않는다.)
torch.set_printoptions(precision=3, sci_mode=False)

# 1. Query, Key, Value 정의
# Query : 현재 디코더 상태 또는 현재 집중해서 찾고 싶은 정보
# 예: [달콤함, 새콤함]과 같은 특징을 가진 하나의 Query
Q = torch.tensor([2.0, 1.0], dtype=torch.float32)

# Key : 인코더에서 만들어진 각 입력 토큰의 특징 벡터라고 가정한다.  Key 개수: 3개
# 각 Key의 차원: 2차원(Query와 Key의 마지막 차원은 같아야 내적이 가능하다.)
K = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float32)

# Value : Attention Weight를 적용하여 실제로 가져올 정보
# 이 예제에서는 계산을 단순화하기 위해 Value를 Key와 같게 설정한다.
# 실제 Attention 모델에서는 Key와 Value가 서로 다른 벡터일 수 있다.
V = K.clone()
print("Q 크기:", Q.shape)   # torch.Size([2])
print("K 크기:", K.shape)   # torch.Size([3, 2])
print("V 크기:", V.shape)   # torch.Size([3, 2])

# 2. Attention Score 계산 : 각 Key와 Query의 내적을 계산한다.
# K: (3, 2), Q: (2,)
# 첫 번째 Key: [1, 0] · [2, 1] = 2
# 두 번째 Key: [0, 1] · [2, 1] = 1
# 세 번째 Key: [1, 1] · [2, 1] = 3
scores = torch.matmul(K, Q)  # (3,) : 각 Key와 Query의 관련성 점수

# @ 연산자를 사용해도 같은 결과 : scores = K @ Q
# 표준 Attention 수식 Q @ K.T와 동일한 내적값을 구한다(이 예제에서는 Query가 1개).
print("\nAttention Scores : ", scores)

# 3. Softmax로 Attention Weight 계산
# Softmax를 이용해 점수를 합이 1인 가중치로 변환한다.
# dim=0: scores에 있는 3개의 값을 기준으로 Softmax를 계산한다.
weights = torch.softmax(scores, dim=0)
print("\nAttention Weights : ", weights)       # tensor([0.245, 0.090, 0.665])
print("Attention Weight 합:", weights.sum())   # tensor(1.)

# 4. 각 Value에 Attention Weight 적용
# weights 크기: (3,), V 크기: (3, 2)
# weights.unsqueeze(1)을 사용하여 weights를 (3,)에서 (3, 1)로 변경한다.
# 브로드캐스팅을 이용해 각 가중치를 해당 Value 벡터 전체에 곱한다.
weighted_values = weights.unsqueeze(dim=1) * V  # (3, 2)
print("\n가중치가 적용된 Value : ", weighted_values)
# tensor([[0.245, 0.000], [0.000, 0.090], [0.665, 0.665]])

# 5. 가중합을 계산하여 최종 Attention 출력 생성
# dim=0: 3개 Value 벡터를 같은 열끼리 합산한다.
# weighted_values: (3, 2) -> output: (2,)
output = weighted_values.sum(dim=0)
print("\nAttention 최종 출력 : ", output)  # tensor([0.910, 0.755])

# 6. 행렬곱으로 간단하게 계산. 다음 계산은 위의 가중합과 동일하다.
# weights: (3,), V: (3, 2), 결과: (2,)
output_by_matmul = torch.matmul(weights, V)

# @ 연산자를 사용해도 동일 : output_by_matmul = weights @ V
print("\n행렬곱으로 계산한 Attention 출력 : ", output_by_matmul)  # tensor([0.910, 0.755])

# 두 계산 결과가 같은지 검증.  torch.allclose : 모든 원소가 허용 오차 범위 내에서 거의 동일한지 비교
print("두 계산 결과가 같은가?", torch.allclose(output, output_by_matmul))  # True

# 7. Attention 계산 과정을 직접 확인 : 실제 계산된 weights 값을 사용하여 반올림 오차를 방지한다.
out1 = weights[0] * V[0, 0] + weights[1] * V[1, 0] + weights[2] * V[2, 0]
out2 = weights[0] * V[0, 1] + weights[1] * V[1, 1] + weights[2] * V[2, 1]
manual_output = torch.stack([out1, out2])  # 두 성분을 하나의 출력 벡터로 결합한다.
print("\n직접 계산한 결과 : ", manual_output)  # tensor([0.910, 0.755])

# 8. 최종 결과 정리
# set_printoptions에서 소수점 표시 자릿수를 설정했으므로 별도로 반올림하지 않는다.
print("\n최종 결과 =====")
print("Scores:", scores)     # tensor([2., 1., 3.])
print("Weights:", weights)   # tensor([0.245, 0.090, 0.665])
print("Output:", output)     # tensor([0.910, 0.755])

# 9. Key와 Value의 역할 차이 확인
# Q와 K는 그대로 두고, 실제 가져올 정보인 V만 변경한다.
# Value는 개수가 Key와 같아야 하지만 벡터 차원까지 같을 필요는 없다.
V2 = torch.tensor([[10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
print("\n[Value만 변경한 경우]")
print("Weights:", weights)  # Q와 K가 같으므로 기존 Attention Weight를 그대로 사용한다.
print("Output:", weights @ V2)  # Value가 바뀌었으므로 출력 벡터도 바뀐다.
    # @는 행렬 곱셈(Matrix Multiplication) 연산자
    # 둘은 같음 : output = weights @ V2   output = torch.matmul(weights, V2)
    # Weights: tensor([0.245, 0.090, 0.665])
    # Output: tensor([9.100, 7.553])

# Transformer에서는 내적 점수를 sqrt(d_k)로 나누는 Scaled Dot-Product Attention을 사용한다.
# 이 실습에서는 기본 Attention 연산에 집중하기 위해 스케일링을 적용하지 않는다.
