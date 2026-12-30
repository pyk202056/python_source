"""
Transformer를 이용해서 Iris(붓꽃) 데이터셋의 품종을 분류하는 모델을 만들 수 있다. nn.TransformerEncoder를 사용하면 된다.
다만 Iris는 이미지나 문장이 아닌 4개의 수치형 특성으로 이루어진 정형 데이터(Tabular Data)이므로, Transformer에 입력할 수 있도록 데이터 형태를 변환해야 한다.
일반적인 MLP 모델은 (batch, 4)를 입력받지만, Transformer에서는 각 특성을 하나의 토큰처럼 취급할 수 있다.
Iris 입력 데이터 : 4개의 수치형 특성  (꽃받침 길이 꽃받침 너비 꽃잎 길이  꽃잎 너비)
 -> 특성 임베딩 (Feature Embedding) : 각 특성을 16차원 벡터로 변환  (batch, 4, 16)
 -> Transformer Encoder : Multi-Head Self-Attention + Feed Forward (batch, 4, 16)
 -> Mean Pooling : 4개 토큰의 표현을 평균 (batch, 16)
 -> nn.Linear(16, 3) : Setosa / Versicolor / Virginica  (batch, 3)
"""

# --- PyTorch로 Iris Transformer 분류 모델 만들기 ----
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

torch.manual_seed(42)

iris = load_iris()
x = iris.data.astype(np.float32)
y = iris.target.astype(np.int64)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42, stratify=y)

# 학습 데이터 기준 표준화
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train).astype(np.float32)
x_test = scaler.transform(x_test).astype(np.float32)

x_train = torch.tensor(x_train)
x_test = torch.tensor(x_test)
y_train = torch.tensor(y_train)
y_test = torch.tensor(y_test)

# 2. Transformer 모델 정의
class IrisTransformer(nn.Module):
    def __init__(self):
        super().__init__()

        # 각 특성의 수치값을 16차원으로 임베딩  ---  입력: (batch, 4, 1)
        self.embedding = nn.Linear(1, 16)

        # 특성 종류를 구분하기 위한 학습 가능한 임베딩
        self.feature_embedding = nn.Parameter( torch.zeros(1, 4, 16) )

        # Transformer Encoder 계층
        encoder_layer = nn.TransformerEncoderLayer(  # Transformer Encoder 블록 하나를 정의
            d_model=16,         # 입력 및 출력 토큰 벡터의 차원 수(임베딩 크기)
            nhead=4,            # Multi-Head Attention의 Head 개수(Head당 16 / 4 = 4차원)
            dim_feedforward=32, # Feed Forward Network의 중간 은닉층 크기(16 → 32 → 16)
            dropout=0.1,        # 학습 시 일부 값을 10% 확률로 0으로 만들어 과적합 완화
            batch_first=True    # 입력 형태를 (batch_size, seq_len, d_model)로 설정
        )

        self.transformer = nn.TransformerEncoder(  # Transformer Encoder 전체 모델 구성
            encoder_layer,       # 위에서 정의한 Encoder 블록을 사용
            num_layers=2,        # Encoder 블록을 2개(2층) 쌓아 순차적으로 문맥 특징 학습
            enable_nested_tensor=False # Nested Tensor 자동 변환을 비활성화하고 일반 Tensor 사용
        )

        # 최종 분류층
        self.fc = nn.Linear(16, 3)

    def forward(self, x):
        # (batch, 4) -> (batch, 4, 1)
        x = x.unsqueeze(-1)
        x = self.embedding(x)    # (batch, 4, 1) -> (batch, 4, 16)
        x = x + self.feature_embedding   # 각 특성의 구분 정보 추가
        x = self.transformer(x)   # Self-Attention 수행
        x = x.mean(dim=1)         # 토큰 4개의 표현을 평균

        return self.fc(x)   # 3개 품종에 대한 Logits 반환

model = IrisTransformer()
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
epochs = 200  

for epoch in range(epochs):
    model.train()

    pred = model(x_train)
    loss = criterion(pred, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 20 == 0:
        print(f'Epoch {epoch+1:3d} / {epochs}, '
            f'loss: {loss.item():.4f}')

model.eval()   # 5. 모델 평가

with torch.no_grad():
    logits = model(x_test)
    pred = torch.argmax(logits, dim=1)

accuracy = accuracy_score(y_test.numpy(), pred.numpy())
print('실제값 :', y_test.numpy())
print('예측값 :', pred.numpy())
print(f'테스트 정확도 : {accuracy:.4f}')

# MLP와 Transformer의 차이
# 항목                MLP                       Transformer
# 주요 연산           Linear + 활성화 함수       Self-Attention + Feed Forward
# 특성 관계 학습      가중치를 통한 비선형 조합   특성 간 Attention 관계 학습
# 모델 복잡도         비교적 단순                상대적으로 복잡
# Iris 데이터 적합성  매우 적합                  가능하지만 다소 과한 구조
# 교육적 활용         신경망 기초                Attention 및 Transformer 구조 실습

# 중요한 점은 Transformer라고 해서 무조건 성능이 더 좋은 것은 아니라는 것이다. 
# Iris는 150개 샘플과 4개 특성만 있으므로, MLP나 SVM 같은 간단한 모델도 매우 좋은 분류 성능을 낼 수 있다.