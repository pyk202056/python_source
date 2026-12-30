# 실습) Transformer Encoder를 이용한 사인파 예측(Regression)
# Transformer Encoder를 이용하여 시계열 데이터의 시간적 패턴을 학습하고, 
# 과거 데이터를 기반으로 미래의 수치를 예측하는 시계열 회귀(Time Series Regression) 실습
# RNN, LSTM, GRU와 같은 순환 신경망을 사용하지 않고, Self-Attention을 통해 과거 시점 간의 관계를 학습한다.
# 또한 One-Step 예측과 자기회귀(Autoregressive) 예측의 차이를 이해하는 것이 목적이다.

# 실습 취지 : Transformer가 자연어뿐 아니라 연속된 숫자와 시계열 데이터도 처리할 수 있음을 이해한다.
# 학습 목표 : 수치형 입력 -> 임베딩 -> 위치 정보 추가 -> Transformer Encoder -> 다음 수치 예측
# 과거 24개의 값을 입력받아 다음 값 1개를 예측하는 Many-to-One 회귀 모델이다.
# 분류 모델과 달리 출력층은 실수값 1개를 반환하며, 손실 함수는 MSELoss를 사용한다.
# Transformer Encoder를 이용하여 시계열 데이터의 시간적 관계와 변화 패턴을 학습하고, 
# Many-to-One 회귀 모델을 구축하며, 단일 시점 예측과 자기회귀 기반 연속 예측의 차이 및 오차 누적 현상 이해.

# 참고로 이 실습에서는 전체 Transformer의 Encoder-Decoder 구조가 아닌 Encoder만을 사용한 
# 시계열 예측 모델을 구축한다.


import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import copy
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)
np.random.seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. 노이즈가 포함된 사인파 데이터 생성
xdata = np.linspace(0, 16 * np.pi, 600)  # 8주기의 사인파를 600개의 수치로 구성
sindata = (np.sin(xdata) + 0.05 * np.random.randn(len(xdata))).astype(np.float32)
seq_len = 24  # 과거 24개 시점의 값을 사용하여 바로 다음 값을 예측

# 입력 시퀀스와 정답 생성(Sliding Window)
x = np.array([sindata[i:i + seq_len] for i in range(len(sindata) - seq_len)])
y = sindata[seq_len:]  # 각 입력 시퀀스의 바로 다음 시점 값이 정답

x = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)  # (576, 24, 1)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)  # (576, 1)
print('x.shape :', x.shape, ', y.shape :', y.shape)

# 2. 학습 / 검증 / 테스트 데이터 분리
# 시계열의 순서를 유지하며 정답 시점을 기준으로 분리한다.
train_end = int(len(sindata) * 0.7) - seq_len  # 전체 시계열의 70% 지점까지 학습 정답으로 사용
val_end = int(len(sindata) * 0.85) - seq_len   # 70~85% 구간을 검증 정답으로 사용

train_data = TensorDataset(x[:train_end], y[:train_end])
val_data = TensorDataset(x[train_end:val_end], y[train_end:val_end])
x_test, y_test = x[val_end:], y[val_end:]  # 마지막 15% 구간을 최종 테스트에 사용

# 입력 시퀀스 내부의 시간 순서는 그대로 유지하고 샘플의 순서만 섞는다.
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

# 3. Transformer Encoder 회귀 모델 구축(Many-to-One)
class TransformerRegressor(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Linear(1, 32)  # 각 시점의 수치 1개를 32차원 벡터로 변환
        # 각 시점의 순서를 구분하기 위한 학습 가능한 위치 임베딩
        self.position = nn.Parameter(torch.zeros(1, seq_len, 32))

        # Multi-Head Self-Attention, Add & Norm, FFN을 포함하는 내장 계층
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=32,          # 각 토큰(시점)의 벡터 크기
            nhead=4,             # Attention Head 개수(Head당 8차원)
            dim_feedforward=64,  # Feed Forward Network의 중간층 크기
            dropout=0.1,         # 과적합 완화
            batch_first=True     # 입력 형태: (배치, 시퀀스 길이, 특성 수)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.dense = nn.Linear(32, 1)  # 마지막 시점의 문맥 벡터를 예측값 1개로 변환

    def forward(self, x):
        x = self.embedding(x)  # (batch, 24, 1) -> (batch, 24, 32)
        x = x + self.position  # 각 시점의 임베딩에 위치 정보 추가
        x = self.encoder(x)    # 과거 24개 시점 사이의 관계를 학습 (batch, 24, 32)

        # 모든 입력 시점은 예측 대상보다 과거이므로 Causal Mask가 필요하지 않다.
        x = x[:, -1, :]       # 마지막 시점의 문맥 벡터 추출 (batch, 32)
        return self.dense(x)  # 다음 시점의 실수값 예측 (batch, 1)

model = TransformerRegressor().to(device)
criterion = nn.MSELoss()  # 예측값과 실제값의 평균제곱오차 계산
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 4. 모델 학습 및 검증
def run_epoch(loader, training=False):
    model.train(training)  # True: 학습 모드, False: 평가 모드

    total_loss = 0.0

    with torch.set_grad_enabled(training):  # 검증 과정에서는 기울기 계산 비활성화
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            if training:
                optimizer.zero_grad()  # 이전 배치의 기울기 초기화

            pred = model(x_batch)  # Transformer로 다음 수치 예측
            loss = criterion(pred, y_batch)  # 예측값과 정답의 손실 계산

            if training:
                loss.backward()  # 역전파
                optimizer.step()  # 가중치 수정

            total_loss += loss.item() * len(x_batch)  # 배치 손실을 샘플 수에 맞춰 누적
    return total_loss / len(loader.dataset)  # 전체 샘플의 평균 손실

epochs = 35
best_loss, best_state = float('inf'), None

for epoch in range(epochs):
    train_loss = run_epoch(train_loader, training=True)
    val_loss = run_epoch(val_loader)

    if val_loss < best_loss:  # 검증 손실이 가장 낮은 모델의 가중치를 보관
        best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())

    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f'Epoch {epoch + 1:02d}, loss: {train_loss:.5f}, val_loss: {val_loss:.5f}', flush=True)

model.load_state_dict(best_state)  # 검증 손실이 가장 낮았던 모델 복원

# 5. 테스트 데이터 예측
model.eval()

with torch.no_grad():
    # One-Step Prediction: 매 시점의 실제 과거 관측값을 이용하여 다음 값 예측
    one_step = model(x_test.to(device)).cpu().numpy().ravel()

    # Autoregressive Prediction: 초기 24개 실제값 이후에는 예측값을 다시 입력하여 연속 예측
    window = x_test[:1].to(device)  # 테스트 구간 직전의 실제값 24개
    future = []  # 연속적으로 생성된 예측값 저장

    for _ in range(len(y_test)):
        next_value = model(window)  # 다음 시점의 값 1개 예측
        future.append(next_value.item())
        # 가장 오래된 시점의 값을 제거하고 새 예측값을 추가해 길이 24 유지
        window = torch.cat([window[:, 1:, :], next_value.unsqueeze(1)], dim=1)

actual = y_test.numpy().ravel()
print('One-Step MSE :', np.mean((actual - one_step) ** 2))
print('Autoregressive MSE :', np.mean((actual - np.array(future)) ** 2))

# 6. 테스트 구간의 실제값과 예측값 시각화
plt.plot(xdata[val_end + seq_len:], actual, label='Actual')
plt.plot(xdata[val_end + seq_len:], one_step, label='One-Step')
plt.plot(xdata[val_end + seq_len:], future, '--', label='Autoregressive')
plt.xlabel('Time')
plt.ylabel('Value')
plt.legend()
plt.tight_layout()
plt.show()

# One-Step은 매 시점까지 관측된 실제값을 입력으로 사용한다.
# 자기회귀 예측은 이전 예측값을 다시 입력하므로 오차가 누적될 수 있다.
