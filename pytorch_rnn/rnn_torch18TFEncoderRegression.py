# 실습) Transformer Encoder를 이용한 사인파 예측(Regression)

# Transformer Encoder를 이용하여 노이즈가 포함된 시계열 데이터의 패턴을 학습하고 
# 미래 수치를 예측하는 시계열 회귀(Time Series Regression) 실습.

# Transformer가 자연어 처리뿐만 아니라 주가, 기온, 전력 사용량, 센서 데이터 등의 
# 연속적인 수치 예측에도 활용될 수 있음을 이해하는 것이 목적.

"""
주요 학습 개념
학습개념                  설명                                        
Time Series              시간 순서에 따라 변화하는 데이터 처리
Sliding Window           과거 24개 데이터를 이용하여 다음 시점의 값 예측
Many-to-One              여러 시점의 입력으로 하나의 수치 출력
Data Leakage             시간 순서에 따른 데이터 분할로 미래 정보 유출 방지
Input Projection         수치 데이터를 Transformer가 처리할 벡터로 변환
Positional Embedding     학습 가능한 위치 벡터를 추가하여 순서 정보 반영
Multi-Head Self-Attention   과거 시점들 사이의 관계 및 중요도 학습
Transformer Encoder      Attention, FFN, Residual Connection, Layer Normalization 활용
Regression               연속적인 수치 예측
One-Step Prediction      실제 과거 관측값을 이용한 다음 시점 예측
Autoregressive Prediction  예측값을 다음 입력으로 재사용하여 연속 예측
Error Accumulation       자기회귀 예측에서 발생할 수 있는 오차 누적


활용 가능 분야 ------------
- 기온 및 기상 데이터 예측
- 전력 소비량 및 에너지 수요 예측
- 산업 설비의 센서 데이터 예측
- 서버의 CPU 및 메모리 사용량 예측
- 상품 판매량 및 수요 예측
- 로봇의 위치 및 속도 예측

학습 목표: Transformer Encoder의 Self-Attention과 위치 정보를 이용하여 시계열 데이터의 시간적 패턴을 학습하고, 
단일 시점 예측과 자기회귀 기반 연속 예측의 차이 및 오차 누적 현상을 이해한다.
"""

# 실습 취지 : Transformer가 자연어뿐 아니라 연속된 숫자나 시계열 데이터도 처리할 수 있음을 이해한다.
# 학습 목표 : 숫자 입력 -> Linear -> 위치 정보 -> Transformer Encoder -> 다음 숫자 예측
# 과거 24개의 값을 입력받아 다음 값 1개를 예측하는 Many-to-One 회귀 모델이다.

# 참고로 이번 실습은 Transformer의 Encoder만 사용하는 Many-to-One 회귀 모델이며, 
# 전체 Transformer의 Encoder-Decoder 구조를 사용하는 것은 아니다.

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import copy
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)  # 모델의 초기 가중치 고정
np.random.seed(42)     # 사인파 노이즈의 난수 고정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. 노이즈가 포함된 사인파 데이터 생성
xdata = np.linspace(0, 16 * np.pi, 600)  # 8주기의 사인파를 생성할 위치
sindata = (np.sin(xdata) + 0.05 * np.random.randn(len(xdata))).astype(np.float32)
seq_len = 24  # 과거 24개 수치를 사용하여 다음 수치 하나를 예측

# 입력 시퀀스와 정답 생성
x = np.array([sindata[i:i + seq_len] for i in range(len(sindata) - seq_len)])
y = sindata[seq_len:]  # 각 입력 시퀀스 바로 다음 시점의 값
x = torch.tensor(x, dtype=torch.float32).unsqueeze(-1)  # (샘플 수, 24, 1)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)  # (샘플 수, 1)
print("입력과 정답 shape:", x.shape, y.shape)

# 2. 시계열 순서에 따라 학습 70%, 검증 15%, 테스트 15%로 분리
# 검증 및 테스트의 입력에는 해당 시점까지 실제 관측된 값만 사용한다.
n_train = int(len(sindata) * 0.7) - seq_len  # 전체 시계열의 70% 지점까지의 정답
n_val = int(len(sindata) * 0.85) - seq_len  # 검증 데이터 마지막 정답 위치 다음의 샘플 번호
train_data = TensorDataset(x[:n_train], y[:n_train])
val_data = TensorDataset(x[n_train:n_val], y[n_train:n_val])
test_data = x[n_val:]  # 학습에 사용하지 않은 테스트 입력
actual = y[n_val:].numpy().ravel()  # 테스트 정답
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)  # 시퀀스 내부 순서는 유지
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

# 3. Transformer 회귀 모델(Many-to-One)
class TransformerRegressor(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_layer = nn.Linear(1, 32)  # 숫자 1개를 Transformer가 처리할 32차원 벡터로 변환
        self.position = nn.Parameter(torch.randn(1, seq_len, 32) * 0.02)  # 학습 가능한 위치 벡터
        
        layer = nn.TransformerEncoderLayer(
            d_model=32, nhead=4, dim_feedforward=64, dropout=0.1, batch_first=True
        )  # Multi-Head Attention + Add & Norm + FFN
        
        self.encoder = nn.TransformerEncoder(layer, num_layers=1)  # Encoder 블록을 하나만 사용
        self.dense = nn.Linear(32, 1)  # 마지막 토큰의 특징을 다음 숫자 1개로 변환

    def forward(self, x):  # x: (배치, 24, 1)
        x = self.input_layer(x) + self.position  # 숫자 임베딩에 시퀀스 내부의 위치 정보 추가
        x = self.encoder(x)  # 모든 과거 시점의 관계를 Self-Attention으로 계산. (배치, 24, 32)
        return self.dense(x[:, -1, :])  # 마지막 위치의 문맥 벡터로 다음 숫자 예측. (배치, 1)

model = TransformerRegressor().to(device)
criterion = nn.MSELoss()  # 회귀 문제이므로 평균제곱오차 사용
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

# 4. 모델 학습 및 검증
def run_epoch(loader, training=False):
    model.train(training)  # 학습/평가 모드 전환
    total_loss = 0.0  # 전체 배치 손실을 누적할 변수

    with torch.set_grad_enabled(training):  # 검증 시 기울기 계산하지 않음
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)  # 데이터와 모델의 실행 장치 일치
            if training:
                optimizer.zero_grad()  # 이전 기울기 초기화
            loss = criterion(model(xb), yb)  # 예측값과 정답 사이의 MSE 계산
            if training:
                loss.backward()  # 역전파
                optimizer.step()  # 가중치 수정
            
            total_loss += loss.item() * len(xb)  # 배치별 손실을 샘플 수만큼 누적

    return total_loss / len(loader.dataset)  # 전체 샘플의 평균 손실

epochs = 25  # 최대 반복 학습 횟수
best_loss, best_state = float("inf"), None  # 검증 손실이 가장 낮은 모델 저장

for epoch in range(1, epochs + 1):
    train_loss = run_epoch(train_loader, training=True)  # 학습
    val_loss = run_epoch(val_loader)  # 검증
    if val_loss < best_loss:  # 검증 손실이 개선되면 가중치 보관
        best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())

    if epoch == 1 or epoch % 5 == 0:
        print(f"Epoch {epoch:02d}, loss: {train_loss:.5f}, val_loss: {val_loss:.5f}", flush=True)

model.load_state_dict(best_state)  # 가장 좋은 검증 모델 복원
model.eval()  # Dropout 비활성화

# 5. 테스트 구간의 다음 값 예측
with torch.inference_mode():  # 예측 과정에서는 기울기 계산 비활성화
    one_step = model(test_data.to(device)).cpu().numpy().ravel()  # 실제 과거 관측값으로 각각의 다음 값 예측

    # 자기회귀 예측 : 테스트 구간의 처음부터 예측값만 사용하여 이후 값 생성
    window = test_data[0:1].to(device)  # 처음에는 실제 과거 24개를 입력으로 사용
    future = []  # 테스트 구간의 연속 예측값 저장

    for _ in range(len(actual)):
        next_value = model(window)  # 다음 숫자 하나 예측
        future.append(next_value.item())
        window = torch.cat([window[:, 1:, :], next_value.unsqueeze(1)], dim=1)  # 가장 오래된 값 제거, 예측값 추가

print("One-Step MSE:", np.mean((actual - one_step) ** 2))
print("Autoregressive MSE:", np.mean((actual - np.array(future)) ** 2))

# 6. 테스트 구간의 실제값과 예측값 시각화
plt.plot(actual, label="Actual")
plt.plot(one_step, label="One-Step")
plt.plot(future, label="Autoregressive")
plt.legend()
plt.tight_layout()
plt.show()

# One-Step은 실제 관측값을 이용하므로 자기회귀 예측보다 오차 누적이 적다.
# 자기회귀 예측에서는 이전 예측 오차가 다음 입력에 반영되어 문맥이 달라질 수 있다.
