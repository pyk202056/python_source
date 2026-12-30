import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# RNN(Recurrent Neural Network, 순환 신경망)
# 순서가 있는 데이터를 처리하는 신경망이다.
# 이전 시점의 정보를 은닉 상태(hidden state)에 반영하면서 다음 값을 예측한다.
# 시계열 데이터, 자연어 처리, 음성 인식 등에 활용된다.

# 실습 : 노이즈가 포함된 사인파 데이터를 이용한 RNN 예측 모델
# 노이즈가 포함된 사인파 데이터를 RNN에 학습시켜, 과거 50개의 연속된 값을 보고 다음 시점 값 하나를 예측하는 모델 작성.
# 쉽게 말하면 RNN에게 사인파의 상승, 하강, 반복되는 흐름을 학습시킨 후, 앞으로 어떤 값이 나타날지 예측하도록 하는 실습.

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 1. 사인파 데이터 생성
np.random.seed(42)
torch.manual_seed(42)

xdata = np.linspace(0, 24 * np.pi, 600)  # 12주기의 사인파를 만들기 위한 600개의 데이터 생성

# 사인파에 무작위 노이즈를 추가하여 실제 시계열 데이터와 유사하게 구성
sindata = np.sin(xdata) + 0.1 * np.random.randn(len(xdata))
sindata = sindata.astype(np.float32)  # PyTorch 모델 학습에 사용할 32비트 실수형으로 변환
print('sindata:', sindata[:5])  # [0.04967142 0.11171494 0.31386513 ...]
plt.plot(sindata)
plt.title('Sine Wave with Noise')
plt.show()

# 2. 입력 데이터와 정답 데이터 생성
n_rnn = 50                       # 한 번의 예측에 사용할 이전 시점의 데이터 개수
n_sample = len(sindata) - n_rnn   # 입력 시퀀스와 정답을 구성할 수 있는 전체 샘플 개수

# RNN 입력 데이터 형태 : (샘플 수, 시퀀스 길이, 입력 특성 수)
x = np.zeros((n_sample, n_rnn, 1), dtype=np.float32)

# 각 입력 시퀀스에 대한 다음 시점의 정답 값 1개를 저장할 배열
t = np.zeros((n_sample, 1), dtype=np.float32)

# 슬라이딩 윈도우(Sliding Window) 방식으로 학습 데이터 생성
# 연속된 50개의 값을 입력으로 사용하고 그 다음 값 1개를 정답으로 사용
for i in range(n_sample):
    x[i, :, 0] = sindata[i:i + n_rnn]  # i번째부터 연속된 50개의 데이터를 입력으로 저장
    t[i, 0] = sindata[i + n_rnn]       # 입력 시퀀스 바로 다음 시점의 값을 정답으로 저장

print(x.shape)    # (550, 50, 1) : 550개 샘플, 50개 시점, 1개 입력 특성
print(t.shape)    # (550, 1) : 550개 샘플, 각 샘플당 정답 1개

x = torch.tensor(x)  # NumPy 입력 배열을 PyTorch Tensor로 변환
t = torch.tensor(t)  # NumPy 정답 배열을 PyTorch Tensor로 변환

# 3. 학습 데이터와 검증 데이터 분리
split = int(len(sindata) * 0.8)  # 원본 시계열 데이터의 80% 지점을 학습 구간의 끝으로 설정
train_size = split - n_rnn  # 입력 시퀀스 길이를 제외하여 학습 샘플 개수 계산

x_train, t_train = x[:train_size], t[:train_size]  # 앞부분 430개 샘플을 학습 데이터로 사용
x_val, t_val = x[train_size:], t[train_size:]      # 나머지 120개 샘플을 검증 데이터로 사용

train_dataset = TensorDataset(x_train, t_train)  # 입력 데이터와 정답 데이터를 하나의 데이터셋으로 구성

# 32개씩 미니 배치를 구성하고 매 Epoch마다 샘플의 순서를 무작위로 변경
# 각 샘플 내부의 시계열 데이터 순서는 변경되지 않는다.
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

# 4. Simple RNN 모델 구축(Many-to-One 방식)
class RNNModel(nn.Module):  # PyTorch의 nn.Module을 상속받아 RNN 모델 정의
    def __init__(self):
        super().__init__()  # 부모 클래스의 초기화 메서드 호출

        # input_size=1: 각 시점에 입력되는 특성 수. hidden_size=32: 각 시점에서 생성되는 은닉상태 크기
        # batch_first    : 입력 데이터의 첫 번째 차원을 배치 크기로 설정
        self.rnn = nn.RNN(input_size=1, hidden_size=32, batch_first=True)

        # 32개의 은닉 상태 특성을 다음 시점의 예측값 1개로 변환
        self.dense = nn.Linear(32, 1)

    def forward(self, x):  # 입력 데이터가 모델을 통과하는 순전파 과정 정의
        # output : 모든 시점에서 생성된 은닉 상태,  hidden : 마지막 시점의 은닉 상태
        output, hidden = self.rnn(x)

        # output.shape : (batch_size, 50, 32)
        # 마지막 시점의 은닉 상태만 추출하여 Linear 계층에 전달
        # 이전 50개 시점의 정보가 반영된 은닉 상태를 이용해 다음 값 예측
        # Many : 50개 시점의 데이터를 입력받는다.  One : 다음 시점의 예측값 하나를 출력한다.
        output = self.dense(output[:, -1, :])  # Many-to-One 방식
            # 첫 번째 : : 모든 배치, -1 : 마지막 시점만 선택, 마지막 : : 모든 은닉 상태 특성(32개)

            # 입력 데이터 x   (32, 50, 1) 32개 샘플 × 50개 시점 × 입력 특성 1개
            # -> output, hidden = self.rnn(x)  (32, 50, 32)  모든 시점의 은닉 상태 반환
            # -> output = output[:, -1, :]     (32, 32)  마지막 시점의 은닉 상태만 선택 <Many-to-One 구조의 핵심>
            # -> output = self.dense(output)   최종 출력 : (32, 1)  각 샘플의 다음 시점 예측값 1개 반환

        # output = self.dense(output)  :  은닉상태 선택 -> 모든 시점 : Many-to-Many 방식
            # 최종 출력 : (32, 50, 1)
            # 모든 시점의 은닉 상태를 사용하는지, 마지막 시점의 은닉 상태만 사용하는지에 따라 구조가 달라짐.

        return output  # 각 입력 시퀀스에 대한 다음 시점의 예측값 반환

model = RNNModel()  # 정의한 RNN 모델의 인스턴스 생성
criterion = nn.MSELoss()  # 실제값과 예측값의 차이를 제곱한 평균을 손실값으로 사용
# Adam 최적화 알고리즘을 이용하여 학습률 0.003으로 모델의 가중치 수정
optimizer = torch.optim.Adam(model.parameters(), lr=0.003)

# 5. RNN 모델 학습
loss_list = []  # 각 Epoch에서 계산된 평균 학습 손실을 저장할 리스트

for epoch in range(200):  # 전체 학습 데이터를 총 200회 반복하여 학습
    model.train()  # 모델을 학습 모드로 전환

    total_loss = 0  # 현재 Epoch의 전체 학습 손실을 누적하기 위한 변수
    for x_batch, t_batch in train_loader:  # 미니 배치 단위로 입력 데이터와 정답 데이터 추출
        optimizer.zero_grad()
        output = model(x_batch)  # 입력 데이터를 RNN 모델에 전달하여 다음 시점의 값 예측
        loss = criterion(output, t_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(x_batch)  # 배치의 평균 손실에 샘플 수를 곱하여 누적

    train_loss = total_loss / len(train_dataset)  # 전체 학습 샘플에 대한 평균 손실 계산

    loss_list.append(train_loss)  # 현재 Epoch의 평균 학습 손실 저장

    if (epoch + 1) % 20 == 0:  # 20 Epoch마다 학습 결과 출력
        print(f'Epoch {epoch + 1:03d}, loss: {train_loss:.5f}')

plt.plot(loss_list)
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.show()


# 6. RNN 모델을 이용한 예측
model.eval()  # 모델을 평가 모드로 전환

with torch.no_grad():  # 예측 과정에서는 기울기 계산이 필요하지 않으므로 비활성화
    # 방법 1. One-Step Prediction(다음 값 예측)
    # 실제 관측값으로 구성된 입력 시퀀스를 이용하여 각각의 다음 값을 예측
    # 이전 예측값을 다시 입력하지 않으므로 예측 오차가 연속적으로 누적되지 않는다.
    one_step = model(x_val).numpy().flatten()  # 검증 데이터 예측 결과를 1차원 NumPy 배열로 변환

    # 방법 2. Autoregressive Prediction(자기회귀 예측)
    # 모델이 예측한 값을 다음 시점의 입력으로 사용하여 미래 값을 연속적으로 예측
    # 예측이 반복될수록 이전 예측값의 오차가 누적될 수 있다.
    pred = sindata[split - n_rnn:split].copy()  # 학습 구간의 마지막 50개 실제값을 초기 입력으로 사용

    for i in range(len(x_val)):  # 검증 데이터 개수만큼 미래 예측 반복
        input_data = pred[-n_rnn:].reshape(1, n_rnn, 1)  # 가장 최근 50개의 값을 추출하여 RNN 입력 형태로 변환

        # 입력 형태 : (배치 크기 1, 시퀀스 길이 50, 입력 특성 1)
        input_tensor = torch.tensor(input_data, dtype=torch.float32)
        yhat = model(input_tensor)  # 가장 최근 50개의 값을 이용하여 다음 시점의 값 예측
        pred = np.append(pred, yhat.item())  # 예측값을 배열에 추가하여 다음 예측의 입력으로 사용

    future = pred[n_rnn:]  # 초기 입력값 50개를 제외하고 새롭게 예측한 값만 추출\

    # 다만 One-Step Prediction과 Autoregressive Prediction은 서로 다른 RNN 모델을 사용하는 것이 아니라, 
    # 동일하게 학습된 RNN 모델에 어떤 데이터를 입력하느냐에 따른 예측 방식의 차이다.


# 7. 실제값과 예측값 비교
actual = t_val.numpy().flatten()  # 검증 데이터의 실제 정답을 1차원 NumPy 배열로 변환

plt.figure(figsize=(12, 4))
plt.plot(actual, label='Actual')
plt.plot(one_step, '--', label='One-Step Prediction')
plt.plot(future, '--', label='Future Prediction')
plt.title('RNN Prediction Comparison')
plt.xlabel('Time Step')
plt.ylabel('Value')
plt.legend()
plt.show()

# 8. 평균제곱오차(MSE)를 이용한 예측 성능 평가
# MSE(Mean Squared Error) : 실제값과 예측값의 차이를 제곱한 후 평균을 계산
# MSE가 작을수록 예측값이 실제값에 가깝다는 의미이다.
print('One-Step MSE :', np.mean((actual - one_step) ** 2))
print('Future MSE   :', np.mean((actual - future) ** 2))