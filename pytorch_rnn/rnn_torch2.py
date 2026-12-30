"""
LSTM(Long Short-Term Memory, 장단기 기억 신경망)
기존 RNN의 장기 의존성 문제를 개선한 순환 신경망이다.
은닉 상태(Hidden State)와 셀 상태(Cell State)를 이용하여 정보를 전달한다.

RNN  : 은닉 상태를 이용하여 순차 데이터 처리
LSTM : 은닉 상태와 셀 상태, 게이트를 이용하여 장기 의존성 문제 완화
GRU  : 은닉 상태와 두 개의 게이트를 이용하여 순차 데이터 처리

실습 목적
1. 연속된 숫자 3개를 입력하여 다음 숫자 1개를 예측한다.
2. 입력 데이터와 정답 데이터를 이용하여 숫자의 증가 패턴을 학습한다.
3. Many-to-One 구조의 순환 신경망 동작 원리를 이해한다.
4. 학습에 사용하지 않은 새로운 데이터를 입력하여 다음 숫자를 예측한다.
5. 동일한 학습 조건에서 RNN, LSTM, GRU의 예측 결과를 비교한다.
"""

# 실습 : RNN, LSTM, GRU를 이용하여 연속된 숫자 3개의 증가 패턴을 학습하고, 
# 새로운 숫자 3개가 입력되었을 때 다음 숫자 1개를 예측하는 실습이다.

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)  # 모델의 초기 가중치 및 난수 생성 결과 고정

# 1. 입력 데이터와 정답 데이터 생성
# 연속된 숫자 3개를 하나의 입력 시퀀스로 구성
x = np.array([[1,2,3], [2,3,4], [3,4,5], [4,5,6], [5,6,7], [6,7,8], [7,8,9], [8,9,10]], dtype=np.float32)

# 각 입력 시퀀스의 마지막 숫자 다음에 나타날 값을 정답으로 구성
y = np.array([4, 5, 6, 7, 8, 9, 10, 11], dtype=np.float32)

# 데이터 스케일링 : 입력값과 정답값의 크기를 줄여 학습 안정성 개선
scale = 10.0
x = x.reshape(-1, 3, 1) / scale  
y = y.reshape(-1, 1) / scale    
print('x.shape :', x.shape)   # (8, 3, 1)  # LSTM 입력 형태 : (샘플 수, 시퀀스 길이, 입력 특성 수)
print('y.shape :', y.shape)   # (8, 1)     # 정답 형태 : (샘플 수, 출력 특성 수)

x_tensor = torch.tensor(x)
y_tensor = torch.tensor(y)
dataset = TensorDataset(x_tensor, y_tensor)  # 입력과 정답을 하나의 데이터셋으로 구성

# 4개씩 미니 배치를 구성하고 매 Epoch 마다 샘플의 순서를 변경
train_loader = DataLoader(dataset, batch_size=4, shuffle=True)


# 2. LSTM 모델 구축(Many-to-One 방식)
class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()  # 부모 클래스의 초기화 메서드 호출

        # input_size=1   : 각 시점에 입력되는 특성 수, hidden_size=32 : 은닉 상태와 셀 상태의 크기
        # batch_first    : 입력 데이터의 첫 번째 차원을 배치 크기로 설정
        
        # RNN인 경우 
        # self.rnn = nn.RNN(input_size=1, hidden_size=32, batch_first=True)

        # LSTM인 경우
        # self.lstm = nn.LSTM(input_size=1, hidden_size=32, batch_first=True)
        
        # GRU인 경우
        self.gru = nn.GRU(input_size=1, hidden_size=32, batch_first=True)

        # 마지막 시점의 은닉 상태 32개를 예측값 1개로 변환
        self.dense = nn.Linear(32, 1)

    def forward(self, x):  # 순전파 과정 정의
        # output : 모든 시점에서 생성된 은닉 상태
        # hidden : 마지막 시점의 은닉 상태(Hidden State)
        
        # RNN인 경우 
        """
        output, hidden = self.rnn(x)
        output = self.dense(output[:, -1, :])
        return output
        """

        """
        # LSTM인 경우
        # cell   : 마지막 시점의 셀 상태(Cell State)
        # LSTM 모델 내부에서 처리되는 데이터의 차원과 크기 --> output.shape : (batch_size, 3, 32)
        output, (hidden, cell) = self.lstm(x)  
        # 마지막 시점의 은닉 상태를 이용하여 다음 숫자 1개를 예측
        output = self.dense(output[:, -1, :])  # output.shape : (batch_size, 1)
        return output  # 각 입력 시퀀스에 대한 다음 숫자 예측값 반환
        """

        # GRU인 경우
        output, hidden = self.gru(x)
        output = self.dense(output[:, -1, :])
        return output
    

model = LSTMModel()  # LSTM 모델 생성
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# 3. LSTM 모델 학습
epochs = 500  # 전체 학습 데이터를 500번 반복하여 학습

for epoch in range(epochs):
    model.train()  # 모델을 학습 모드로 전환

    total_loss = 0  # 현재 Epoch의 학습 손실을 누적할 변수

    for x_batch, y_batch in train_loader:  # 미니 배치 단위로 입력과 정답 추출
        optimizer.zero_grad()
        pred = model(x_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(x_batch)  # 배치별 손실 누적

    epoch_loss = total_loss / len(dataset)  # 전체 학습 데이터의 평균 손실 계산

    if (epoch + 1) % 50 == 0:  # 50 Epoch마다 학습 결과 출력
        print(f'Epoch {epoch + 1:03d}, loss: {epoch_loss:.6f}')

# 4. 학습 데이터를 이용한 예측
model.eval()  # 모델을 평가 모드로 전환

with torch.no_grad():
    pred = model(x_tensor)  # 전체 학습 데이터에 대한 다음 숫자 예측
    pred = pred.numpy().ravel() * scale  # 예측값을 원래 숫자 범위로 복원

actual = y.ravel() * scale  # 실제 정답도 원래 숫자 범위로 복원
print('예측값 :', np.round(pred, 2))  # [ 4.01 4.99 5.99 6.99  8.  9. 10. 10.99]
print('실제값 :', actual)             # [ 4.   5.   6.   7.    8.  9. 10. 11.]

# 5. 새로운 데이터를 이용한 예측
x_input = np.array([0, 1, 2], dtype=np.float32)

# LSTM 입력 형태로 변환하고 학습 데이터와 동일한 스케일링 적용
x_input = x_input.reshape(1, 3, 1) / scale
x_input_tensor = torch.tensor(x_input)

with torch.no_grad():
    new_pred = model(x_input_tensor)  # 입력된 숫자 3개를 이용하여 다음 숫자 예측
    new_pred = new_pred.item() * scale  # 예측값을 원래 숫자 범위로 복원

print('입력값 : [0, 1, 2]')        # [0, 1, 2]
print(f'예측값 : {new_pred:.4f}')  #  3.0355
print('기대값 : 3')   # 3