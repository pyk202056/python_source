# 실습3) LSTM으로 분류 모델 작성(감성 분류)
# 문장을 입력받아 긍정(1) 또는 부정(0)으로 분류하는 이진 분류 모델이다.
# 단어를 정수로 변환하고 Embedding과 LSTM을 이용하여 문장의 특징을 학습한다.

import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(42)  # 모델의 초기 가중치 및 난수 생성 결과 고정

# 1. 학습 데이터와 정답 데이터 생성
# 긍정 문장(10개)
positive_docs = [
    '멋진 작품이네요',
    '참 잘 만든 영화예요',
    '추천하고 싶은 영화입니다',
    '한 번 더 보고 싶네요',
    '참 재미 있어요',
    '아주 재밌네요',
    '생각보다 재밌네요',
    '너무 좋아요',
    '작품이 최고, 훌륭합니다',
    '정말 내용이 좋아요'
]

# 부정 문장(10개)
negative_docs = [
    '별로네요',
    '생각보다 지루하네요',
    '연기가 어색해요',
    '재미없어요',
    '내용이 재미없어요',
    '아주 지루하네요',
    '생각보다 재미없어요',
    '너무 별로네요',
    '너무 재미없어요',
    '연기가 너무 어색해요'
]

# 긍정 문장과 부정 문장을 하나의 학습 데이터로 구성
docs = positive_docs + negative_docs

# 각 문장에 대한 감성 분류 정답 : 긍정(1), 부정(0)
# [1] * len(positive_docs) : 긍정 문장의 개수만큼 1을 반복하여 리스트를 생성한다.  [1] * 12
# [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
labels = np.array([1] * len(positive_docs) + [0] * len(negative_docs), dtype=np.float32)
print('labels : ', labels) #  [1. 1. 1. 1. 1. 1. 1. 1. 1. 1. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]

# 2. 단어 사전 생성 및 정수 인코딩
# PAD : 문장의 길이를 맞추기 위한 패딩 토큰
# UNK : 단어 사전에 등록되지 않은 단어를 표현하는 토큰(Unknown Token)
word_index = {'<PAD>': 0, '<UNK>': 1}

for doc in docs:
    for word in doc.split():  # 문장을 공백 기준으로 분리(Tokenization)
        if word not in word_index:  # 단어 사전에 등록되지 않은 단어인 경우
            word_index[word] = len(word_index)  # 일반 단어는 2부터 번호 부여

print('단어 사전 :', word_index)  #  {'<PAD>': 0, '<UNK>': 1, '멋진': 2, '작품이네요': 3, ...

# 문장을 단어 번호 시퀀스로 변환(Integer Encoding)
x = []

for doc in docs:
    sequence = [word_index[word] for word in doc.split()]
    x.append(sequence)  # 정수 인코딩된 문장을 리스트에 추가

print('정수 인코딩 :', x)  #  [[2, 3], [4, 5, 6, 7], [8, 9, 10], [11, 12, 13, 14, 15], ...


# 3. 패딩(Padding) : 시퀀스 데이터를 하나의 배치로 처리하려면 문장의 길이를 동일하게 해야 한다.
maxlen = 5  # 각 문장의 최대 토큰 개수를 5개로 설정
padded_x = []

for sequence in x:
    sequence = sequence[-maxlen:]  # 최대 길이를 초과하면 뒤쪽 5개 토큰만 사용
    padding = [0] * (maxlen - len(sequence))  # 부족한 길이만큼 0 생성
    padded_x.append(padding + sequence)  # 앞부분에 0을 채우는 Pre-Padding

padded_x = np.array(padded_x)
print('패딩 결과 :\n', padded_x)
    # [[ 0  0  0  2  3]
    # [ 0  4  5  6  7]
    # [ 0  0  8  9 10]
    # [11 12 13 14 15]
    # [ 0  0  4 16 17]
    # ...
    
# Embedding 계층은 정수형 토큰 번호를 입력받으므로 torch.long 사용
x_tensor = torch.tensor(padded_x, dtype=torch.long)

# 이진 분류의 정답 데이터는 실수형 Tensor로 변환
y_tensor = torch.tensor(labels, dtype=torch.float32)

# 전체 단어 개수에 PAD와 UNK가 이미 포함되어 있으므로 +1을 하지 않는다.
word_size = len(word_index)

print('전체 토큰 개수 :', word_size)   # 33
print('x_tensor.shape :', x_tensor.shape)  # torch.Size([20, 5])
print('y_tensor.shape :', y_tensor.shape)  # torch.Size([20])

# 4. LSTM 감성 분류 모델 구축(Many-to-One 방식)
class SentimentLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        # 각 단어를 학습 가능한 8차원 실수 벡터로 표현
        self.embedding = nn.Embedding(
            num_embeddings=word_size,  # PAD와 UNK를 포함한 전체 토큰 개수
            embedding_dim=8,           # 각 단어를 표현하는 벡터의 크기
            padding_idx=0              # 패딩 번호 0의 임베딩은 학습하지 않음
        )

        # input_size=8   : 각 단어의 임베딩 벡터 크기
        # hidden_size=32 : 은닉 상태와 셀 상태의 크기
        # batch_first    : 첫 번째 차원을 배치 크기로 설정
        self.lstm = nn.LSTM(input_size=8, hidden_size=32, batch_first=True)

        # 마지막 은닉 상태 32개를 하나의 감성 분류 점수(Logit)로 변환
        self.dense = nn.Linear(32, 1)

    def forward(self, x):  # 순전파 과정 정의
        x = self.embedding(x)  # (batch_size, 5, 8)  # 단어 번호를 8차원 임베딩 벡터로 변환

        # output : 모든 시점에서 생성된 은닉 상태
        # hidden : 마지막 시점의 은닉 상태(Hidden State), cell : 마지막 시점의 셀 상태(Cell State)
        output, (hidden, cell) = self.lstm(x)
        # output.shape : (batch_size, 5, 32)
        # hidden.shape : (1, batch_size, 32)

        x = hidden[-1]  # (batch_size, 32)   마지막 LSTM 계층의 최종 은닉 상태만 추출
        x = self.dense(x)  # (batch_size, 1)   # 문장의 특징을 하나의 감성 분류 점수로 변환

        # 정답 데이터와 형태를 일치시키기 위해 두 번째 차원 제거
        return x.squeeze(1)  # (batch_size,)


model = SentimentLSTM()
print(model)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
epochs = 100

# 5. LSTM 모델 학습
for epoch in range(epochs):
    model.train()  # 모델을 학습 모드로 전환
    optimizer.zero_grad()
    output = model(x_tensor)  # 전체 문장에 대한 감성 분류 점수 계산
    loss = criterion(output, y_tensor)  # 예측값과 실제 정답 사이의 손실 계산
    loss.backward()
    optimizer.step()

    # 위의 순전파에서 계산된 출력을 이용하여 학습 정확도 계산
    with torch.no_grad():
        probability = torch.sigmoid(output)  # 분류 점수를 0~1 사이의 확률값으로 변환
        predicted = (probability >= 0.5).float()  # 0.5 이상은 긍정(1), 미만은 부정(0)
        accuracy = (predicted == y_tensor).float().mean()

    if (epoch + 1) % 10 == 0:
        print(
            f'Epoch {epoch + 1:03d}, loss: {loss.item():.4f}, accuracy: {accuracy.item():.4f}'
        )


# 6. 학습 데이터를 이용한 감성 분류
model.eval()  # 모델을 평가 모드로 전환

with torch.no_grad():
    output = model(x_tensor)  # 각 문장의 감성 분류 점수 계산
    probability = torch.sigmoid(output)  # Logit을 긍정 확률로 변환
    predicted = (probability >= 0.5).float()  # 긍정(1) 또는 부정(0)으로 분류

    # 예측값과 실제값이 일치하는 비율을 정확도로 계산
    accuracy = (predicted == y_tensor).float().mean()

print('\n[학습 데이터 감성 분류]')
print('학습 정확도 :', accuracy.item())
print('실제값 :', y_tensor.numpy().astype(int))
print('예측값 :', predicted.numpy().astype(int))
    # 실제값 : [1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0]
    # 예측값 : [1 1 1 1 1 1 1 1 1 1 0 0 0 0 0 0 0 0 0 0]

# 문장별 감성 분류 결과 출력
for doc, prob, pred in zip(docs, probability, predicted):
    sentiment = '긍정' if pred.item() == 1 else '부정'
    print(f'{doc} → {sentiment} (긍정 확률: {prob.item():.4f})')
    # 아주 재밌네요 → 긍정 (긍정 확률: 0.9994)
    # 생각보다 재밌네요 → 긍정 (긍정 확률: 0.9993)
    # ...

# 7. 새로운 문장의 감성 분류
new_docs = [
    '너무 내용이 지루하네요',
    '생각보다 좋아요',
    '무척 재미있는 영화는 아니네요',
    '작품 내용이 참 좋아요',
    '정말 연기가 별로네요',
    '작품이 매우 훌륭합니다'
]

print('\n[새로운 문장 감성 분류]')
with torch.no_grad():
    for new_doc in new_docs:
        # 기존 단어사전을 이용해 문장을 정수로 변환. 단어사전에 없는 단어는 UNK 토큰번호(1)로 변환
        sequence = [ word_index.get(word, word_index['<UNK>']) for word in new_doc.split()]
        sequence = sequence[-maxlen:]  # 최대 길이를 초과하면 뒤쪽 5개 토큰만 사용

        # 입력 문장이 비어 있거나 모든 토큰이 UNK인 경우 분류하지 않음
        # 학습한 실제 단어가 하나도 없으므로 신뢰할 만한 분류가 어렵다.
        if not sequence or all(word == word_index['<UNK>'] for word in sequence):
            print(f'{new_doc} → 분류 불가(학습된 단어 없음)')
            continue

        # 학습 데이터와 동일한 방법으로 Pre-Padding 적용
        # 문장의 길이가 maxlen보다 짧은 경우, 부족한 길이만큼 문장의 앞부분에 0을 추가하여 길이를 동일하게 만들기.
        padding = [0] * (maxlen - len(sequence))  # 부족한 길이만큼 0 생성
        sequence = padding + sequence   # 기존 시퀀스와 패딩결합 : 생성된 패딩+기존 시퀀스 ==>  0  0  0  +  3  7

        # 하나의 문장을 입력하므로 배치 크기는 1
        new_x = torch.tensor([sequence], dtype=torch.long)  # (1, 5)

        output = model(new_x)  # 새로운 문장의 감성 분류 점수 계산
        probability = torch.sigmoid(output).item()  # 긍정 확률 계산
        sentiment = '긍정' if probability >= 0.5 else '부정'

        print(f'{new_doc} → {sentiment} (긍정 확률: {probability:.4f})')

# [새로운 문장 감성 분류]
# 너무 내용이 지루하네요 → 부정 (긍정 확률: 0.0572)
# 생각보다 좋아요 → 긍정 (긍정 확률: 0.9855)
# 무척 재미있는 영화는 아니네요 → 분류 불가(학습된 단어 없음)
# 작품 내용이 참 좋아요 → 긍정 (긍정 확률: 0.9432)
# 정말 연기가 별로네요 → 부정 (긍정 확률: 0.0103)
# 작품이 매우 훌륭합니다 → 긍정 (긍정 확률: 0.9690)

# BCEWithLogitsLoss가 Sigmoid와 이진 교차 엔트로피를 함께 처리하므로 모델의 마지막 계층에는 Sigmoid X

# 학습 정확도가 높다고 해서 새로운 문장도 정확하게 분류하는 것은 아니다.
# 충분하고 다양한 학습 데이터를 확보하는 것이 중요하다.

# UNK(Unknown Token)는 학습하지 않은 단어를 처리하기 위한 특수 토큰이다.
# UNK를 사용하면 미등록 단어에 대한 KeyError를 방지할 수 있다.
# 그러나 새로운 단어의 의미까지 자동으로 학습하는 것은 아니다.