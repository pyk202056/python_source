# 실습11) LSTM RNN을 이용한 다항 분류(감성 분류)  - Multi-class Classification
# 문장 하나를 부정(0), 중립(1), 긍정(2) 중 하나로 분류한다.
# 출력층과 손실 함수의 이해를 위해 모든 문장을 두 단어로 구성한다.

import torch
import torch.nn as nn

torch.manual_seed(42)  # 모델 초기 가중치 및 난수 생성 결과 고정

# 1. 학습 데이터와 정답 데이터 생성
docs = [
    '상품이 별로예요', '배송이 느려요', '품질이 나빠요',
    '포장이 별로예요', '디자인이 나빠요', '서비스가 별로예요',
    '상품이 무난해요', '배송이 보통이에요', '품질이 보통이에요',
    '포장이 무난해요', '디자인이 보통이에요', '서비스가 무난해요',
    '상품이 좋아요', '배송이 빨라요', '품질이 좋아요',
    '포장이 깔끔해요', '디자인이 좋아요', '서비스가 친절해요'
]

labels = [0] * 6 + [1] * 6 + [2] * 6   # 부정(6개),중립(6개),긍정(6개): 클래스별 정답레이블을 6개씩 생성
print(labels) # [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]
class_names = ['부정', '중립', '긍정']  # 정답 번호를 실제 분류 이름으로 변환

# 2. 단어 사전 생성 및 정수 인코딩
words = sorted({word for doc in docs for word in doc.split()})  # 문장 전체에서 중복 없는 단어 추출
word_index = {word: i for i, word in enumerate(words)}  # 각 단어에 고유한 정수 번호 부여
vocab_size = len(word_index)  # 전체 어휘 크기

def encode(texts):
    # 이번 실습은 패딩을 생략하므로 각 문장이 두 단어인지, 등록된 단어인지 확인한다.
    sequences = [text.split() for text in texts]
    if any(len(seq) != 2 or any(w not in word_index for w in seq) for seq in sequences):
        raise ValueError('학습 사전에 등록된 두 단어로 문장을 구성해 주세요.')
    
    return torch.tensor([[word_index[w] for w in seq] for seq in sequences], dtype=torch.long)

x = encode(docs)  # (18, 2): 18개 문장, 각 문장은 단어 2개
y = torch.tensor(labels, dtype=torch.long)  # (18,): CrossEntropyLoss는 정수형 클래스 번호를 사용
print('입력 데이터 크기:', x.shape)   # [18, 2]
print('정답 데이터 크기:', y.shape)   # [18]

# 3. Simple RNN 모델 구축(Many-to-One 방식)
class SentimentRNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 8)  # 각 단어를 학습 가능한 8차원 벡터로 변환
        self.rnn = nn.LSTM(input_size=8, hidden_size=16, batch_first=True)  # 문장의 순서와 특징 학습
        self.dense = nn.Linear(16, 3)  # 부정, 중립, 긍정에 대한 분류 점수 3개 출력

    def forward(self, x):
        x = self.embedding(x)  # (batch_size, 2, 8)
        output, hidden = self.rnn(x)  # output: (batch_size, 2, 16)
        logits = self.dense(output[:, -1, :])  # 마지막 시점의 은닉 상태만 사용: (batch_size, 3)
        return logits   # CrossEntropyLoss를 사용하므로 Softmax는 적용하지 않는다.

model = SentimentRNN()
criterion = nn.CrossEntropyLoss()  # 여러 클래스 중 하나를 분류하는 다중 클래스 손실 함수
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # 모델의 가중치 수정

# 4. 모델 학습
epochs = 100

for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()  # 이전 기울기 초기화
    logits = model(x)  # 모든 학습 문장의 클래스별 분류 점수 계산
    loss = criterion(logits, y)  # 분류 점수와 정수형 정답 번호를 이용하여 손실 계산
    loss.backward()  # 역전파
    optimizer.step()  # 가중치 수정

    if (epoch + 1) % 20 == 0:
        accuracy = (logits.argmax(dim=1) == y).float().mean().item()  # 현재 출력과 정답 비교
        print(f'Epoch {epoch + 1:03d}, loss: {loss.item():.4f}, accuracy: {accuracy:.4f}')

# 5. 새로운 문장의 감성 분류
model.eval()
new_docs = ['포장이 좋아요', '상품이 보통이에요', '디자인이 별로예요']  # 학습 목록에 없는 단어 조합
new_x = encode(new_docs)  # 기존 단어 사전을 이용하여 정수 인코딩

with torch.inference_mode():
    logits = model(new_x)  # 각 문장의 분류 점수 3개 출력
    probs = torch.softmax(logits, dim=1)  # 각 문장의 3개 점수를 합계가 1인 확률값으로 변환
    predicted = torch.argmax(probs, dim=1)  # 확률이 가장 높은 클래스 번호 선택

for doc, prob, pred in zip(new_docs, probs, predicted):
    print(f'{doc} → {class_names[pred.item()]}')
    print(f'부정: {prob[0]:.4f}, 중립: {prob[1]:.4f}, 긍정: {prob[2]:.4f}')

"""
장이 좋아요 → 긍정
부정: 0.0009, 중립: 0.0005, 긍정: 0.9986
상품이 보통이에요 → 중립
부정: 0.0014, 중립: 0.9984, 긍정: 0.0003
디자인이 별로예요 → 부정
부정: 0.9988, 중립: 0.0004, 긍정: 0.0007
"""

# 주의: 이 코드는 다항 분류의 원리를 설명하는 소규모 실습이다.
# 출력된 정확도는 학습 데이터의 정확도이며 실제 일반화 성능을 검증한 값이 아니다.
