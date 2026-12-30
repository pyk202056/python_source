# 실습4) RNN을 이용한 텍스트 생성
# 문맥을 반영해 다음 단어를 예측하여 텍스트를 생성한다.
# 전체 단어 사전에서 다음 단어 하나를 선택하는 다중 클래스 분류 모델이다.
# 예측한 단어를 다음 입력에 추가하여 연속적으로 새로운 단어를 생성한다.

import re
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)  # 모델의 초기 가중치 및 난수 생성 결과 고정

# 1. 학습 데이터 생성
text = """경마장에 있는 말이 뛰고 있다
그의 말이 법이다
가는 말이 고와야 오는 말이 곱다"""

# text = """올해로 4년 차를 맞은 이번 행사는 지난해보다 규모가 커졌다. 크리스마스 소품과 수공예품을 파는 지난해보다 10개 늘어난 50개가 참여하고 푸드트럭도 5대 늘어난 20대가 운영된다.
# 청담대교 아래에는 오두막 8동으로 꾸민 유럽형 크리스마스 마을이 처음 들어선다. 이 중 5개 동에서는 호떡, 붕어빵, 군고구마, 뱅쇼 등 겨울철 먹거리를 판매한다. 3개 동에서는 크리스마스 소품을 판다.
# 마을에는 12m 높이 대형 트리와 회전목마가 마련된다. 회전목마는 마켓존·푸드존에서 합산 2만원 이상 구매하거나 한강버스 탑승을 인증하면 무료로 탈 수 있다. 만원 미만 구매 시에는 1000원에 이용할 수 있다.
# 자양역 하부 특성을 살린 기차 테마 포토존과 사이버트럭에 탄 산타·루돌프 포토존 등 볼거리도 마련된다.
# 먹거리존에서는 다회용기를 사용하고 실내 취식 공간을 운영한다.
# 행사 기간 매일 오후 3시부터 8시까지 버스킹, 재즈, 뮤지컬 공연이 이어진다. 오후 6시·7시·8시 정각에는 눈 내리는 풍경을 연출하는 '스노우 샤워'가 진행된다. 사전 예약을 통한 미니 리스·스노우 볼 만들기와 현장 무료 체험 프로그램도 운영된다.
# 뚝섬한강공원에서는 크리스마스 지팡이 사탕을 주제로 한 '한강플플 크리스마스 캔디케인(18~27일)'과 핀란드식 야외 사우나를 즐기는 '한강 나이트 사우나' 등 연계 행사도 함께 열린다.
# """

# 2. 토큰화(Tokenization) 및 단어 사전 생성
# 단어 단위로 문장을 토큰화하는 함수
def tokenize(sentence):
    sentence = sentence.lower()  # 영문자가 포함된 경우 소문자로 변환
    sentence = re.sub(r'[^\w\s]', ' ', sentence)  # 문장부호 및 특수문자를 공백으로 변경
    return sentence.split()  # 문장을 공백 기준으로 분리

words = tokenize(text)        # 전체 학습 문장을 단어 단위로 분리
# print('words : ', words)      # ['경마장에', '있는', '말이', ...
word_counts = Counter(words)  # 각 단어의 등장 빈도 계산
# print('word_counts : ', word_counts)  #  Counter({'말이': 4, '경마장에': 1, ...

# 빈도수가 높은 단어부터 번호를 부여(0은 패딩용)
word_index = {
    word: index + 1 for index, (word, count) in enumerate(word_counts.most_common())
}

# EOS(End of Sentence) : 문장의 종료를 나타내는 특수 토큰
# 단어 사전에 문장의 끝을 나타내는 특수 토큰(EOS)을 추가하고 새로운 번호를 부여하는 코드이다.
# EOS 토큰을 사용하는 이유 : 모델에게 다음 단어뿐만 아니라 문장이 언제 끝나는지도 학습시키기 위해.
# EOS 토큰이 있는 경우 : 경마장에 있는 말이 뛰고 있다 EOS  <= EOS 토큰이 예측되면 텍스트 생성 종료.
word_index['<EOS>'] = len(word_index) + 1
print('단어 사전 :', word_index)  # {'말이': 1, '경마장에': 2, '있는': 3, ...

# vocab_size는 Embedding 계층에서 처리할 전체 토큰 개수이며, 다음 단어를 예측하는 출력계층의 클래스 개수 결정.
# 실제 단어 및 EOS 토큰 개수에 패딩 번호 0을 포함
# +1을 하지 않으면 Embedding에서 사용할 수 있는 토큰 번호는 0~5가 되므로, 
# EOS 번호인 6을 입력했을 때 인덱스 범위 오류가 발생할 수 있다.
vocab_size = len(word_index) + 1
print('전체 토큰 개수 :', vocab_size)

# 3. 정수 인코딩 및 학습 시퀀스 생성 . 문장을 단어 번호 시퀀스로 변환(Integer Encoding)
def texts_to_sequences(sentence):
    return [word_index[word] for word in tokenize(sentence)]

encoded = texts_to_sequences(text)
print('정수 인코딩 :', encoded)   # [2, 3, 1, 4, 5, 6, 1, 7, 8, 1, 9, 10, 1, 11]

# 훈련 데이터 작성
sequences = []

for line in text.split('\n'):  # 줄 단위로 문장 분리
    enco = texts_to_sequences(line)  # 문장을 단어 번호 시퀀스로 변환
    enco.append(word_index['<EOS>'])  # 각 문장의 마지막에 문장 종료 토큰 추가

    # 바로 다음 단어를 정답으로 사용하기 위한 시퀀스 생성
    for i in range(1, len(enco)):
        sequ = enco[:i + 1]  # 첫 번째 단어부터 현재 위치까지의 시퀀스 추출
        sequences.append(sequ)

print('학습에 참여할 샘플 수 :', len(sequences))   # 14
print('학습 시퀀스 :', sequences)   # [[2, 3], [2, 3, 1], [2, 3, 1, 4], ...

# 4. 패딩(Padding)
# 전체 시퀀스의 길이를 동일하게 맞추는 함수
def pad_sequences(sequences, maxlen):
    result = []

    for sequence in sequences:
        sequence = sequence[-maxlen:]  # 최대 길이를 초과하면 뒤쪽 데이터만 사용
        padding = [0] * (maxlen - len(sequence))  # 부족한 길이만큼 0 생성
        result.append(padding + sequence)  # 앞부분에 0을 채우는 Pre-Padding

    return np.array(result, dtype=np.int64)


# 전체 학습 시퀀스 중 가장 긴 시퀀스의 길이 계산
max_len = max(len(i) for i in sequences)
psequences = pad_sequences(sequences, maxlen=max_len)
print('최대 시퀀스 길이 :', max_len)
print('패딩 결과 :\n', psequences)
    #  [[ 0  0  0  0  0  2  3]
    #  [ 0  0  0  0  2  3  1]
    #  ...
    #  [ 0  8  1  9 10  1 11]
    #  [ 8  1  9 10  1 11 12]]
# 5. 입력 데이터와 정답 데이터 분리
# 각 시퀀스의 마지막 요소를 다음 단어의 정답으로 사용
x = psequences[:, :-1]  # 입력 데이터 : 마지막 요소를 제외한 이전 단어들
y = psequences[:, -1]   # 정답 데이터 : 다음에 등장할 단어 번호
print('입력 데이터 :\n', x)
print('정답 데이터 :', y)

# CrossEntropyLoss는 정수 형태의 label을 사용하므로 label을 원-핫 인코딩하지 않는다.
x_tensor = torch.tensor(x, dtype=torch.long)
y_tensor = torch.tensor(y, dtype=torch.long)
print('x_tensor.shape :', x_tensor.shape)  # (14, 6)
print('y_tensor.shape :', y_tensor.shape)  # (14,)

dataset = TensorDataset(x_tensor, y_tensor)  # 입력과 정답을 하나의 데이터셋으로 구성

# 미니 배치를 구성하고 매 Epoch마다 학습 샘플의 순서를 변경
train_loader = DataLoader(dataset, batch_size=32, shuffle=True)

# 6. LSTM 텍스트 생성 모델 구축(Many-to-One 방식)
class TextGenerationModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 각 단어를 학습 가능한 32차원 실수 벡터로 표현
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,  # 패딩과 EOS를 포함한 전체 토큰 개수
            embedding_dim=32,           # 각 단어를 표현하는 벡터의 크기
            padding_idx=0               # 패딩 번호 0의 임베딩은 학습하지 않음
        )

        # input_size=32  : 각 단어의 임베딩 벡터 크기
        # hidden_size=32 : 은닉 상태와 셀 상태의 크기
        # batch_first    : 첫 번째 차원을 배치 크기로 설정
        self.lstm = nn.LSTM(input_size=32, hidden_size=32, batch_first=True)

        # 마지막 은닉 상태 32개를 전체 토큰 개수만큼의 분류 점수로 변환
        self.output = nn.Linear(32, vocab_size)

    def forward(self, x):  # 순전파 과정 정의
        # 단어 번호를 32차원 임베딩 벡터로 변환
        x = self.embedding(x)  # (batch_size, 6, 32)

        # lstm_output : 모든 시점에서 생성된 은닉 상태
        # hidden : 마지막 시점의 은닉 상태(Hidden State) cell:마지막 시점의 셀 상태(Cell State)
        lstm_output, (hidden, cell) = self.lstm(x)
        # lstm_output.shape : (batch_size, 6, 32)

        # 마지막 시점의 LSTM 출력 사용(Many-to-One 방식)
        x = lstm_output[:, -1, :]  # (batch_size, 32)
        # 전체토큰에 대한 다음단어 분류점수(Logit) 계산. CrossEntropyLoss를 사용하므로 Softmax를 적용 X
        x = self.output(x)  # (batch_size, vocab_size)
        return x

model = TextGenerationModel()
print(model)

# CrossEntropyLoss는 LogSoftmax와 Negative Log Likelihood를 함께 처리한다.
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
epochs = 200

# 7. LSTM 모델 학습
for epoch in range(epochs):
    model.train()  # 모델을 학습 모드로 전환
    total_loss = 0
    correct = 0
    total = 0

    for x_batch, y_batch in train_loader:
        optimizer.zero_grad()
        output = model(x_batch)  # 전체 토큰에 대한 분류 점수 계산
        loss = criterion(output, y_batch)  # 예측 결과와 실제 정답 사이의 손실 계산
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(x_batch)  # 배치별 학습 손실 누적

        # 각 샘플에서 가장 높은 분류 점수를 가진 토큰 번호 선택
        predicted = torch.argmax(output, dim=1)
        correct += (predicted == y_batch).sum().item()  # 정확하게 예측한 샘플 개수 누적
        total += len(y_batch)  # 전체 학습 샘플 개수 누적

    epoch_loss = total_loss / len(dataset)  # 전체 학습 데이터의 평균 손실
    epoch_accuracy = correct / total  # 정확하게 예측한 샘플의 비율

    if (epoch + 1) % 20 == 0:
        print(
            f'Epoch {epoch + 1}/{epochs}, loss: {epoch_loss:.4f}, accuracy: {epoch_accuracy:.4f}'
        )


# 8. 학습 데이터를 이용한 모델 평가
model.eval()  # 모델을 평가 모드로 전환

with torch.no_grad():
    output = model(x_tensor)  # 전체 학습 데이터에 대한 다음 단어 예측
    loss = criterion(output, y_tensor)
    predicted = torch.argmax(output, dim=1)  # 가장 높은 점수를 가진 토큰 번호 선택
    accuracy = (predicted == y_tensor).float().mean()

print('\n[학습 데이터 평가 결과]')
print('손실 :', loss.item(), '정확도 :', accuracy.item())

# 9. 학습된 모델을 이용한 텍스트 생성
# 단어 번호를 실제 단어로 변환하기 위한 역방향 사전 생성
index_word = {index: word for word, index in word_index.items()}

# 입력된 문장을 바탕으로 다음 단어를 연속적으로 생성하는 함수
def sequence_gen_text(model, current_word, n):
    tokens = tokenize(current_word)  # 시작 문장을 단어 단위로 분리

    # 빈 문장 또는 학습하지 않은 단어가 포함되어 있는 경우 생성 중단
    if not tokens or any(word not in word_index for word in tokens):
        return '생성 불가 : 학습하지 않은 단어가 포함되어 있습니다.'

    # 시작 문장을 단어 번호 시퀀스로 변환
    encoded = texts_to_sequences(current_word)
    sentence = current_word  # 처음 입력한 문장을 생성 결과의 시작 부분으로 설정

    model.eval()
    with torch.no_grad():
        for _ in range(n):  # 지정한 개수만큼 다음 단어 예측 반복
            # 학습 데이터와 동일한 길이로 패딩 적용
            padded = pad_sequences([encoded], maxlen=max_len - 1)
            encoded_tensor = torch.tensor(padded, dtype=torch.long)
            output = model(encoded_tensor)  # 전체 토큰에 대한 분류 점수 계산
            output[:, 0] = -float('inf')  # 패딩 번호 0은 실제 단어가 아니므로 예측 대상에서 제외

            result = torch.argmax(output, dim=1).item() # 가장 높은 값을 가진 단어 번호 선택

            # EOS 토큰이 예측되면 문장이 완성된 것으로 판단하여 생성 종료
            if result == word_index['<EOS>']:
                break

            word = index_word[result]   # 예측된 단어 번호를 실제 단어로 변환
            sentence = sentence + ' ' + word   # 생성된 문장에 예측 단어 추가
            encoded.append(result)      # 예측한 단어 번호를 다음 예측의 입력 시퀀스에 추가

    return sentence

# 10. 텍스트 생성 결과 확인
print('\n[텍스트 생성 결과]')
print(sequence_gen_text(model, '경마장에', 5)) # 새롭게 생성할 최대 단어 개수 5
print(sequence_gen_text(model, '그의', 5))
print(sequence_gen_text(model, '가는 말이', 10))
print(sequence_gen_text(model, '가는 말이 고와야', 10))

"""
print(sequence_gen_text(model, '올해로 4년 차를', 5))
print(sequence_gen_text(model, '소품과', 5))
print(sequence_gen_text(model, '행사 기간', 10))
print(sequence_gen_text(model, '회전목마는', 10))
# 학습 데이터에 존재하지 않는 단어를 입력한 경우
print(sequence_gen_text(model, '경마장', 5))
"""

# 텍스트 생성은 다음 단어를 예측하고 그 단어를 다시 입력에 추가하는 자기회귀(Autoregressive) 방식으로 동작한다.
