# 실습9) RNN으로 스팸 메일 분류 모델(이진 분류)
# 문장을 단어 번호로 변환한 뒤 Embedding과 Simple RNN을 이용하여 정상(0), 스팸(1)으로 분류한다.
# 여러 단어를 입력하여 분류 결과 하나를 출력하는 Many-to-One 방식이다.

"""
Simple RNN을 활용한 스팸 메시지 분류
이 실습은 자연어 처리(NLP) 기술과 RNN을 이용하여 문자 메시지를 정상(ham) 또는 스팸(spam)으로 분류하는 이진 분류 모델을 구축하는 것이 목적이다.

주요 학습 내용 ---------------
학습 항목            주요 내용
텍스트 전처리        소문자 변환, 특수문자 처리, 중복 데이터 제거
Tokenization        문장을 단어 단위로 분리
Vocabulary          단어 사전 생성 및 등장 빈도 계산
Integer Encoding	단어를 고유한 정수 번호로 변환
Padding             길이가 다른 문장의 길이를 동일하게 조정
Embedding           정수화된 단어를 저차원 실수 벡터로 변환
Simple RNN          순차적으로 입력되는 단어의 문맥 정보 학습
Many-to-One         여러 단어를 입력받아 하나의 분류 결과 출력
Binary Classification   정상 또는 스팸 메시지 분류
Class Imbalance     클래스별 데이터 불균형을 가중치로 보정
Early Stopping      과적합 방지 및 최적 모델 선택
모델 성능 평가       Accuracy, Precision, Recall, F1-score, Confusion Matrix
"""

# 핵심 학습 목표는 비정형 텍스트 데이터를 신경망이 처리할 수 있는 수치 데이터로 변환하고, 
# RNN을 통해 문맥 정보를 학습하여 문장 전체의 의미나 유형을 분류하는 자연어 처리 기법을 이해.


import copy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from collections import Counter
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

torch.manual_seed(42)

# 1. 데이터 불러오기 및 전처리
data = pd.read_csv('spam.csv', encoding='latin1', usecols=['v1', 'v2'])
data['v1'] = data['v1'].map({'ham': 0, 'spam': 1})  # 정상 메시지 0, 스팸 메시지 1
data = data.dropna()  # 메시지 또는 정답이 없는 데이터 제외
data['v2'] = data['v2'].str.lower().str.strip()     # 소문자 변환 후 앞뒤 공백 제거
data = data[data['v2'] != ''].drop_duplicates(subset=['v2'])  # 빈 문장 및 같은 문장의 중복 제거
data = data.reset_index(drop=True)

x_data, y_data = data['v2'], data['v1'].astype(int)  # 메시지는 입력, 0 또는 1은 정답
print(data['v1'].value_counts())  # 정상과 스팸 데이터 개수 확인   0:4515, 1:642

# 2. 학습, 검증, 테스트 데이터 분리
# 전체 데이터에서 테스트용 20%를 분리하고 정상과 스팸의 비율을 유지한다.
x_train, x_test, y_train, y_test = train_test_split(
    x_data, y_data, test_size=0.2, random_state=42, stratify=y_data
)

# 나머지 80% 중 20%를 검증용으로 분리한다(전체 기준 학습 64%, 검증 16%, 테스트 20%).
x_fit, x_val, y_fit, y_val = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42, stratify=y_train
)

# 3. 단어 단위 Tokenizer 및 정수 인코딩
PAD, UNK = 0, 1  # PAD : 패딩 번호, UNK : 학습하지 않은 단어 번호

class Tokenizer:
    def __init__(self):
        self.word_index = {}  # 각 단어에 고유한 번호를 부여할 단어 사전
        self.filters = '.,!?;:()"\t\n'  # 공백으로 치환할 특수문자와 제어문자를 지정
        # 문장부호를 공백으로 바꾸는 규칙
        self.translate_table = str.maketrans({char: ' ' for char in self.filters})  

    def tokenize(self, text):
        # 소문자 변환, 특수문자 제거, 공백으로 단어 분리
        return str(text).lower().translate(self.translate_table).split()  

    def fit_on_texts(self, texts):
        # 단어별 등장 빈도 계산
        word_counts = Counter(word for text in texts for word in self.tokenize(text))  
        # 2번부터 단어 번호 부여
        self.word_index = {word: i + 2 for i, (word, _) in enumerate(word_counts.most_common())}  

    def texts_to_sequences(self, texts):
        # 학습할 때 보지 못한 단어는 삭제하지 않고 UNK로 변환한다.
        return [[self.word_index.get(word, UNK) \
                for word in self.tokenize(text)] or [UNK] for text in texts]

tokenizer = Tokenizer()
tokenizer.fit_on_texts(x_fit)  # 실제 학습 데이터만 사용하여 단어 사전 생성(데이터 누수 방지)
sequences = tokenizer.texts_to_sequences(x_fit)
vocabsize = len(tokenizer.word_index) + 2  # 실제 단어 개수 + PAD + UNK
max_len = min(80, max(len(sequence) for sequence in sequences))  # 학습 문장 기준 최대 80개 단어 사용
print('vocabsize :', vocabsize, 'max_len :', max_len)

# 4. 패딩 및 DataLoader 구성
# 길이가 다른 문장의 뒷부분에 0을 채워 동일한 길이로 맞춘다(Post-Padding).
def pad_sequences(sequences, maxlen):
    padded = np.zeros((len(sequences), maxlen), dtype=np.int64)
    for i, sequence in enumerate(sequences):
        sequence = sequence[:maxlen]  # 최대 길이보다 긴 문장은 앞쪽 maxlen개 단어만 사용
        padded[i, :len(sequence)] = sequence  # 실제 단어를 앞쪽에 채우고 나머지는 0으로 유지

    return padded

def make_loader(texts, labels, shuffle):
    x = pad_sequences(tokenizer.texts_to_sequences(texts), max_len)  # 정수 인코딩 및 패딩
    x_tensor = torch.tensor(x, dtype=torch.long)  # Embedding의 입력은 정수형 토큰 번호
    y_tensor = torch.tensor(labels.to_numpy(), dtype=torch.float32)  # BCE 손실 함수의 정답은 실수형
    return DataLoader(TensorDataset(x_tensor, y_tensor), batch_size=64, shuffle=shuffle)

train_loader = make_loader(x_fit, y_fit, True)  # 매 Epoch마다 학습 샘플의 순서 변경
val_loader = make_loader(x_val, y_val, False)   # 검증 데이터 순서는 유지
test_loader = make_loader(x_test, y_test, False)  # 테스트 데이터 순서는 유지
print('학습/검증/테스트 샘플 수 :', len(x_fit), len(x_val), len(x_test))

# 5. Simple RNN 모델 구축(Many-to-One 방식)
class SpamRNNModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 각 단어를 32차원 실수 벡터로 변환(PAD는 0 벡터)
        self.embedding = nn.Embedding(vocabsize, 32, padding_idx=PAD)  
        self.rnn = nn.RNN(input_size=32, hidden_size=32, batch_first=True)  # 모든 시점의 은닉 상태 생성
        self.output = nn.Linear(32, 1)  # 마지막 실제 단어의 은닉 상태를 스팸 분류 점수 하나로 변환

    def forward(self, x):
        lengths = (x != PAD).sum(dim=1)  # 각 문장의 실제 단어 개수(패딩 제외)
        x = self.embedding(x)  # (batch_size, max_len, 32)
        rnn_output, hidden = self.rnn(x)  # (batch_size, max_len, 32)
        rows = torch.arange(x.size(0), device=x.device)  # 배치에서 각 문장의 위치 번호
        last_output = rnn_output[rows, lengths - 1]  # 패딩이 시작되기 전 마지막 실제 단어의 은닉 상태 추출
        logits = self.output(last_output)  # (batch_size, 1)
        # (batch_size,): BCEWithLogitsLoss를 사용하므로 Sigmoid는 적용하지 않음
        return logits.squeeze(1)  

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SpamRNNModel().to(device)
print('사용 장치 :', device)
print(model)

# 6. 데이터 불균형 보정 및 손실 함수 설정
# 정상 문장이 스팸보다 많으므로 실제 학습 데이터에서 정상/스팸 개수의 비율을 구한다.
pos_weight = torch.tensor([(y_fit == 0).sum() / (y_fit == 1).sum()], \
                        dtype=torch.float32, device=device)
print('스팸 클래스 가중치 :', pos_weight.item())

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 7. 학습 및 평가 공통 함수
def run_epoch(loader, training=False):
    model.train(training)
    total_loss, correct, total = 0.0, 0, 0  # 전체 손실, 맞힌 문장 수, 전체 문장 수
    predictions = []       # 분류 결과를 저장할 리스트

    with torch.set_grad_enabled(training):  # 학습 과정에서만 기울기 계산
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)  # 입력과 정답을 연산장치로 이동
            if training:
                optimizer.zero_grad(set_to_none=True)  # 이전 배치에서 계산된 기울기 초기화

            logits = model(x_batch)  # 스팸 여부에 대한 분류 점수 계산
            loss = criterion(logits, y_batch)

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # RNN 학습에서 기울기 폭주 완화
                optimizer.step()

            total_loss += loss.item() * len(x_batch)  # 배치 평균 손실에 샘플 수를 곱하여 누적
            predicted = (logits.detach() >= 0).long()  # Sigmoid 출력 0.5 이상이면 스팸(1)
            correct += (predicted == y_batch).sum().item()  # 예측값과 정답이 일치하는 개수 누적
            total += len(y_batch)  # 전체 문장 개수
            predictions.extend(predicted.cpu().tolist())  # 평가에 필요한 분류 결과 저장

    return total_loss / total, correct / total, predictions  # 평균손실, 정확도, 예측결과

# 8. 모델 학습 및 조기 종료
epochs, patience = 50, 5  # 최대 50회 학습, 검증 손실이 5회 연속 개선되지 않으면 학습 종료
best_val_loss, wait = float('inf'), 0  # 최소 검증 손실과 개선되지 않은 연속 횟수
best_model_state = None  # 검증 손실이 가장 낮았던 모델의 가중치
history = {'loss': [], 'val_loss': [], 'acc': [], 'val_acc': []}

for epoch in range(epochs):
    train_loss, train_acc, _ = run_epoch(train_loader, training=True)  # 학습 데이터로 모델의 가중치 수정
    val_loss, val_acc, _ = run_epoch(val_loader)  # 가중치 수정 없이 검증 성능 계산

    history['loss'].append(train_loss)
    history['val_loss'].append(val_loss)
    history['acc'].append(train_acc)
    history['val_acc'].append(val_acc)
    print(f'Epoch {epoch + 1:02d}/{epochs} - loss: {train_loss:.4f} - acc: {train_acc:.4f} - '
        f'val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}')

    if val_loss < best_val_loss:  # 검증 손실이 가장 낮으면 모델의 가중치를 저장
        best_val_loss, wait = val_loss, 0  # 최소 검증 손실 갱신 및 대기 횟수 초기화
        best_model_state = copy.deepcopy(model.state_dict())  # 이후 학습의 영향을 받지 않도록 복사
    else:
        wait += 1
        if wait >= patience:  # 검증 손실이 연속으로 개선되지 않으면 학습 종료
            print('Early stopping')
            break

if best_model_state is None:
    raise RuntimeError('유효한 모델 가중치를 저장하지 못했습니다.')

model.load_state_dict(best_model_state)  # 검증 손실이 가장 낮았던 모델의 가중치를 복원한다.

# 9. 테스트 데이터 평가
test_loss, test_acc, test_pred = run_epoch(test_loader)
print('테스트 손실 :', test_loss)    # 0.6041315100
print('테스트 정확도 :', test_acc)   # 0.9496124031
# 불균형 데이터에서는 정확도뿐만 아니라 Precision, Recall, F1-score 확인
print(classification_report(y_test, test_pred, labels=[0, 1], \
                            target_names=['ham', 'spam'], zero_division=0))
print('혼동행렬 :\n', confusion_matrix(y_test, test_pred, labels=[0, 1]))  # 실제클래스가 행, 예측클래스가 열

# 10. 성능 시각화
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history['loss'], label='train loss')
plt.plot(history['val_loss'], label='val loss')
plt.xlabel('epoch')
plt.ylabel('weighted loss')
plt.legend()
plt.subplot(1, 2, 2)
plt.plot(history['acc'], label='train acc')
plt.plot(history['val_acc'], label='val acc')
plt.xlabel('epoch')
plt.ylabel('accuracy')
plt.legend()
plt.tight_layout()
plt.show()

# 11. 새로운 메시지 스팸 여부 예측
new_mail = [
    'Can you call me when you get home tonight?',
    'Congratulations! Claim your free prize by replying now.',
    'Please be at work by 10:00 tomorrow. Have a good rest.',
    'You have won a cash reward! Reply to claim your prize.'
]

new_encoded = tokenizer.texts_to_sequences(new_mail)  # 학습 때 만든 단어 사전으로 정수 인코딩
new_padded = pad_sequences(new_encoded, max_len)  # 학습 데이터와 동일한 패딩 적용
new_tensor = torch.tensor(new_padded, dtype=torch.long, device=device)

model.eval()
with torch.inference_mode():  # 예측 과정에서는 기울기를 계산하지 않는다.
    scores = torch.sigmoid(model(new_tensor)).cpu().numpy()  # 분류 점수를 0~1 범위의 스팸 점수로 변환

for mail, score in zip(new_mail, scores):
    label = 'spam' if score >= 0.5 else 'ham'  # 0.5 이상이면 스팸, 미만이면 정상으로 분류
    print(f'[{label.upper()}] ({score:.4f}) - "{mail}"')

# 클래스 가중치를 적용해 학습했으므로 Sigmoid 점수를 실제 스팸 확률로 보정된 값이라고 단정할 수 없다.
