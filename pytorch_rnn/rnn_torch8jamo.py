# 실습8) 자모 기반 언어 모델(Many-to-Many 방식)
# 한글을 초성, 중성, 종성으로 분리하고 각 시점의 다음 자모를 예측한다.
# jamotools 설치: !pip install jamotools

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import copy
import re
import unicodedata  # 유니코드 문자의 정보를 확인하고 분해, 결합, 정규화 등을 수행
from pathlib import Path
from urllib.request import urlretrieve
import jamotools
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)

# 1. 데이터 다운로드 및 전처리
url = 'https://raw.githubusercontent.com/pykwon/etc/master/rnn_test_toji.txt'
path = Path('toji.txt')
if not path.exists():  # 파일이 없는 경우에만 다운로드
    urlretrieve(url, path)

text = path.read_text(encoding='utf-8') 
text = unicodedata.normalize('NFC', text)  # 분리된 유니코드 자모를 가능한 경우 완성된 음절로 조합
# 분리된 한글 자모를 가능한 경우 하나의 완성형 한글로 결합. 
# 'NFC' : 데이터 전처리 전에 한글의 표현 방식을 통일하기 위해 사용

# 한글, 영문, 숫자, 공백, 줄바꿈, 주요 문장부호만 남긴다.
text = re.sub(r"""[^가-힣a-zA-Z0-9 \n.,?!…"'-]""", ' ', text)
text = re.sub(r' +', ' ', text).strip()  # 연속된 공백을 하나로 줄인다.

# 2. 자모 분리 및 문자 사전 생성
def split_jamos(text):
    return jamotools.split_syllables(text, jamo_type='JAMO')  # 초성과 종성을 서로 다른 자모로 구분

s = split_jamos('안녕하세요')  # 자모 분리 테스트
print('자모 분리 :', ' '.join(s)) # ᄋ ᅡ ᆫ ᄂ ᅧ ᆼ ᄒ ᅡ ᄉ ᅦ ᄋ ᅭ
print('자모 결합 :', unicodedata.normalize('NFC', s))  # 안녕하세요

split = int(len(text) * 0.95)  # 시퀀스를 만들기 전에 원문을 95:5로 분리하여 데이터 누수 방지
train_text = split_jamos(text[:split])  # 앞쪽 95%를 자모 단위로 변환
val_text = split_jamos(text[split:])    # 뒤쪽 5%를 자모 단위로 변환

vocab = sorted(set(train_text)) + ['[UNK]']  # 학습 자모 사전에 미등록 자모용 특수 토큰 추가
char2idx = {c: i for i, c in enumerate(vocab)}  # 자모를 고유한 정수 번호로 변환
UNK = char2idx['[UNK]']  # 사전에 없는 자모에 부여할 번호
vocab_size = len(vocab)
print('전체 어휘 크기 :', vocab_size)  # 106

# 3. 학습용 및 검증용 시퀀스 생성
seq_length = 80  # 한 번에 입력할 최대 자모 개수
batch_size = 64

def make_loader(text, step, shuffle):
    ids = torch.tensor([char2idx.get(c, UNK) for c in text], dtype=torch.long)  # 자모를 정수 번호로 변환
    if len(ids) <= seq_length:  # 입력 80개와 다음 정답 1개를 만들 데이터가 충분한지 확인
        raise ValueError('텍스트가 너무 짧아 시퀀스를 생성할 수 없다.')
    
    chunks = ids.unfold(0, seq_length + 1, step)  # 81개씩 추출하면서 시작 위치를 step만큼 이동
    x = chunks[:, :-1]  # 입력 : 앞의 80개 자모
    y = chunks[:, 1:]   # 정답 : 입력보다 한 칸 뒤의 80개 자모(Many-to-Many)
    return DataLoader(TensorDataset(x, y), batch_size=batch_size, shuffle=shuffle)

train_loader = make_loader(train_text, step=40, shuffle=True)  # 학습 시퀀스는 40개씩 이동하며 순서를 섞는다.
val_loader = make_loader(val_text, step=80, shuffle=False)     # 검증 시퀀스는 정답 중복을 줄이기 위해 80개씩 이동
print('검증 UNK 비율 :', sum(c not in char2idx for c in val_text) / len(val_text))  # 0.0

# 4. LSTM 모델 구축(Many-to-Many)
embedding_dim, hidden_size = 100, 256  # 임베딩 벡터 크기와 LSTM 은닉 상태 크기

class JamoLSTMModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 미등록 자모는 고정된 0 벡터로 표현한다. 실제 입력에 패딩을 추가하지는 않는다.
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=UNK)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True)  # 첫 번째 차원은 배치 크기
        self.dropout = nn.Dropout(0.2)  # 학습 시 일부 은닉 상태 값을 0으로 만들어 과적합 완화
        self.dense = nn.Linear(hidden_size, vocab_size)  # 각 시점의 은닉 상태를 자모 후보별 점수로 변환

    def forward(self, x):
        x = self.embedding(x)  # (batch_size, seq_length, embedding_dim)
        output, (hidden, cell) = self.lstm(x)  # 모든 시점의 은닉 상태: (batch_size, seq_length, hidden_size)
        output = self.dropout(output)  # 학습 모드에서만 Dropout 적용
        return self.dense(output)  # (batch_size, seq_length, vocab_size): 모든 시점의 다음 자모 점수

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # GPU가 있으면 GPU 사용
model = JamoLSTMModel().to(device)

# Softmax를 포함한 다중 분류 손실을 계산하고 미등록 정답은 제외한다.
criterion = nn.CrossEntropyLoss(ignore_index=UNK)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # 가중치 갱신 방법과 초기 학습률

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=2, min_lr=0.00001
)  # 검증 손실 개선이 정체되면 학습률을 절반으로 줄인다.

# 5. 학습 및 검증 공통 함수
def run_epoch(loader, training):
    model.train(training)  # True: 학습 모드, False: 평가 모드
    total_loss, correct, total = 0.0, 0, 0  # 전체 손실, 맞힌 자모 수, 평가 대상 자모 수

    with torch.set_grad_enabled(training):  # 학습할 때만 기울기 계산
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)  # 입력과 정답을 동일한 연산 장치로 이동
            valid = y_batch != UNK  # 사전에 등록된 정답 자모의 위치
            count = valid.sum().item()  # 실제 손실 및 정확도 계산에 사용되는 자모 수

            if count == 0:
                continue  # 미등록 정답만 있는 배치는 손실 계산에서 제외

            if training:
                optimizer.zero_grad()  # 이전 배치에서 계산된 기울기 초기화

            logits = model(x_batch)  # 각 시점의 다음 자모에 대한 점수 예측
            # (배치, 시점, 어휘) → (배치×시점, 어휘), 정답 → (배치×시점,)
            loss = criterion(logits.reshape(-1, vocab_size), y_batch.reshape(-1))

            if training:
                loss.backward()  # 역전파를 이용하여 기울기 계산
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 기울기 폭주 방지
                optimizer.step()  # 계산한 기울기를 이용하여 가중치 수정

            total_loss += loss.item() * count  # 배치 평균 손실에 실제 자모 수를 곱하여 누적
            correct += ((logits.argmax(dim=-1) == y_batch) & valid).sum().item()  # 모든 시점에서 맞힌 자모 수
            total += count  # 평가 가능한 정답 자모 개수 누적

    if total == 0:
        raise ValueError('평가 가능한 정답 자모가 없다.')
    return total_loss / total, correct / total  # 자모 단위 평균 손실과 정확도 반환

# 6. 모델 학습 및 조기 종료
epochs, patience = 10, 8  # 최대 30회 학습, 검증 손실이 8회 연속 개선되지 않으면 종료
best_loss, wait = float('inf'), 0  # 최소 검증 손실과 개선되지 않은 횟수
best_state = None  # 검증 손실이 가장 낮았던 모델의 가중치
loss_history, val_loss_history = [], []  # 학습 및 검증 손실을 기록할 리스트

for epoch in range(epochs):
    train_loss, train_acc = run_epoch(train_loader, training=True)  # 학습 데이터로 가중치 갱신
    val_loss, val_acc = run_epoch(val_loader, training=False)  # 가중치를 변경하지 않고 검증 성능 확인
    scheduler.step(val_loss)  # 검증 손실을 기준으로 다음 Epoch의 학습률 조절

    loss_history.append(train_loss)
    val_loss_history.append(val_loss)
    print(f'Epoch {epoch + 1:02d}, loss: {train_loss:.4f}, acc: {train_acc:.4f}, '
        f'val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}')

    if val_loss < best_loss:  # 이전보다 검증 손실이 낮아진 경우
        best_loss, wait = val_loss, 0  # 최소 검증 손실 갱신 및 대기 횟수 초기화
        best_state = copy.deepcopy(model.state_dict())  # 이후 학습의 영향을 받지 않도록 가중치 복사
    else:
        wait += 1  # 검증 손실이 개선되지 않은 연속 횟수 증가
        if wait >= patience:
            print('Early stopping')
            break

if best_state is None:
    raise RuntimeError('유효한 모델 가중치를 저장하지 못했다.')

model.load_state_dict(best_state)  # 검증 손실이 가장 낮았던 모델의 가중치 복원

# 나중에 동일한 모델을 재구성할 수 있도록 가중치와 자모 사전, 설정값을 함께 저장
torch.save({'model_state_dict': best_state, 'vocab': vocab,
            'seq_length': seq_length, 'embedding_dim': embedding_dim,
            'hidden_size': hidden_size, 'jamo_type': 'JAMO'}, 'jamo_lstm_model.pt')

# 7. 자모를 하나씩 예측하여 문장 생성
def generate_text(seed_text, steps=500, temperature=0.7, top_k=10):
    seed = split_jamos(unicodedata.normalize('NFC', seed_text))  # 시작 문장도 학습 데이터와 동일하게 자모로 분리
    pattern = [char2idx.get(c, UNK) for c in seed[-seq_length:]]  # 최근 80개 자모만 정수 번호로 변환
    
    if not pattern or all(i == UNK for i in pattern):  # 학습된 자모가 포함된 시작 문장인지 확인
        raise ValueError('학습된 자모가 포함된 시작 문장을 입력해야 한다.')
    
    generated = []  # 새롭게 생성한 자모를 저장할 리스트
    model.eval()  # 평가 모드로 전환하여 Dropout 비활성화

    with torch.inference_mode():  # 생성 과정에서는 기울기를 계산하지 않는다.
        for _ in range(steps):  # 지정된 자모 개수만큼 반복 예측
            x = torch.tensor([pattern], dtype=torch.long, device=device)  # (1, 현재 시퀀스 길이)
            logits = model(x)[0, -1, :]  # 마지막 시점의 다음 자모 예측 점수만 사용
            logits[UNK] = float('-inf')  # 실제 자모가 아닌 UNK가 생성되지 않게 제외
            logits = logits / max(temperature, 1e-8)  # 값이 낮을수록 높은 점수에 확률 집중

            # 점수가 높은 상위 k개 후보 선택
            values, indices = torch.topk(logits, min(top_k, vocab_size - 1))  
            probs = torch.softmax(values, dim=0)  # 상위 후보의 점수를 전체 합이 1인 확률로 변환
            idx = indices[torch.multinomial(probs, 1)].item()  # 확률에 따라 다음 자모 번호 하나 선택
            generated.append(vocab[idx])  # 자모 번호를 실제 자모로 변환해 결과에 추가
            pattern = (pattern + [idx])[-seq_length:]  # 예측값을 다음 입력에 추가하고 최근 80개만 유지

    return unicodedata.normalize('NFC', seed + ''.join(generated))  # 유효한 자모 조합을 한글 음절로 복원

result = generate_text('최참판댁 사랑은 무인지경처럼 적막하다')
print('\n[생성된 문장]\n', result)
Path('generated_jamo_text.txt').write_text(result, encoding='utf-8')  # 생성 결과를 텍스트 파일로 저장

# 8. 학습 곡선 시각화
plt.plot(loss_history, label='train loss')
plt.plot(val_loss_history, label='val loss')
plt.xlabel('epoch')
plt.legend()
plt.show()
