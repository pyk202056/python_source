# 실습5) 단어(공백으로 구분) 단위 자연어 생성 - 소설 토지 데이터 사용
# 이전 단어들의 문맥을 이용하여 다음 단어를 예측하는 언어 모델이다.
# Many-to-Many 방식의 LSTM을 이용하여 각 시점의 다음 단어를 학습한다.
# 학습된 모델이 예측한 단어를 다시 입력하여 연속적으로 텍스트를 생성한다.
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import re
from pathlib import Path
from urllib.request import urlretrieve
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(42)  # 모델의 초기 가중치 및 난수 생성 결과 고정

# 1. 학습 데이터 다운로드 및 불러오기
url = 'https://raw.githubusercontent.com/pykwon/python/refs/heads/master/testdata_utf8/rnn_test_toji.txt'
path_to_file = Path('toji.txt')

# 파일이 없으면 다운로드
if not path_to_file.exists():
    urlretrieve(url, path_to_file)

with open(path_to_file, encoding='utf-8', errors='ignore') as obj:
    raw_text = obj.read()

print(raw_text[:100])   # 제 1 편 어둠의 발소리 ...
print('문자 수 :', len(raw_text))   # 677125

# 2. 텍스트 정제 및 토큰화 : 텍스트를 정제하여 학습용 corpus를 만드는 함수
def clean_str(text):
    text = text.replace('\r\n', '\n').replace('\r', '\n')  # 줄바꿈 형식 통일

    # 한글, 숫자, 공백, 줄바꿈, 주요 문장부호를 제외한 문자는 공백으로 변환
    text = re.sub(r'[^가-힣0-9 \n.,!?…]', ' ', text)

    # 문장부호를 독립적인 토큰으로 처리하기 위해 앞뒤에 공백 추가
    # r' \1 '은 정규표현식에서 찾은 문장부호를 그대로 유지하면서 앞뒤에 공백 추가 의미
    # . -> ' . '    , -> ' , '    ! -> ' ! '   ? -> ' ? '     … -> ' … '
    text = re.sub(r'([.,!?…])', r' \1 ', text)
    text = re.sub(r' +', ' ', text)    # 연속된 공백을 하나의 공백으로 변경(줄바꿈은 유지)
    text = re.sub(r'\n+', '\n', text)  # 연속된 줄바꿈을 하나의 줄바꿈으로 변경

    return text.strip()

cleaned = clean_str(raw_text)
corpus = cleaned.replace('\n', ' [NL] ')  # 줄바꿈 문자(\n)를 [NL]이라는 특수 토큰으로 변환
tokens = corpus.split()   # 토큰 처리 : 문자열 -> 단어 분리
print('전체 토큰 수 :', len(tokens))  # 205153
print('샘플 토큰 :', tokens[:30])   # ['제', '1', '편', '어둠의', '발소리', '[NL]', '1897년의', ...

# 3. 학습용 시퀀스 및 하이퍼파라미터 설정
SEQ_LEN = 32       # 과거 32개의 토큰을 이용하여 각 시점의 다음 토큰 예측
STRIDE = 32        # 학습 시퀀스를 생성할 때 이동하는 토큰 개수
BATCH = 32         # 배치 크기
MAX_VOCAB = 10000  # 특수 토큰을 포함한 최대 어휘 개수
MIN_FREQ = 2       # 최소 2회 이상 등장한 단어만 단어 사전에 등록
EPOCHS = 10 

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('사용 장치 :', device)

# 4. 학습 데이터와 검증 데이터 분리 : 원본 텍스트의 순서를 유지하여 앞부분 95%는 학습, 나머지 5%는 검증
split = int(len(tokens) * 0.95)
train_tokens = tokens[:split]
val_tokens = tokens[split:]

# 입력 시퀀스와 정답 시퀀스를 만들 수 있는 데이터가 충분한지 확인
if len(train_tokens) <= SEQ_LEN or len(val_tokens) <= SEQ_LEN:
    raise ValueError('학습 또는 검증 데이터의 토큰 수가 너무 적습니다.')

print('학습 토큰 수 :', len(train_tokens), '검증 토큰 수 :', len(val_tokens)) # 194895, 10258

# 5. 단어 사전 생성 및 정수 인코딩
# 검증 데이터의 정보를 미리 학습하지 않도록 학습 데이터만 사용하여 단어 사전 생성
word_counts = Counter(train_tokens)

# PAD=0, UNK=1, NL=2로 설정,     PAD: 시퀀스 길이를 맞추기 위한 패딩 토큰
# UNK: 단어 사전에 등록되지 않은 단어를 처리하는 토큰,  NL: 줄바꿈을 나타내는 특수 토큰
vocab = ['[PAD]', '[UNK]', '[NL]']
PAD, UNK, NL = 0, 1, 2

# 빈도수가 높은 단어부터 단어 사전에 등록
# 저빈도 단어를 제외하여 출력 계층의 크기와 학습 계산량을 줄인다.
vocab += [
    word for word, count in word_counts.most_common()
                if count >= MIN_FREQ and word not in vocab ][:MAX_VOCAB - len(vocab)]
vocab_size = len(vocab)

# 단어를 정수 번호로 변환하기 위한 사전 생성
tok2idx = {token: index for index, token in enumerate(vocab)}
print(f'어휘 수 : {vocab_size} (PAD={PAD}, UNK={UNK}, NL={NL})') # 10000 (PAD=0, UNK=1, NL=2)
print('샘플 어휘 :', vocab[:20]) # ['[PAD]', '[UNK]', '[NL]', '.', ',', '?', '!', '그', ...

# 학습 및 검증 데이터를 정수 번호로 변환
# 단어 사전에 없는 단어는 UNK 번호(1)로 변환
train_ids = np.array([tok2idx.get(token, UNK) for token in train_tokens], dtype=np.int64)
val_ids = np.array([tok2idx.get(token, UNK) for token in val_tokens], dtype=np.int64)
print('학습 데이터 UNK 비율 :', np.mean(train_ids == UNK))  # 0.2331614459
print('검증 데이터 UNK 비율 :', np.mean(val_ids == UNK))    # 0.2569701696

# 6. Dataset 및 DataLoader 구성
# PyTorch Dataset은 학습 데이터를 한 개씩 꺼낼 수 있도록 관리하는 클래스
# DataLoader는 Dataset을 셔플하고 배치 단위로 전달한다.
class TextDataset(Dataset):
    def __init__(self, token_ids, seq_len, stride):
        self.token_ids = torch.tensor(token_ids, dtype=torch.long)
        self.seq_len = seq_len  # 입력 시퀀스의 길이
        self.stride = stride  # 시퀀스 생성 시 이동하는 토큰 개수

    def __len__(self):
        # STRIDE 간격으로 생성할 수 있는 전체 학습 시퀀스 개수
        return (len(self.token_ids) - self.seq_len - 1) // self.stride + 1

    def __getitem__(self, index):
        start = index * self.stride  # 현재 샘플의 시작 위치 계산
        # SEQ_LEN + 1 크기의 토큰 묶음 생성
        chunk = self.token_ids[start:start + self.seq_len + 1]
        x = chunk[:-1]  # 입력 : 마지막 토큰을 제외한 데이터
        y = chunk[1:]   # 정답 : 각 시점의 바로 다음 토큰

        return x, y

train_dataset = TextDataset(train_ids, SEQ_LEN, STRIDE)
val_dataset = TextDataset(val_ids, SEQ_LEN, STRIDE)

# 학습 데이터는 샘플의 순서를 무작위로 변경. 각 시퀀스 내부의 토큰 순서는 변경되지 않는다.
train_loader = DataLoader(train_dataset, batch_size=BATCH, shuffle=True)

# 검증 데이터는 샘플의 순서를 변경하지 않는다.
val_loader = DataLoader(val_dataset, batch_size=BATCH, shuffle=False)
print('학습 샘플 수 :', len(train_dataset), '검증 샘플 수 :', len(val_dataset)) # 6090,  320
print('Epoch당 학습 배치 수 :', len(train_loader))   # 191

# 7. LSTM 텍스트 생성 모델 구축(Many-to-Many 방식)
class TextGenerationModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        # 각 단어를 학습 가능한 128차원 실수 벡터로 표현
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,  # 전체 토큰 개수
            embedding_dim=128,          # 각 단어의 임베딩 벡터 크기
            padding_idx=PAD             # 패딩 토큰의 임베딩은 학습하지 않음
        )

        self.lstm = nn.LSTM(
            input_size=128,     # 각 시점의 임베딩 벡터 크기
            hidden_size=256,    # 은닉 상태와 셀 상태의 크기
            batch_first=True    # 입력과 출력 형태를 (batch, sequence, feature)로 설정
        )

        # 각 시점의 은닉 상태를 전체 토큰에 대한 분류 점수로 변환
        self.dense = nn.Linear(256, vocab_size)

    def forward(self, x):  # 순전파 과정 정의
        x = self.embedding(x)  # (batch_size, 32, 128)  # 단어 번호를 128차원 임베딩 벡터로 변환

        # output에는 모든 시점의 LSTM 출력이 저장됨
        # hidden : 마지막 은닉 상태, cell : 마지막 셀 상태
        output, (hidden, cell) = self.lstm(x)
        # output.shape : (batch_size, 32, 256)

        # 모든 시점의 은닉 상태를 다음 단어 예측 점수로 변환(Many-to-Many)
        # CrossEntropyLoss를 사용하므로 Softmax는 적용하지 않음
        logits = self.dense(output)
        # logits.shape : (batch_size, 32, vocab_size)

        return logits


model = TextGenerationModel(vocab_size).to(device)
print(model)

loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)  # PAD에 해당하는 정답은 손실 계산에서 제외
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 8. 모델 학습 및 검증 함수.  training=True이면 학습, False이면 검증 수행
def run_epoch(loader, training):
    model.train(training)  # 학습 또는 평가 모드로 전환

    total_loss = 0
    correct_count = 0
    token_count = 0

    # 학습 과정에서만 기울기 계산 활성화
    with torch.set_grad_enabled(training):
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)  # 모델이 위치한 장치(CPU 또는 GPU)로 데이터 이동
            y_batch = y_batch.to(device)

            if training:
                optimizer.zero_grad()  # 이전에 계산된 기울기 초기화

            logits = model(x_batch)  # 각 시점의 다음 단어 예측

            # logits : (batch_size, sequence, vocab_size)
            # y_batch : (batch_size, sequence)
            # CrossEntropyLoss에서 사용할 수 있도록 2차원 및 1차원 형태로 변환
            loss = loss_fn(logits.reshape(-1, vocab_size), y_batch.reshape(-1) )

            if training:
                loss.backward()  # 역전파
                # 기울기 폭주(Exploding Gradient)를 방지하기 위해 기울기 크기 제한
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()  # 가중치 수정

            predicted = torch.argmax(logits, dim=-1) # 가장 높은 점수를 가진 다음 토큰 번호 선택

            # PAD에 해당하지 않는 실제 토큰만 평가 대상으로 사용
            mask = y_batch != PAD
            valid_count = mask.sum().item()
            total_loss += loss.item() * valid_count
            correct_count += ((predicted == y_batch) & mask).sum().item()
            token_count += valid_count

    # 전체 토큰에 대한 평균 손실 및 정확도 계산
    epoch_loss = total_loss / token_count
    epoch_accuracy = correct_count / token_count

    return epoch_loss, epoch_accuracy


# 9. LSTM 모델 학습
history_loss = []
history_accuracy = []
val_loss_list = []

best_loss = float('inf')
best_state = None  # 검증 손실이 가장 낮은 모델의 가중치를 저장할 변수

for epoch in range(EPOCHS):
    # 학습 데이터를 이용한 가중치 학습
    train_loss, train_accuracy = run_epoch(train_loader, training=True)
    # 검증 데이터를 이용한 예측 성능 확인
    val_loss, val_accuracy = run_epoch(val_loader, training=False)

    history_loss.append(train_loss)
    history_accuracy.append(train_accuracy)
    val_loss_list.append(val_loss)

    print(
        f'Epoch {epoch + 1:02d}/{EPOCHS}, '
        f'loss: {train_loss:.4f}, accuracy: {train_accuracy:.4f}, '
        f'val_loss: {val_loss:.4f}, val_accuracy: {val_accuracy:.4f}'
    )

    # 검증 손실이 개선되면 현재 모델의 가중치 저장
    if val_loss < best_loss:
        best_loss = val_loss
        best_state = {
            name: value.detach().cpu().clone() for name, value in model.state_dict().items()
        }

# 검증 손실이 가장 낮았던 모델의 가중치 복원
model.load_state_dict(best_state)
print('최종 학습 손실 :', history_loss[-1])
print('최종 학습 정확도 :', history_accuracy[-1])
print('최소 검증 손실 :', best_loss)

# 10. 다음 토큰을 확률적으로 선택하는 함수
# 모델이 예측한 로짓을 확률로 바꾼 뒤 그 확률에 따라 다음 토큰 하나를 추출
def sample_from_logits(logits, temperature=0.8, top_k=40):
    # 원본 로짓을 변경하지 않도록 복사
    logits = logits.detach().clone().float()

    # PAD, UNK처럼 생성하면 안 되는 토큰은 선택 대상에서 제외
    logits[PAD] = float('-inf')
    logits[UNK] = float('-inf')

    # temperature가 0 이하인 경우 가장 높은 점수를 가진 토큰 선택
    if temperature <= 0:
        return torch.argmax(logits).item()

    # temperature가 작을수록 확률이 높은 단어를 중심으로 선택
    # temperature가 클수록 다양한 단어가 선택될 가능성이 높아짐
    logits = logits / temperature

    # top_k가 지정되면 점수가 높은 상위 k개 후보만 사용
    if top_k > 0:
        k = min(top_k, logits.numel() - 2)  # PAD와 UNK를 제외한 최대 후보 개수
        top_values, top_indices = torch.topk(logits, k)

        probs = torch.softmax(top_values, dim=0)  # 상위 k개 토큰의 분류 점수만 확률로 변환
        # 확률에 따라 후보 중 하나의 위치를 선택
        result = torch.multinomial(probs, num_samples=1).item()

        return top_indices[result].item()

    # top_k가 0이면 PAD와 UNK를 제외한 전체 토큰 사용
    probs = torch.softmax(logits, dim=0)

    return torch.multinomial(probs, num_samples=1).item()


# 11. 토큰 ID를 실제 문장으로 변환하는 함수
def ids_to_text(ids):
    toks = [vocab[tid] for tid in ids]   # 토큰 번호를 실제 단어로 변환

    # [NL] 토큰을 실제 줄바꿈으로 복원
    toks = ['\n' if token == '[NL]' else token for token in toks]
    text = ' '.join(toks)
    text = re.sub(r' +([.,!?…])', r'\1', text)  # 문장부호 앞의 불필요한 공백 제거
    text = re.sub(r' *\n *', '\n', text)  # 줄바꿈 양쪽의 불필요한 공백 제거

    return text.strip()


# 12. 학습된 모델을 이용한 텍스트 생성
# 사용자가 입력한 시작 문장을 바탕으로 뒤에 이어질 문장을 생성하는 함수
def generateFunc(seed_text, max_new_tokens=80, temperature=0.8, top_k=40):
    # 학습 데이터와 동일한 방법으로 입력 문장 정제
    seed = clean_str(seed_text).replace('\n', ' [NL] ')
    seed_tokens = seed.split()

    # 시작 문장을 단어 번호로 변환, 미등록 단어는 UNK로 처리
    seed_ids = [tok2idx.get(token, UNK) for token in seed_tokens]

    # 모든 토큰이 미등록 단어이거나 입력 문장이 비어 있으면 생성 중단
    if not seed_ids or all(tid == UNK for tid in seed_ids):
        return '생성 불가 : 학습된 단어가 없다.'

    # 모델이 참고할 최근 SEQ_LEN개의 토큰만 사용
    # LSTM은 가변 길이 입력을 처리할 수 있으므로 짧은 문장에 PAD를 추가하지 않음
    context = seed_ids[-SEQ_LEN:]

    out_ids = []  # 새롭게 생성된 토큰 번호를 저장할 리스트

    model.eval()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # 배치 크기 1인 입력 시퀀스를 생성
            x = torch.tensor([context], dtype=torch.long, device=device)
            logits = model(x)[0, -1]  # Many-to-Many 출력 중 마지막 시점의 로짓만 사용

            # Temperature와 Top-K를 이용하여 다음 토큰 하나 선택
            tid = sample_from_logits(logits, temperature=temperature, top_k=top_k )
            out_ids.append(tid)  # 생성된 토큰 번호 저장

            # 예측된 토큰을 다음 입력에 추가하고 최근 SEQ_LEN개의 토큰만 유지
            context = (context + [tid])[-SEQ_LEN:]

    # 생성된 토큰 번호를 사람이 읽을 수 있는 문장으로 변환
    return ids_to_text(out_ids)

# 13. 최종 텍스트 생성 테스트
seed = '귀녀의 모습을 한번 쳐다보고 떠나려 했다.'
out = generateFunc(seed, max_new_tokens=100, temperature=0.8, top_k=40)
print('\n최종 텍스트 생성 결과 : ', seed + ' ' + out)

# 자연스러운 한국어 텍스트 생성이 목적이라면 공백 단위 모델의 복잡도를 계속 높이는 것보다 
# 글자 단위 또는 서브워드 단위로 토큰화하는 방식을 비교하는 것을 추천.
# Temperature와 Top-K 값을 변경하여 생성 결과의 차이를 비교할 수 있다.
# Temperature : 다음 단어의 확률 분포를 조절
# Top-K       : 점수가 높은 상위 K개의 단어만 예측 후보로 사용

# 학습 정확도가 높다고 해서 반드시 자연스러운 문장이 생성되는 것은 아니다.
# 충분한 학습 데이터, 적절한 토큰화, 문맥 학습 및 생성 전략이 중요하다.