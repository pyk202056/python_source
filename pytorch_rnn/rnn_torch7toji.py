# 실습7) 토지 소설을 글자 단위로 학습한 후 소설쓰기
# 현재는 앞서 진행한 실습6과 동일한 글자 단위 자연어 생성이지만, One-Hot Encoding 대신 Embedding을 사용한다.
# Many-to-Many 방식으로 각 시점의 다음 글자를 예측하는 언어 모델이다.
# Embedding을 이용하여 글자를 실수 벡터로 변환하고 LSTM으로 문맥을 학습한다.
# 예측한 글자를 다음 입력에 추가하여 연속적으로 텍스트를 생성한다.
# 참고 : 영문자는 일반적으로 문자 종류가 적기 때문에 One-Hot Encoding도 사용할 수 있다. 
# 반면 한글은 등장하는 문자종류가 상대적으로 많아질 수 있어 Embedding을 사용 입력특성의 차원을 줄이는 것이 효율적.

# 특히 다음 세 가지가 중요.
# - 기존 전처리 코드에서는 줄바꿈을 제거하므로 문장이 서로 붙을 수 있다.
# - Many-to-Many 방식을 적용하면 하나의 시퀀스에서 모든 시점의 다음 글자를 학습할 수 있다.
# - 소설 데이터는 크기가 클 수 있으므로 모든 시퀀스를 미리 생성하여 저장하기보다는 
#   Dataset을 이용해 필요한 시퀀스만 꺼내 사용하는 것이 효율적이다.
"""
Many-to-One
입력 시퀀스  
나   는   ␣  학  교  ->  에    :  마지막 글자 다음에 등장할 글자 1개만 학습

Many-to-Many
입력 시퀀스(x)  :  나   는   ␣  학  교  
정답 시퀀스(y)  :  는   ␣   학  교  에
모든 시점의 다음 글자를 정답으로 사용. ␣는 공백 문자이다.
"""

# 이번 실습의 핵심은 대량의 한글 텍스트를 글자 단위로 처리하면서 Embedding과 
# 사용자 정의 Dataset을 활용하여 Many-to-Many 언어 모델을 효율적으로 학습하는 것이다.

import random
import re
from pathlib import Path
from urllib.request import urlretrieve
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

torch.manual_seed(42) 
random.seed(42)

# 1. 데이터 파일 다운로드
url = 'https://raw.githubusercontent.com/pykwon/etc/master/rnn_test_toji.txt'
path = Path('rnn_test_toji.txt')

# 학습 데이터 파일이 존재하지 않을 때만 다운로드
if not path.exists():
    urlretrieve(url, path)

with open(path, 'r', encoding='utf-8') as f:
    text = f.read()  # 소설 전체 내용을 하나의 문자열로 읽는다.

print('글자 수 :', len(text), '행 수 :', len(text.splitlines())) # 글자 수:677125 행 수:18560
print(text[:100])

# 2. 텍스트 전처리.  운영체제에 따라 서로 다른 줄바꿈 형식을 하나로 통일
text = text.replace('\r\n', '\n').replace('\r', '\n')

# 한글, 숫자, 공백, 줄바꿈, 주요 문장부호만 남기고 나머지는 공백으로 변경
text = re.sub(r"""[^가-힣0-9 \n.,?!…"'-]""", ' ', text)
text = re.sub(r' +', ' ', text)        # 연속된 공백을 하나의 공백으로 줄인다.
text = re.sub(r' *\n *', '\n', text)   # 줄바꿈 앞뒤의 불필요한 공백 제거
text = text.strip()  # 문자열 앞뒤의 불필요한 공백 제거
print('전처리 후 글자 수 :', len(text), '행 수 :', len(text.splitlines()))

# 3. 주요 학습 설정
maxlen = 64       # 한 번에 입력할 글자의 개수(시퀀스 길이)
step = 32         # 시퀀스를 자르는 간격(STRIDE)
batch_size = 32   # 한 번에 학습할 시퀀스 개수
embed_dim = 64    # 각 글자를 표현하는 임베딩 벡터의 크기
hidden_size = 128  # LSTM의 은닉 상태 크기

epochs = 50   # 전체 학습 데이터를 최대 50번 반복하여 학습
patience = 8  # 검증 손실이 8회 연속 개선되지 않으면 학습 종료

# 4. 학습 데이터와 검증 데이터 분리
split = int(len(text) * 0.95)  # 전체 텍스트의 95% 지점 계산
train_text = text[:split]      # 앞부분 95%를 학습 데이터로 사용
val_text = text[split:]        # 나머지 5%를 검증 데이터로 사용

# 입력 시퀀스와 정답 시퀀스를 생성할 수 있는 데이터가 충분한지 확인
if len(train_text) <= maxlen or len(val_text) <= maxlen:
    raise ValueError('데이터가 적어 학습 시퀀스를 만들 수 없다.')

print('학습 데이터 글자 수 :', len(train_text))  # 615092
print('검증 데이터 글자 수 :', len(val_text))    # 32374

# 5. 고유 문자 정의 및 문자 사전 생성
# 학습 텍스트에 등장한 고유 문자 목록을 만든다.
chars = ['[UNK]'] + sorted(set(train_text))  # 학습하지 않은 문자를 처리하기 위한 UNK 특수 토큰 추가

UNK = 0  # 미등록 문자에 사용할 토큰 번호
vocab_size = len(chars)  # UNK를 포함한 전체 문자 어휘 개수
print('사용 가능 문자 수 :', vocab_size)   # 1565

# 문자와 인덱스 매핑
char_indices = {char: index for index, char in enumerate(chars)}  # 문자 → 숫자
indices_char = {index: char for index, char in enumerate(chars)}  # 숫자 → 문자
print('샘플 문자 사전 :', list(char_indices.items())[:20])  # [('[UNK]', 0), ('\n', 1), (' ', 2), ...

# 6. 정수 인코딩 : 각 문자를 고유한 정수 번호로 변환하고 미등록 문자는 UNK로 처리
train_ids = torch.tensor([char_indices.get(char, UNK) for char in train_text], dtype=torch.long)
val_ids = torch.tensor([char_indices.get(char, UNK) for char in val_text], dtype=torch.long)
# 검증 데이터에 학습하지 않은 문자가 얼마나 포함되어 있는지 확인
print('검증 데이터 UNK 비율 :', (val_ids == UNK).float().mean().item())  # 0.000216222

# 7. 학습 데이터 준비(Many-to-Many 방식) : 필요한 시퀀스만 꺼내 사용할 수 있도록 Dataset 클래스 정의
class TextDataset(Dataset):
    def __init__(self, token_ids, maxlen, step):
        self.token_ids = token_ids  # 전체 문자 번호 시퀀스 저장
        self.maxlen = maxlen        # 입력 시퀀스 길이 저장
        self.step = step            # 시퀀스를 자르는 간격 저장

    def __len__(self):
        # 전체 데이터에서 생성할 수 있는 학습 시퀀스 개수 계산
        return (len(self.token_ids) - self.maxlen - 1) // self.step + 1

    def __getitem__(self, index):
        start = index * self.step  # 현재 학습 샘플의 시작 위치 계산
        chunk = self.token_ids[start:start + self.maxlen + 1]  # 입력과 정답에 필요한 65개 글자 추출
        x = chunk[:-1]  # 마지막 값을 제외한 입력 시퀀스
        y = chunk[1:]   # 입력보다 한 칸씩 뒤의 글자를 정답으로 사용
        return x, y

# 학습용 및 검증용 데이터셋 생성
train_dataset = TextDataset(train_ids, maxlen, step)
val_dataset = TextDataset(val_ids, maxlen, maxlen)  # 검증 데이터는 정답 중복을 줄이기 위해 64개씩 이동

# 첫 번째 학습 시퀀스의 입력 및 정답 데이터 확인
sample_x, sample_y = train_dataset[0]
print('입력 시퀀스 :', ''.join(indices_char[i.item()] for i in sample_x)) # 제 1 편 어둠의 발소리
print('정답 시퀀스 :', ''.join(indices_char[i.item()] for i in sample_y))
print('입력 Shape :', sample_x.shape, '정답 Shape :', sample_y.shape)  # 각각 (64,)

# 8. DataLoader 구성
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  # Epoch마다 샘플순서 변경
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)  # 검증 데이터는 순서 변경 X
print('학습시퀀스 개수 :', len(train_dataset), '검증시퀀스 개수 :', len(val_dataset)) # 19220 505

# 9. LSTM 모델 구축(Many-to-Many 방식)
class CharLSTMModel(nn.Module):
    def __init__(self):
        super().__init__()

        # 각 글자의 정수 인덱스를 학습 가능한 64차원 실수 벡터로 변환
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=UNK)  # 미등록 문자는 고정된 0 벡터로 표현
        
        # input_size : 각 시점의 임베딩 벡터 크기, hidden_size : 은닉 상태와 셀 상태의 크기
        self.lstm = nn.LSTM(input_size=embed_dim, hidden_size=hidden_size, batch_first=True)
        self.dropout = nn.Dropout(0.2)  # 과적합 방지를 위해 학습 과정에서 일부 출력값을 0으로 설정
        self.output = nn.Linear(hidden_size, vocab_size)  # 각 시점의 은닉 상태를 문자 후보별 점수로 변환

    def forward(self, x):  # 순전파 과정 정의
        x = self.embedding(x)  # (batch_size, maxlen, embed_dim)
        
        # output : 모든 시점의 은닉 상태, hidden : 마지막 은닉 상태, cell : 마지막 셀 상태
        output, (hidden, cell) = self.lstm(x)  # (batch_size, maxlen, hidden_size)
        output = self.dropout(output)  # Many-to-Many 방식이므로 모든 시점의 은닉 상태에 Dropout 적용
        return self.output(output)  # (batch_size, maxlen, vocab_size), Softmax는 적용하지 않는다.

# GPU가 사용 가능한 경우 CUDA를 사용하고 그렇지 않으면 CPU 사용
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('사용 장치 :', device)
model = CharLSTMModel().to(device)  # 모델을 지정한 연산 장치로 이동
print(model)

# 10. 손실 함수 및 최적화 알고리즘 설정
criterion = nn.CrossEntropyLoss(ignore_index=UNK)  # 미등록 정답은 손실 계산에서 제외
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001)  # 초기 학습률과 가중치 수정 방법 설정

# 검증 손실이 3회 연속 개선되지 않는 상황에서는 학습률을 절반으로 줄인다.
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=2, min_lr=0.00001
)

# 11. 모델 학습 준비
checkpoint_path = 'toji_char_lstm.pt'  # 기존 Many-to-One 모델과 구분하여 저장

best_loss = float('inf')  # 현재까지 가장 낮은 검증 손실 저장
best_model_state = None   # 가장 좋은 모델의 가중치 저장
wait = 0                  # 검증 손실이 개선되지 않은 연속 횟수
loss_history, val_loss_history = [], []  # Epoch별 학습 및 검증 손실 저장
accuracy_history, val_accuracy_history = [], []  # Epoch별 학습 및 검증 정확도 저장

# 12. 모델 학습 및 검증 함수
# training=True이면 학습, False이면 검증을 수행한다.
def run_epoch(loader, training):
    model.train(training)  # 모델을 학습 또는 평가 모드로 전환
    total_loss, total_count, correct_count = 0.0, 0, 0  # 전체 손실, 예측 대상 글자 수, 맞힌 글자 수

    with torch.set_grad_enabled(training):  # 학습할 때만 기울기 계산 활성화
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)  # 입력과 정답을 연산 장치로 이동
            valid = y_batch != UNK  # 사전에 등록된 정답 글자의 위치
            token_count = valid.sum().item()  # 현재 배치에서 손실 및 정확도 계산에 사용할 글자 개수
            
            if token_count == 0:
                continue  # 미등록 정답만 있는 배치는 제외

            if training:
                optimizer.zero_grad(set_to_none=True)  # 이전 배치에서 계산된 기울기 초기화

            logits = model(x_batch)  # 각 시점의 다음 글자에 대한 분류 점수 계산
            # 배치와 시점 차원을 합쳐 모든 시점의 다음 글자에 대한 손실 계산
            loss = criterion(logits.reshape(-1, vocab_size), y_batch.reshape(-1))

            if training:
                loss.backward()  # 역전파를 수행한다.
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 기울기 폭주 방지
                optimizer.step()  # 계산된 기울기를 이용하여 모델의 가중치 수정

            total_loss += loss.item() * token_count  # 평균 손실에 글자 수를 곱하여 전체 손실 누적
            total_count += token_count  # 등록된 정답 글자 개수 누적
            predicted = torch.argmax(logits, dim=-1)  # 각 시점에서 가장 높은 점수를 가진 글자 번호 선택
            correct_count += ((predicted == y_batch) & valid).sum().item()  # 미등록 정답을 제외하고 맞힌 글자 수 누적

    if total_count == 0:
        raise ValueError('평가 가능한 정답 글자가 없습니다.')
    
    return total_loss / total_count, correct_count / total_count  # 전체 글자에 대한 평균 손실 및 정확도 반환

# 13. 모델 학습
for epoch in range(epochs):
    epoch_loss, epoch_accuracy = run_epoch(train_loader, training=True)  # 학습 데이터를 이용하여 가중치 학습
    val_loss, val_accuracy = run_epoch(val_loader, training=False)  # 가중치 수정 없이 검증 성능 확인
    scheduler.step(val_loss)  # 검증 손실을 기준으로 다음 Epoch의 학습률 조절
    
    loss_history.append(epoch_loss)
    val_loss_history.append(val_loss)
    accuracy_history.append(epoch_accuracy)
    val_accuracy_history.append(val_accuracy)

    print(
        f'Epoch {epoch + 1}/{epochs}, loss: {epoch_loss:.4f}, accuracy: {epoch_accuracy:.4f}, '
        f'val_loss: {val_loss:.4f}, val_accuracy: {val_accuracy:.4f}, lr: {optimizer.param_groups[0]["lr"]:.6f}'
    )

    # 현재 검증 손실이 가장 낮으면 모델 가중치를 저장한다.
    if val_loss < best_loss:
        best_loss, wait = val_loss, 0  # 최소 검증 손실 갱신 및 대기 횟수 초기화
        # 현재 모델의 가중치를 CPU로 이동하여 별도로 복사
        best_model_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        # 모델 가중치와 문자 사전 및 주요 설정값을 함께 저장
        torch.save({'model_state_dict': best_model_state, 'chars': chars, 'vocab_size': vocab_size,
                    'maxlen': maxlen, 'embed_dim': embed_dim, 'hidden_size': hidden_size}, checkpoint_path)
    else:
        wait += 1  # 검증 손실이 개선되지 않은 연속 횟수 증가
        if wait >= patience:  # 검증 손실이 patience 횟수 동안 개선되지 않으면 학습 종료
            print('Early stopping')
            break

# 유효한 최적 모델이 저장되었는지 확인
if best_model_state is None:
    raise RuntimeError('유효한 모델 가중치를 저장하지 못함')

model.load_state_dict(best_model_state)  # 검증 손실이 가장 낮았던 모델의 가중치를 복원한다.
print('최소 검증 손실 :', best_loss)
print('모델 저장 완료 :', checkpoint_path)

# 14. 샘플링 함수 정의
# Temperature와 Top-K를 이용하여 다음 글자를 확률적으로 선택
def sample(logits, temperature=0.7, top_k=10):
    logits = logits.detach().clone().float()  # 원본 logits를 변경하지 않도록 복사하고 실수형으로 변환
    logits[UNK] = float('-inf')  # UNK는 실제 글자가 아니므로 생성 후보에서 제외

    if temperature <= 0:  # Temperature가 0 이하이면 가장 높은 점수의 글자 선택
        return torch.argmax(logits).item()

    logits = logits / temperature  # 값이 작을수록 높은 점수의 글자에 선택 확률이 집중된다.

    if top_k is not None and top_k > 0:   # Top-K를 사용하면 점수가 높은 상위 k개 후보만 선택
        k = min(top_k, vocab_size - 1)       # UNK를 제외한 실제 글자 개수를 초과하지 않도록 제한
        values, indices = torch.topk(logits, k)  # 상위 k개의 분류 점수와 해당 글자 번호 추출
        probs = torch.softmax(values, dim=0)     # 상위 후보의 점수를 확률값으로 변환
        return indices[torch.multinomial(probs, 1)].item()  # 확률에 따라 선택된 후보의 실제 문자 번호 반환

    probs = torch.softmax(logits, dim=0)  # Top-K를 사용하지 않으면 전체 글자의 점수를 확률값으로 변환
    return torch.multinomial(probs, 1).item()  # 확률 분포에 따라 문자 하나를 선택한다.

# 15. 학습된 모델을 이용한 텍스트 생성 함수
def generate_text(model, seed_text, steps=500, temperature=0.7, top_k=10):
    if not seed_text:  # 시작 문장이 비어 있는지 확인
        raise ValueError('시작 문장을 입력해야 함')

    # 시작 문장에서 가장 최근 maxlen개의 글자만 정수 인덱스로 변환
    pattern = [char_indices.get(char, UNK) for char in seed_text[-maxlen:]]
    if all(idx == UNK for idx in pattern):  # 입력 문맥이 모두 미등록 문자인 경우 생성 중단
        raise ValueError('학습된 문자가 포함된 시작 문장을 입력해야 함')

    generated = []  # 새롭게 생성된 글자를 저장할 리스트
    model.eval()  # 평가 모드로 전환하여 Dropout 비활성화

    # inference_mode() : 모델을 학습하지 않고 추론(Inference)만 수행할 때 사용
    with torch.inference_mode():  # 텍스트 생성 시에는 기울기 계산이 필요 X
        for _ in range(steps):  # 지정한 글자 수만큼 예측 반복
            x = torch.tensor([pattern], dtype=torch.long, device=device)  # (1, 현재 시퀀스 길이)
            logits = model(x)[0, -1, :]  # 실제 생성 시에는 마지막 시점의 다음 글자 예측만 사용
            next_index = sample(logits, temperature, top_k)  # Temperature와 Top-K를 적용하여 다음 글자 선택
            next_char = indices_char[next_index]  # 정수 인덱스를 실제 문자로 변환한다.
            
            generated.append(next_char)  # 예측한 글자를 최종 생성 결과에 추가
            pattern = (pattern + [next_index])[-maxlen:]  # 예측한 글자를 입력에 추가하고 최근 maxlen개만 유지
            print(next_char, end='', flush=True)  # 생성된 글자를 화면에 바로 출력한다.

    return seed_text + ''.join(generated)  # 시작 문장과 새롭게 생성한 글자를 하나의 문자열로 결합

# 16. 시작 문장 준비 : 학습 데이터 내에서 시작 위치를 무작위로 선택
start_index = random.randint(0, len(train_text) - maxlen)

# 시작 위치에서 maxlen개의 글자를 추출
seed_text = train_text[start_index:start_index + maxlen]
print('\n시작 문장 :', seed_text)

print('\n생성 시작...\n')
# 생성할 문자 개수 및 샘플링 방식 설정
steps = 500        # 생성할 글자 수
temperature = 0.7  # 높은 점수의 글자를 중심으로 확률 조절
top_k = 10         # 다음 글자 후보의 최대 개수

# 학습된 모델을 이용하여 새로운 텍스트 생성
final_text = generate_text(model, seed_text, steps=steps, temperature=temperature, top_k=top_k)
print('\n\n생성된 텍스트:\n', final_text)

# 17. 생성된 텍스트 저장
with open('generated_text.txt', 'w', encoding='utf-8') as f:
    f.write(final_text)  # 시작 문장과 생성된 텍스트를 파일로 저장

print('\n텍스트 저장 완료 → generated_text.txt')
