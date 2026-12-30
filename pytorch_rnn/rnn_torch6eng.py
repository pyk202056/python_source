# 실습6) RNN으로 글자 단위 학습 후 영문 생성(Many-to-Many 방식)
# LSTM을 이용한 글자 단위 영문 텍스트 생성
# 영문 텍스트를 글자(Character) 단위로 학습하고, 이전 글자들의 문맥을 이용하여 다음 글자를 예측함으로써 
# 새로운 문장을 생성하는 언어 모델을 구현한 것이다.
# 기존 단어 단위(Word-Level) 텍스트 생성과 달리 글자 단위(Character-Level)로 학습하며, 
# One-Hot Encoding, Many-to-Many LSTM, 자기회귀(Autoregressive) 생성 방식을 사용한다.

# 이 실습의 핵심은 컴퓨터에 영문법이나 문장 작성 규칙을 직접 알려주지 않고, 
# 연속된 글자의 등장 패턴을 LSTM으로 학습하여 새로운 영문 텍스트를 생성한다는 것이다. 
# 다만 글자의 패턴을 학습하는 것이므로 의미적으로 자연스럽고 정확한 문장의 생성을 보장하지는 않는다.

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

torch.manual_seed(42)

# 1. 학습 데이터 불러오기
filename = 'rnn6text.txt'
with open(filename, encoding='utf-8') as f:
    et = f.read().lower()  # 영문자를 소문자로 변환하여 어휘 개수를 줄인다.

print(et[:300])
print('전체 글자 수 :', len(et))

# 2. 학습 데이터와 검증 데이터 분리
n_chars = len(et)  # 공백과 문장부호를 포함한 전체 글자 개수
split = int(n_chars * 0.9)  # 전체 텍스트의 90% 지점을 학습 구간의 끝으로 설정
train_text = et[:split]  # 앞부분 90%를 학습 데이터로 사용
val_text = et[split:]    # 뒷부분 10%를 검증 데이터로 사용

seq_length = 100  # 연속된 100개의 글자를 이용하여 각 시점의 다음 글자 예측
# 데이터가 적으면 시퀀스 길이 조정. 세 값 중 가장 작은 값을 반환
seq_length = min(seq_length, len(train_text) - 1, len(val_text) - 1)  
if seq_length < 2:
    raise ValueError('데이터가 너무 적어 학습 시퀀스 생성 X')

stride = 5  # 5글자씩 이동하면서 시퀀스를 생성하여 다양한 위치에서 문맥을 학습
print('학습 데이터 글자 수 :', len(train_text))
print('검증 데이터 글자 수 :', len(val_text))
print('시퀀스 길이 :', seq_length)

# 3. 문자 단위 어휘집 생성
# 학습 데이터에서만 어휘집을 생성하여 검증 데이터의 문자 정보를 미리 사용하지 않음
chars = sorted(set(train_text)) + ['[UNK]']  # 중복된 글자 제거 및 미등록 문자용 특수 토큰 추가
char_to_int = {char: index for index, char in enumerate(chars)}  # 각 글자를 고유한 정수 번호로 변환
int_to_char = {index: char for index, char in enumerate(chars)}  # 정수 번호를 실제 글자로 변환
UNK = char_to_int['[UNK]']  # 사전에 등록되지 않은 글자에 부여할 번호
n_vocab = len(chars)   # UNK를 포함한 전체 문자 어휘 개수
print('문자 어휘집 :', chars)   # ['\t', '\n', ' ', '"', "'", '(', ')', ',', '-', '.', '0', '1', ...
print('전체 어휘 크기 :', n_vocab)
print('검증 UNK 비율 :', sum(c not in char_to_int for c in val_text) / len(val_text))

# 4. 학습 시퀀스 생성(Many-to-Many 방식)
# 문자열을 입력 시퀀스와 정답 시퀀스로 변환하는 함수
def make_dataset(text, step):
    # 문자열의 각 문자를 문자 사전(Dictionary)에 등록된 정수 번호로 변환하후 텐서화. 사전에 없는 문자는 UNK 값으로 변환.
    # get(key, default)는 딕셔너리에 해당 키가 있으면 값을 반환하고, 없으면 지정한 기본값을 반환
    ids = torch.tensor([char_to_int.get(char, UNK) for char in text], dtype=torch.long)

    # unfold(dimension, size, step):텐서를 일정한 크기의 구간으로 나누면서 이동
    chunks = ids.unfold(0, seq_length + 1, step)  # seq_length+1개씩 추출하며 시작 위치를 step만큼 이동
    x = chunks[:, :-1]  # 현재 위치부터 연속된 seq_length개의 글자를 입력으로 사용
    y = chunks[:, 1:]   # 입력보다 한 칸 뒤의 글자들을 각 시점의 정답으로 사용
    return x, y  # 입력은 모델 내부에서 원핫 인코딩, 정답은 정수 번호 그대로 사용

x_train, y_train = make_dataset(train_text, stride)      # 학습용 입력 및 정답 데이터 생성
x_val, y_val = make_dataset(val_text, seq_length)        # 검증은 정답 중복을 줄이기 위해 시퀀스 길이만큼 이동
print('전체 학습 샘플 수 :', len(x_train), '전체 검증 샘플 수 :', len(x_val))
print('x_train.shape :', x_train.shape, 'y_train.shape :', y_train.shape)

# 첫 번째 학습 샘플을 실제 문자열로 변환하여 입력과 정답의 관계 확인
print('입력 시퀀스 :', ''.join(int_to_char[idx.item()] for idx in x_train[0]))
print('정답 시퀀스 :', ''.join(int_to_char[idx.item()] for idx in y_train[0]))

# 5. Dataset 및 DataLoader 구성
train_dataset = TensorDataset(x_train, y_train)  # 입력 데이터와 정답 데이터를 하나의 데이터셋으로 구성
val_dataset = TensorDataset(x_val, y_val)
batch_size = 32  # 한 번에 학습할 시퀀스 개수
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  # 각 시퀀스 내부의 글자 순서는 유지
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)  # 검증 데이터는 샘플 순서를 변경하지 않음

# 6. LSTM 모델 구축(Many-to-Many 방식)
class CharLSTMModel(nn.Module):
    def __init__(self):
        super().__init__()

        # input_size=n_vocab : 원핫 인코딩된 글자 벡터의 크기,  hidden_size=128 : 은닉 상태와 셀 상태의 크기
        # batch_first : 입력과 출력 형태를 (batch, sequence, feature)로 설정
        self.lstm1 = nn.LSTM(input_size=n_vocab, hidden_size=128, batch_first=True)
        self.dropout1 = nn.Dropout(0.2)  # 과적합 방지를 위해 학습 과정에서 일부 출력값을 0으로 설정
        self.lstm2 = nn.LSTM(input_size=128, hidden_size=128, batch_first=True)  # 첫 번째 LSTM의 출력 크기를 입력으로 사용
        self.dropout2 = nn.Dropout(0.2)  # 두 번째 LSTM의 출력에 Dropout 적용
        self.dense = nn.Linear(128, n_vocab)  # 각 시점의 은닉 상태를 전체 문자 후보에 대한 분류 점수로 변환

    def forward(self, x):  # 순전파 과정 정의
        encoded = F.one_hot(x, num_classes=n_vocab).float()  # (batch_size, seq_length, n_vocab)
        encoded[x == UNK] = 0.0  # 학습하지 않은 입력 글자는 0 벡터로 표현

        output, (hidden, cell) = self.lstm1(encoded)  # 첫 번째 LSTM에서 모든 시점의 은닉 상태 생성
        output = self.dropout1(output)  # (batch_size, seq_length, 128)
        output, (hidden, cell) = self.lstm2(output)  # 첫 번째 LSTM의 출력 시퀀스를 두 번째 LSTM에 전달
        output = self.dropout2(output)  # Many-to-Many 방식이므로 모든 시점의 은닉 상태 사용
        return self.dense(output)  # (batch_size, seq_length, n_vocab), Softmax는 적용하지 않는다.

# GPU가 사용 가능한 경우 CUDA를 사용하고 그렇지 않으면 CPU 사용
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('사용 장치 :', device)
model = CharLSTMModel().to(device)  # 모델을 지정한 연산 장치로 이동
print(model)

criterion = nn.CrossEntropyLoss(ignore_index=UNK)  # 미등록 정답은 손실 계산에서 제외
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # 초기 학습률과 모델 가중치 수정 방법 설정

# 검증 손실이 5회 연속 개선되지 않으면 학습률을 절반으로 줄인다.
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=4, min_lr=0.00001
)

# 7. 모델 저장 경로 및 학습 설정
chkpoint_path = 'data_stru/rnn6_many_to_many.pt'
os.makedirs(os.path.dirname(chkpoint_path), exist_ok=True)

epochs = 200   # 전체 학습 데이터를 최대 200번 반복하여 학습
patience = 20  # 검증 손실이 20회 연속 개선되지 않으면 학습 종료

best_loss = float('inf')  # 최소 검증 손실 저장을 위해 초깃값을 무한대로 설정
best_model_state = None   # 가장 좋은 모델의 가중치를 저장할 변수
wait = 0                  # 검증 손실이 연속으로 개선되지 않은 횟수

loss_history, val_loss_history = [], []  # Epoch별 학습 및 검증 손실 저장
accuracy_history, val_accuracy_history = [], []  # Epoch별 학습 및 검증 정확도 저장


# 8. 모델 학습 및 검증 함수
# training=True이면 모델 학습, False이면 검증 수행
def run_epoch(loader, training):
    model.train(training)  # 학습 모드 또는 평가 모드로 전환
    total_loss, correct, total = 0.0, 0, 0  # 전체 손실, 맞힌 글자 수, 예측 대상 글자 수

    with torch.set_grad_enabled(training):  # 학습 과정에서만 기울기 계산 활성화
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)  # 입력과 정답을 연산 장치로 이동
            valid = y_batch != UNK  # 사전에 등록된 정답 글자의 위치
            token_count = valid.sum().item()  # 손실 및 정확도 계산에 사용할 정답 글자 개수
            if token_count == 0:
                continue  # 평가할 수 있는 정답 글자가 없는 배치는 제외

            if training:
                optimizer.zero_grad()  # 이전에 계산된 기울기 초기화

            logits = model(x_batch)  # 모든 시점의 다음 글자 분류 점수 계산
            # 배치와 시점 차원을 합쳐 모든 글자의 다음 글자 예측 손실 계산
            loss = criterion(logits.reshape(-1, n_vocab), y_batch.reshape(-1))

            if training:
                loss.backward()  # 역전파를 통해 모델의 기울기 계산
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 기울기 폭주 방지
                optimizer.step()  # 계산된 기울기를 이용하여 모델의 가중치 수정

            total_loss += loss.item() * token_count  # 평균 손실에 글자 개수를 곱하여 전체 손실 누적
            predicted = torch.argmax(logits, dim=-1)  # 모든 시점에서 가장 높은 점수를 가진 글자 번호 선택
            correct += ((predicted == y_batch) & valid).sum().item()  # 미등록 정답을 제외하고 맞힌 글자 수 누적
            total += token_count  # 전체 예측 대상 글자 개수 누적

    if total == 0:
        raise ValueError('평가 가능한 정답 글자가 없습니다.')
    return total_loss / total, correct / total  # 전체 글자에 대한 평균 손실과 정확도 반환

# 9. 모델 학습
for epoch in range(epochs):
    epoch_loss, epoch_accuracy = run_epoch(train_loader, training=True)  # 학습 데이터를 이용하여 가중치 학습
    val_loss, val_accuracy = run_epoch(val_loader, training=False)  # 가중치 수정 없이 검증 손실 및 정확도 계산
    scheduler.step(val_loss)  # 검증 손실을 기준으로 다음 Epoch의 학습률 조절

    loss_history.append(epoch_loss)
    accuracy_history.append(epoch_accuracy)
    val_loss_history.append(val_loss)
    val_accuracy_history.append(val_accuracy)

    print(
        f'Epoch {epoch + 1}/{epochs}, loss: {epoch_loss:.4f}, accuracy: {epoch_accuracy:.4f}, '
        f'val_loss: {val_loss:.4f}, val_accuracy: {val_accuracy:.4f}, lr: {optimizer.param_groups[0]["lr"]:.6f}'
    )

    # 검증 손실이 이전보다 감소한 경우 가장 좋은 모델로 저장
    if val_loss < best_loss:
        best_loss, wait = val_loss, 0  # 최소 검증 손실 갱신 및 대기 횟수 초기화
        # 현재 모델의 가중치를 CPU로 이동하여 별도로 복사
        best_model_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
        # 모델을 다시 사용할 수 있도록 가중치와 문자 어휘집 및 설정값 저장
        torch.save({'model_state_dict': best_model_state, 'chars': chars,
                    'seq_length': seq_length, 'n_vocab': n_vocab}, chkpoint_path)
    else:
        wait += 1  # 검증 손실이 개선되지 않은 횟수 증가
        if wait >= patience:  # 검증 손실이 patience 횟수 동안 개선되지 않으면 학습 종료
            print('Early stopping')
            break

if best_model_state is None:
    raise RuntimeError('유효한 모델 가중치를 저장하지 못했습니다.')
model.load_state_dict(best_model_state)  # 검증 손실이 가장 낮았던 모델의 가중치 복원
print('마지막 Epoch 학습 손실 :', loss_history[-1])
print('마지막 Epoch 학습 정확도 :', accuracy_history[-1])
print('최소 검증 손실 :', best_loss)

# 10. 학습 곡선 시각화
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(loss_history, label='Train Loss')
plt.plot(val_loss_history, label='Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid()

plt.subplot(1, 2, 2)
plt.plot(accuracy_history, label='Train Accuracy')
plt.plot(val_accuracy_history, label='Validation Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid()
plt.tight_layout()
plt.show()

# 11. 다음 글자를 확률적으로 선택하는 샘플링 함수
# Temperature와 Top-K를 이용하여 다음 글자의 인덱스를 확률적으로 선택
def sample_with_temperatureFunc(logits, temperature=0.6, top_k=3):
    logits = logits.detach().clone().float()  # 원본 분류 점수를 변경하지 않도록 복사하고 실수형으로 변환
    logits[UNK] = float('-inf')  # UNK는 실제 글자가 아니므로 생성 후보에서 제외

    if temperature <= 0:  # Temperature가 0 이하이면 점수가 가장 높은 글자 선택(Argmax 방식)
        return torch.argmax(logits).item()

    logits = logits / temperature  # 값이 작을수록 높은 점수의 글자에 선택 확률이 집중된다.

    if top_k is not None and top_k > 0:  # Top-K가 설정되면 점수가 높은 상위 k개 후보 선택
        k = min(top_k, n_vocab - 1)  # UNK를 제외한 실제 글자 개수를 초과하지 않도록 제한
        values, indices = torch.topk(logits, k)  # 상위 k개의 분류 점수와 해당 글자 번호 추출
        probs = torch.softmax(values, dim=0)  # 상위 후보의 점수를 합계가 1인 확률분포로 변환
        return indices[torch.multinomial(probs, 1)].item()  # 확률에 따라 선택된 후보의 실제 글자 번호 반환

    probs = torch.softmax(logits, dim=0)  # Top-K를 사용하지 않으면 전체 글자의 점수를 확률로 변환
    return torch.multinomial(probs, 1).item()  # 전체 확률분포에 따라 다음 글자 번호 하나 선택

# 12. 학습된 모델을 이용한 영문 생성
# 사용자가 입력한 시작 문장을 바탕으로 새로운 글자를 연속적으로 생성하는 함수
def generate_text(model, seed_text, steps=1000, temperature=0.6, top_k=3):
    seed_text = seed_text.lower()  # 학습 데이터와 동일하게 영문자를 소문자로 변환
    if not seed_text or any(char not in char_to_int for char in seed_text):  # 빈 입력 또는 미등록 글자 확인
        return '생성 불가 : 입력이 비었거나 학습하지 않은 글자가 있습니다.'

    pattern = [char_to_int[char] for char in seed_text[-seq_length:]]  # 최근 seq_length개의 글자를 정수 번호로 변환
    generated = []  # 새롭게 생성된 글자를 저장할 리스트
    model.eval()  # 평가 모드로 변경하여 Dropout 비활성화

    with torch.inference_mode():  # 글자 생성 시에는 기울기를 계산하지 않는다.
        for _ in range(steps):
            x_input = torch.tensor([pattern], dtype=torch.long, device=device)  # (1, 현재 시퀀스 길이)
            logits = model(x_input)[0, -1, :]  # 실제 텍스트 생성에서는 마지막 시점의 다음 글자 예측값만 사용
            idx = sample_with_temperatureFunc(logits, temperature, top_k)  # Temperature와 Top-K를 적용하여 글자 선택
            generated.append(int_to_char[idx])  # 예측한 글자 번호를 실제 문자로 변환하여 결과에 추가
            pattern = (pattern + [idx])[-seq_length:]  # 예측된 글자를 다음 입력에 추가하고 최근 seq_length개만 유지

    return seed_text + ''.join(generated)  # 최초 입력 문장과 새롭게 생성된 글자를 하나의 문자열로 결합

print('\n문장 생성하기 -----------')
seed_text = 'Supreme Court Chief Justice '   # 새로운 문장을 생성하기 위한 시작 문자열 지정
steps = 500        # 추가로 생성할 문자 개수
temperature = 0.6  # 높은 확률의 글자를 중심으로 선택
top_k = 3          # 점수가 높은 상위 3개의 글자만 후보로 사용

gen_text = generate_text(model, seed_text, steps=steps, temperature=temperature, top_k=top_k)
print(f'seed : "{seed_text}"')
print('\n[생성 결과] ', gen_text)

print('\n[새로운 문장 생성 테스트]')
seed_text = 'They argued that decisions '
gen_text = generate_text(model, seed_text, steps=300, temperature=0.6, top_k=3 )
print(gen_text)

# Many-to-Many 방식은 모든 시점의 다음 글자를 예측하면서 학습한다.
# 실제 텍스트 생성 과정에서는 가장 마지막 시점의 예측 결과만 사용한다.
# 예측한 글자를 다시 입력에 추가하여 다음 글자를 연속적으로 생성한다.