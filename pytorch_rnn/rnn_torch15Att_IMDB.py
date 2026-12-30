# 실습15) IMDB 리뷰 감성 분류 : 2층 BiLSTM + Bahdanau Attention
# 양방향 LSTM(BiLSTM)과 Bahdanau Attention을 결합하여 IMDB 영화 리뷰의 긍정·부정 감성을 분류하고, 
# 모델이 어떤 단어에 집중했는지 확인하는 실습한다.

# 양방향 LSTM의 모든 시점의 은닉 상태를 참고하여 긍정(1), 부정(0)을 분류한다.
# 이전 실습과 달리 Attention의 가중치를 신경망이 학습한다.

# 이번 코드는 BiLSTM과 Attention을 이용하여 영화 리뷰 전체의 문맥을 파악하고, 
# 감성 분류에 중요한 정보를 더 많이 반영하여 긍정 또는 부정으로 분류하는 방법을 설명한다.
# 특히 이전 실습과 달리 Attention 계층을 실제로 학습한다는 점이 중요하다.

# BiLSTM을 이용하여 입력 문장의 앞뒤 문맥을 학습하고,
# Bahdanau Attention을 적용하여 각 입력 위치의 중요도를 계산한다.
# 모든 시점의 은닉 상태에 Attention Weight를 적용하여
# 문장의 주요 정보가 반영된 Context Vector를 생성한다.

# Context Vector를 이용하여 영화 리뷰를 긍정 또는 부정으로 분류한다.
# 이전 실습과 달리 Attention 계층의 가중치도 역전파를 통해 학습한다.
# Many-to-One 방식의 이진 분류 모델이다.

# 최초 실행: pip install datasets
import copy
import html
import random
import re
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
from datasets import load_dataset
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
from torch.utils.data import Dataset, DataLoader

# 1. 실행 환경 설정
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("실행 장치:", device, flush=True)

# 2. 주요 설정값
FAST_MODE = device.type == "cpu"  # CPU에서는 일부 데이터를 사용한다. False이면 전체 데이터 학습
vocab_size = 10000
max_len = 200  # 긴 리뷰는 마지막 200개 토큰을 사용한다.
embedding_dim = 128
hidden_size = 64
attention_units = 64
batch_size = 64
epochs = 5 if FAST_MODE else 10
patience = 3
learning_rate = 0.001
PAD_IDX, UNK_IDX = 0, 1

# 3. IMDB 데이터 불러오기
imdb_data = load_dataset("stanfordnlp/imdb")

# 테스트데이터는 최종 평가에 사용하고,훈련 데이터의 10%를 검증데이터로 분리(긍정·부정 비율유지).
train_valid = imdb_data["train"].train_test_split(
    test_size=0.1, seed=42, stratify_by_column="label"
)
train_data = train_valid["train"]
valid_data = train_valid["test"]
test_data = imdb_data["test"]

# CPU 실습 시 학습 시간을 줄이기 위해 각 데이터에서 일부 샘플을 추출한다.
def select_data(data, size):
    if len(data) <= size:
        return data
    return data.train_test_split(train_size=size, seed=42, \
                            stratify_by_column="label")["train"]

if FAST_MODE:
    train_data = select_data(train_data, 4000)
    valid_data = select_data(valid_data, 1000)
    test_data = select_data(test_data, 2000)

print("빠른 실습 모드:", FAST_MODE)
print("훈련/검증/테스트:", len(train_data), len(valid_data), len(test_data), flush=True)

# 4. 토큰화 및 단어 사전 생성
html_pattern = re.compile(r"<[^>]+>")
word_pattern = re.compile(r"[A-Za-z0-9']+")

def tokenize(text):
    # HTML 태그를 제거하고 영어 문장을 단어 단위로 분리한다.
    text = html.unescape(text).lower()
    text = html_pattern.sub(" ", text)
    return word_pattern.findall(text)

# 단어 사전은 훈련 데이터만 사용하여 생성한다. 토큰화는 한 번만 수행하고 결과를 재사용한다.
print("리뷰 토큰화 및 정수 인코딩 중...", flush=True)
train_tokens = [tokenize(text) for text in train_data["text"]]
counter = Counter(word for tokens in train_tokens for word in tokens)

# 0번: Padding, 1번: 사전에 없는 단어
word_to_index = {"<pad>": PAD_IDX, "<unk>": UNK_IDX}

# 가장 빈도가 높은 단어를 기준으로 최대 10,000개의 단어 사전을 만든다.
for word, _ in counter.most_common(vocab_size - 2):
    word_to_index[word] = len(word_to_index)
print("단어 사전 크기:", len(word_to_index))

def encode_review(tokens):
    # 긴 리뷰는 마지막 max_len개 토큰을 사용한다.
    sequence = [word_to_index.get(word, UNK_IDX) for word in tokens[-max_len:]]
    # 빈 리뷰도 최소 1개 토큰을 가진 시퀀스로 만들어 LSTM과 Attention이 처리할 수 있게 한다.
    return torch.tensor(sequence or [UNK_IDX], dtype=torch.long)


# 5. Dataset과 DataLoader
class IMDBDataset(Dataset):
    def __init__(self, data, tokens=None):
        if tokens is None:
            tokens = [tokenize(text) for text in data["text"]]
        self.sequences = [encode_review(words) for words in tokens]  # 학습 전 정수인코딩 완료
        self.labels = torch.tensor(data["label"], dtype=torch.float32)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return self.sequences[index], self.labels[index]

# 배치별로 가장 긴 리뷰에 맞춰 오른쪽에 패딩한다(동적 패딩).
# 전체 리뷰를 max_len으로 고정 패딩하는 방식보다 불필요한 연산을 줄일 수 있다.
def collate_fn(batch):
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(seq) for seq in sequences], dtype=torch.long)
    inputs = pad_sequence(sequences, batch_first=True, padding_value=PAD_IDX)
    return inputs, lengths, torch.stack(labels)

train_loader = DataLoader(IMDBDataset(train_data, train_tokens), batch_size=batch_size,
                        shuffle=True, collate_fn=collate_fn)
valid_loader = DataLoader(IMDBDataset(valid_data), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_fn)
test_loader = DataLoader(IMDBDataset(test_data), batch_size=batch_size,
                        shuffle=False, collate_fn=collate_fn)

# 6. 바다나우 어텐션(Bahdanau 방식의 Additive Attention)
# LSTM의 마지막 은닉 상태만 사용하는 대신, 모든 시점의 은닉 상태를 다시 참고한다.
# 현재 Query와 관련성이 높은 입력 위치에 더 높은 Attention Weight를 부여한다.
class BahdanauAttention(nn.Module):
    def __init__(self, units):
        super().__init__()

        # BiLSTM 출력 차원: forward 64 + backward 64 = 128
        self.W1 = nn.Linear(hidden_size * 2, units)  # 각 시점의 은닉상태(Key 할) 변환
        self.W2 = nn.Linear(hidden_size * 2, units)  # 마지막 은닉상태(Query) 변환
        self.V = nn.Linear(units, 1)  # 결합된 특징을 하나의 Attention Score로 변환(Value 텐서와는 다른 학습 계층)

    def forward(self, values, query, mask):
        # values: (batch_size, seq_len, hidden_size * 2)
        # query : (batch_size, hidden_size * 2)
        # seq_len은 현재 배치에서 가장 긴 리뷰의 길이이다.

        # 모든 시점의 values와 더할 수 있도록 query의 시간축 차원을 추가한다.
        hidden_with_time_axis = query.unsqueeze(1)  # (B, 1, 128)

        # Additive Attention: 내적 대신 선형 변환, 덧셈, tanh, 선형 변환으로 점수를 구한다.
        score = self.V(torch.tanh(self.W1(values) + self.W2(hidden_with_time_axis)))
        score = score.squeeze(-1)  # (B, seq_len, 1) -> (B, seq_len)

        # Padding 위치에는 Attention이 적용되지 않도록 -무한대를 넣는다.
        score = score.masked_fill(~mask, float("-inf"))

        # 각 리뷰의 시간축을 기준으로 Softmax (batch_size, seq_len)
        attention_weights = torch.softmax(score, dim=1)

        # Attention Weight와 모든 시점의 LSTM 출력(Value)을 가중합한다.
        # (B, 1, seq_len) @ (B, seq_len, 128) -> (B, 1, 128) -> (B, 128)
        context_vector = torch.bmm(attention_weights.unsqueeze(1), values).squeeze(1)
        return context_vector, attention_weights


# 7. 2층 BiLSTM + Attention 모델(Many-to-One 감성 분류)
class BiLSTMAttentionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(word_to_index), 
                            embedding_dim, padding_idx=PAD_IDX)

        # num_layers=2: 양방향 LSTM을 두 층으로 구성
        # bidirectional=True: 순방향과 역방향 LSTM 사용
        self.lstm = nn.LSTM(embedding_dim, hidden_size, num_layers=2,
                            batch_first=True, bidirectional=True, dropout=0.5)

        self.attention = BahdanauAttention(attention_units)
        self.dense1 = nn.Linear(hidden_size * 2, 20)
        self.dropout = nn.Dropout(0.5)  # 과적합 완화

        # 이진 분류이므로 출력값은 1개
        self.output_layer = nn.Linear(20, 1)

    def forward(self, inputs, lengths):
        # inputs: (batch_size, seq_len)
        embedded = self.embedding(inputs)  # (batch_size, seq_len, embedding_dim)

        # Padding이 LSTM 상태 계산에 영향을 주지 않도록 실제 리뷰 길이로 PackedSequence 생성
        packed = pack_padded_sequence(embedded, lengths.cpu(), 
                                    batch_first=True, enforce_sorted=False)
        packed_output, (hidden, cell) = self.lstm(packed)

        # 모든 시점의 LSTM 출력을 다시 패딩된 텐서 형태로 복원
        lstm_output, _ = pad_packed_sequence(packed_output, 
                                    batch_first=True, total_length=inputs.size(1))

        # hidden: (num_layers * num_directions, batch_size, hidden_size)
        # 마지막 LSTM 층의 순방향과 역방향 은닉 상태를 연결해 Query 생성
        state_h = torch.cat([hidden[-2], hidden[-1]], dim=1)  # (batch_size, 128)

        # 실제 단어는 True, Padding은 False
        attention_mask = inputs != PAD_IDX

        # 모든 시점의 은닉 상태는 Key 및 Value 역할, 마지막 양방향 은닉 상태는 Query 역할
        context_vector, attention_weights = \
                self.attention(lstm_output, state_h, attention_mask)

        x = torch.relu(self.dense1(context_vector))  # 문맥 벡터에서 감성 분류에 필요한 특징 추출
        x = self.dropout(x)
        # BCEWithLogitsLoss를 사용하므로 모델 내부에서는 Sigmoid를 적용하지 않는다.
        logits = self.output_layer(x).squeeze(1)  # (batch_size,)
        return logits, attention_weights

model = BiLSTMAttentionModel().to(device)
print(model)

# 8. 손실 함수와 옵티마이저
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

# 9. 학습 및 평가 함수
def run_epoch(data_loader, training=False):
    model.train(training)  # 학습/평가 모드를 전환한다.
    total_loss, total_correct, total_count = 0.0, 0, 0

    with torch.set_grad_enabled(training):  # 검증·테스트 시 기울기 계산 비활성화
        for step, (inputs, lengths, labels) in enumerate(data_loader, start=1):
            inputs, labels = inputs.to(device), labels.to(device)
            # lengths는 pack_padded_sequence에 전달할 CPU 텐서이므로 이동하지 않는다.
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits, _ = model(inputs, lengths)
            loss = criterion(logits, labels)

            if training:
                loss.backward()
                # LSTM에서 발생할 수 있는 기울기 폭주 방지
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            # 정확도 계산에 사용할 때만 Sigmoid로 0~1 사이의 확률로 변환한다.
            predictions = (torch.sigmoid(logits.detach()) >= 0.5).float()
            total_loss += loss.item() * labels.size(0)
            total_correct += (predictions == labels).sum().item()
            total_count += labels.size(0)

            if training and step % 50 == 0:
                print(f"  배치 {step}/{len(data_loader)} 학습 완료", flush=True)

    return total_loss / total_count, total_correct / total_count


# 10. 모델 학습(검증 손실 기준 조기 종료)
best_valid_loss = float("inf")
best_model_state = None
wait = 0

for epoch in range(1, epochs + 1):
    print(f"Epoch {epoch}/{epochs} 학습 시작", flush=True)
    train_loss, train_accuracy = run_epoch(train_loader, training=True)
    valid_loss, valid_accuracy = run_epoch(valid_loader)

    print(f"Epoch {epoch}/{epochs} | "
        f"Train Loss: {train_loss:.4f}, Train Acc: {train_accuracy:.4f} | "
        f"Valid Loss: {valid_loss:.4f}, Valid Acc: {valid_accuracy:.4f}", flush=True)

    # 검증 손실이 가장 낮은 모델 저장
    if valid_loss < best_valid_loss:
        best_valid_loss = valid_loss
        best_model_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1
        if wait >= patience:
            print("Early stopping"); break

# 11. 테스트 데이터 평가
model.load_state_dict(best_model_state)  # 검증 손실이 가장 낮았던 모델 복원
test_loss, test_accuracy = run_epoch(test_loader)
print(f"테스트 손실: {test_loss:.4f}")
print(f"테스트 정확도: {test_accuracy:.4f}")
print("평가한 리뷰 수:", len(test_data))

# 12. 새로운 리뷰 감성 분류 및 Attention Weight 확인
model.eval()

@torch.inference_mode()
def predict_review(text):
    tokens = tokenize(text)[-max_len:] or ["<unk>"]
    inputs = encode_review(tokens).unsqueeze(0).to(device)  # 배치 크기 1
    lengths = torch.tensor([len(tokens)], dtype=torch.long)
    logits, weights = model(inputs, lengths)
    probability = torch.sigmoid(logits).item()
    sentiment = "긍정" if probability >= 0.5 else "부정"
    print(f"리뷰: {text}\n분류: {sentiment} (긍정 확률: {probability:.4f})")

    # Attention Weight가 높은 입력 위치를 확인한다.
    values, indices = torch.topk(weights[0], min(5, len(tokens)))
    print("Attention Weight가 높은 단어:")
    for value, index in zip(values.tolist(), indices.tolist()):
        print(f"  {tokens[index]} : {value:.4f}")
    print()

predict_review("The movie was wonderful. I really enjoyed the story and the acting.")
predict_review("The movie was boring. The story was terrible and the acting was awful.")

# Attention Weight는 각 위치의 문맥 정보가 가중합에 사용되는 정도이다.
# 가중치가 높다고 해서 반드시 긍정적인 단어이거나 분류의 인과적 근거라는 의미는 아니다.

"""
빠른 실습 모드: False
훈련 / 검증 / 테스트: 22500 2500 25000
리뷰 토큰화 및 정수 인코딩 중...
단어 사전 크기: 10000
BiLSTMAttentionModel(
  (embedding): Embedding(10000, 128, padding_idx=0)
  (lstm): LSTM(128, 64, num_layers=2, batch_first=True, dropout=0.5, bidirectional=True)
  (attention): BahdanauAttention(
  ...
)
Epoch 1/10 학습 시작
  배치 50/352 학습 완료
  ...
  배치 350/352 학습 완료
Epoch 1/10 | Train Loss: 0.5020, Train Acc: 0.7418 | Valid Loss: 0.3825, Valid Acc: 0.8216
Epoch 2/10 학습 시작
    ...
  배치 300/352 학습 완료
  배치 350/352 학습 완료
Epoch 5/10 | Train Loss: 0.1244, Train Acc: 0.9592 | Valid Loss: 0.4095, Valid Acc: 0.8780
Early stopping
테스트 손실: 0.3083
테스트 정확도: 0.8720
평가한 리뷰 수: 25000
리뷰: The movie was wonderful. I really enjoyed the story and the acting.
분류: 긍정 (긍정 확률: 0.9991)
Attention Weight가 높은 단어:
  wonderful : 0.1059
  enjoyed : 0.1035
  really : 0.0992
  i : 0.0981
  was : 0.0860

리뷰: The movie was boring. The story was terrible and the acting was awful.
분류: 부정 (긍정 확률: 0.0001)
Attention Weight가 높은 단어:
  boring : 0.0854
  terrible : 0.0844
  was : 0.0827
  story : 0.0826
  the : 0.0816
"""