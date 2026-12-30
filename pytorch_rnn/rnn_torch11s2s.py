# RNN → LSTM → GRU → Seq2Seq → Attention → Transformer 순서로 진행

# 실습11) 시퀀스-투-시퀀스(Sequence-to-Sequence, Seq2Seq)
# 입력 시퀀스를 인코더가 문맥 상태(hidden state, cell state)로 압축하고,
# 디코더가 해당 문맥 상태를 이용해 출력 시퀀스를 한 토큰씩 생성한다.
# 핵심 구조: Encoder -> Context States(h, c) -> Decoder
# 예: "사랑해" -> Encoder -> 문맥 상태(h, c) -> Decoder -> "i love you"

from collections import Counter
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(42) 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('실행 장치:', device)

# 병렬 문장 데이터 : 한국어 입력 문장과 영어 출력 문장의 쌍으로 학습한다.
data = [
    ('안녕', 'hi'),
    ('잘 지내?', 'How are you?'),
    ('고마워', 'thank you'),
    ('좋은 아침', 'good morning'),
    ('사랑해', 'i love you'),
    ('잘 자', 'good night')
]

# 특수 토큰 및 토큰화 함수
PAD_TOKEN = '<pad>'  # 길이를 맞추기 위한 패딩 토큰
UNK_TOKEN = '<unk>'  # 학습 사전에 없는 단어
SOS_TOKEN = '<sos>'  # 출력 문장의 시작 토큰
EOS_TOKEN = '<eos>'  # 출력 문장의 종료 토큰

def tokenize(text):
    # 영어를 소문자로 변환하고 공백 단위로 분리한다. 물음표 등의 문장부호는 제거하지 않는다.
    return text.lower().strip().split()

# 단어 사전 클래스
class Vocabulary:
    def __init__(self, texts, special_tokens):
        counter = Counter(word for text in texts for word in tokenize(text))  # 단어별 등장 빈도 계산
        # 빈도가 높은 단어부터 등록하고 빈도가 같으면 문자 순으로 정렬한다.
        sorted_words = sorted(counter, key=lambda word: (-counter[word], word))
        words = special_tokens + [word for word in sorted_words if word not in special_tokens]  # 특수 토큰에 고정 번호 부여
        self.word_to_index = {word: i for i, word in enumerate(words)}  # 단어 → 정수 번호
        self.index_to_word = {i: word for i, word in enumerate(words)}  # 정수 번호 → 단어

    def encode(self, text):
        unk_index = self.word_to_index[UNK_TOKEN]  # 미등록 단어에 사용할 번호
        encoded = [self.word_to_index.get(word, unk_index) for word in tokenize(text)]
        return encoded or [unk_index]  # 빈 문자열이 길이 0인 시퀀스가 되지 않도록 처리

    def __len__(self):
        return len(self.word_to_index)  # 특수 토큰을 포함한 전체 어휘 크기 반환

# 입출력 문장 분리 및 단어 사전 생성
input_texts = [kor for kor, _ in data]  # 인코더의 한국어 입력 문장
output_texts = [eng for _, eng in data]  # 디코더의 영어 정답 문장
encoder_vocab = Vocabulary(input_texts, [PAD_TOKEN, UNK_TOKEN])  # 인코더에는 PAD와 UNK 토큰 필요
decoder_vocab = Vocabulary(output_texts, [PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN])  # 디코더에는 SOS와 EOS도 필요

ENC_PAD_IDX = encoder_vocab.word_to_index[PAD_TOKEN]  # 인코더 패딩 번호
DEC_PAD_IDX = decoder_vocab.word_to_index[PAD_TOKEN]  # 디코더 패딩 번호
ENC_UNK_IDX = encoder_vocab.word_to_index[UNK_TOKEN]  # 인코더 미등록 단어 번호
DEC_UNK_IDX = decoder_vocab.word_to_index[UNK_TOKEN]  # 디코더 미등록 단어 번호
SOS_IDX = decoder_vocab.word_to_index[SOS_TOKEN]  # 디코더 시작 번호
EOS_IDX = decoder_vocab.word_to_index[EOS_TOKEN]  # 디코더 종료 번호
print('인코더 단어 사전:', encoder_vocab.word_to_index)
print('디코더 단어 사전:', decoder_vocab.word_to_index)

# 정수 인코딩 및 패딩
encoder_sequences = [torch.tensor(encoder_vocab.encode(text), dtype=torch.long) for text in input_texts]
# 디코더 전체 시퀀스: <sos> + 영어 문장 + <eos>
decoder_sequences = [
    torch.tensor([SOS_IDX] + decoder_vocab.encode(text) + [EOS_IDX], dtype=torch.long) \
    for text in output_texts
]

# pack_padded_sequence에서 패딩을 제외한 실제 문장 길이를 사용하기 위해 저장한다.
encoder_lengths = torch.tensor([len(seq) for seq in encoder_sequences], dtype=torch.long)
# pad_sequence는 각 문장의 뒷부분에 PAD를 추가하여 가장 긴 문장의 길이에 맞춘다.
encoder_input_data = pad_sequence(encoder_sequences, batch_first=True, padding_value=ENC_PAD_IDX)
decoder_padded_data = pad_sequence(decoder_sequences, batch_first=True, padding_value=DEC_PAD_IDX)

# Teacher Forcing 학습 구조: 이전 시점의 모델 예측값 대신 실제 정답 토큰을 다음 입력으로 사용한다.
# 디코더 입력: <sos> how are you?,   디코더 정답: how are you? <eos>
decoder_input_data = decoder_padded_data[:, :-1]  # 마지막 토큰 제외
decoder_target_data = decoder_padded_data[:, 1:]  # 첫 번째 토큰 제외(입력보다 한 칸 뒤의 토큰이 정답)
print('인코더 입력:', encoder_input_data, '\nShape:', encoder_input_data.shape)
print('디코더 입력:', decoder_input_data, '\nShape:', decoder_input_data.shape)
print('디코더 정답:', decoder_target_data, '\nShape:', decoder_target_data.shape)

# Encoder: 입력 시퀀스 → 문맥 상태(hidden, cell)
class Encoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)  # 단어 번호를 실수 벡터로 변환
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True)  # 입력 시퀀스의 문맥 학습

    def forward(self, source, source_lengths):
        embedded = self.embedding(source)  # (batch_size, source_length, embedding_dim)

        # 패딩 위치가 LSTM의 최종 상태 계산에 영향을 주지 않도록 실제 문장 길이를 사용한다.
        packed_embedded = pack_padded_sequence(
            embedded, source_lengths.cpu(), batch_first=True, enforce_sorted=False
        )  # 길이는 CPU Tensor로 전달하며, 문장 길이순으로 미리 정렬하지 않아도 된다.

        _, (hidden, cell) = self.lstm(packed_embedded)  # 마지막 실제 단어까지 읽은 hidden, cell 상태
        return hidden, cell  # 각각 (num_layers, batch_size, hidden_size)

# Decoder: 문맥 상태 + 출력 시퀀스 → 다음 단어 분류 점수
class Decoder(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, padding_idx):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, vocab_size)  # 각 시점의 은닉 상태를 영어 단어별 logits로 변환

    def forward(self, target_input, hidden, cell):
        embedded = self.embedding(target_input)  # (batch_size, target_length, embedding_dim)
        # 처음에는 Encoder의 상태, 이후 생성 단계에서는 이전 Decoder의 상태를 초기 상태로 사용한다.
        decoder_outputs, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        logits = self.output_layer(decoder_outputs)  # (batch_size, target_length, decoder_vocab_size)
        return logits, hidden, cell  # CrossEntropyLoss를 사용하므로 Softmax는 적용하지 않는다.

# 전체 Seq2Seq 모델: Encoder와 Decoder를 하나의 학습용 모델로 연결한다.
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

    def forward(self, source, source_lengths, target_input):
        hidden, cell = self.encoder(source, source_lengths)  # Encoder: 한국어 입력 문장 → 문맥 상태
        logits, _, _ = self.decoder(target_input, hidden, cell)  # Decoder: 문맥 상태 + 이전 정답 토큰 → 다음 토큰 logits
        return logits

# 모델 및 DataLoader 생성
embedding_dim, hidden_size = 64, 64  # 임베딩 벡터 크기와 LSTM 은닉 상태 크기
encoder = Encoder(len(encoder_vocab), embedding_dim, hidden_size, ENC_PAD_IDX)
decoder = Decoder(len(decoder_vocab), embedding_dim, hidden_size, DEC_PAD_IDX)
model = Seq2Seq(encoder, decoder).to(device)
print(model)

# 입력 문장, 실제 입력 길이, 디코더 입력, 디코더 정답을 하나의 데이터셋으로 구성한다.
dataset = TensorDataset(encoder_input_data, encoder_lengths, decoder_input_data, decoder_target_data)
train_loader = DataLoader(dataset, batch_size=2, shuffle=True)  # 두 개의 문장 쌍씩 학습

criterion = nn.CrossEntropyLoss(ignore_index=DEC_PAD_IDX)  # 패딩 토큰은 실제 정답이 아니므로 손실 계산에서 제외
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)  # 작은 예제이므로 비교적 큰 학습률 사용

# 모델 학습(Teacher Forcing)
epochs = 150  # 전체 학습 데이터를 150번 반복하여 학습
for epoch in range(1, epochs + 1):
    model.train()
    total_loss, total_tokens = 0.0, 0  # 전체 토큰의 손실과 패딩을 제외한 정답 토큰 개수

    for source, source_lengths, target_input, target in train_loader:
        source, target_input, target = source.to(device), target_input.to(device), target.to(device)
        # source_lengths는 pack_padded_sequence에서 CPU Tensor를 사용하므로 그대로 둔다.
        optimizer.zero_grad(set_to_none=True) 

        logits = model(source, source_lengths, target_input)  # 모든 시점의 다음 영어 단어 예측
        # CrossEntropyLoss 계산을 위해 배치와 시점 차원을 하나로 펼친다.
        loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 기울기 폭주 완화
        optimizer.step()

        token_count = (target != DEC_PAD_IDX).sum().item()  # PAD를 제외한 실제 정답 토큰 수
        total_loss += loss.item() * token_count  # 배치 평균 손실에 정답 토큰 수를 곱하여 누적
        total_tokens += token_count

    if epoch == 1 or epoch % 25 == 0:
        print(f'Epoch {epoch:3d}/{epochs} | Loss: {total_loss / total_tokens:.6f}')

# 번역 함수(Greedy Decoding)
@torch.inference_mode()  # 자동 미분(Autograd)을 비활성화하고 추론 연산을 최적화. 번역과정에서는 기울기를 계산 X
def translate(sentence, max_length=10):
    model.eval()
    source_ids = encoder_vocab.encode(sentence)  # 한국어 문장을 정수 시퀀스로 변환
    if ENC_UNK_IDX in source_ids:  # 미등록 단어나 빈 문장은 번역하지 않는다.
        return '번역 불가: 학습하지 않은 단어가 있다.'

    source = torch.tensor([source_ids], dtype=torch.long, device=device)  # 배치 크기가 1인 입력
    source_length = torch.tensor([len(source_ids)], dtype=torch.long)  # 실제 입력 문장 길이
    hidden, cell = model.encoder(source, source_length)  # 입력 문장을 문맥 상태로 변환
    current_token = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)  # 첫 Decoder 입력은 항상 SOS
    decoded_words = []  # 생성된 영어 단어를 저장할 리스트

    for _ in range(max_length):  # EOS가 나오지 않아도 최대 생성 길이에서 종료
        logits, hidden, cell = model.decoder(current_token, hidden, cell)  # 이전 토큰과 상태로 다음 단어 예측
        scores = logits[0, -1, :].clone()  # 현재 시점의 영어 단어 후보별 분류 점수
        scores[[DEC_PAD_IDX, DEC_UNK_IDX, SOS_IDX]] = float('-inf')  # 생성하면 안 되는 특수 토큰 제외
        next_index = scores.argmax().item()  # Softmax 없이 가장 높은 분류 점수의 단어 선택

        if next_index == EOS_IDX:  # 문장 종료 토큰이 나오면 생성을 멈춘다.
            break

        decoded_words.append(decoder_vocab.index_to_word[next_index])  # 번호를 실제 영어 단어로 변환
        current_token = torch.tensor([[next_index]], dtype=torch.long, device=device)  # 생성한 토큰을 다음 입력으로 사용

    return ' '.join(decoded_words)  # 생성된 영어 단어를 하나의 문장으로 결합

print('\n[학습 문장 번역 테스트]')
for sentence in input_texts:
    print(f'{sentence} => {translate(sentence)}')

print('\n[미등록 단어 입력 테스트]')
print('반가워 =>', translate('반가워'))

# 이 실습은 작은 데이터로 Seq2Seq의 기본 동작을 이해하기 위한 예제이다.
# 학습 문장 6개를 번역한 결과는 일반적인 기계 번역 성능을 평가한 것이 아니다.
