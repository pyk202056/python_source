# 실습11) Seq2Seq(LSTM)를 이용한 한영 기계 번역 - 실무형
# 한국어 입력 문장을 Encoder가 문맥 상태(hidden, cell)로 압축하고,
# Decoder가 해당 문맥 상태를 이용하여 영어 문장을 한 토큰씩 생성한다.
# Attention을 적용하기 전의 기본 Seq2Seq 구조이다.
# 최초 실행 전(Seq2Seq 번역 모델에서 텍스트 토큰화와 번역 성능 평가를 위해 사용)

# pip install sentencepiece sacrebleu datasets
# SentencePiece : 구글에서 개발한 자연어 처리용 서브워드(Subword) 토큰화 라이브러리

import random
import unicodedata
from pathlib import Path
from datasets import load_dataset
import sentencepiece as spm  # BPE, Unigram 기반 서브워드(Subword) 토큰화 및 단어 사전 생성
from sacrebleu.metrics import BLEU  # 기계 번역 모델의 성능을 BLEU 점수로 평가
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence, pack_padded_sequence
from torch.utils.data import DataLoader

# 1. 재현성 및 실행 장치 설정
random.seed(42)
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('실행 장치:', device, flush=True)

BATCH_SIZE = 64
EMBED_DIM, HIDDEN_SIZE = 128, 256  # 임베딩 벡터 크기와 LSTM 은닉 상태 크기
EPOCHS, PATIENCE = 40, 5           # 최대 학습 횟수와 조기 종료 기준
PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3  # 특수 토큰들의 고정 번호
TRAIN_MODEL = True       # False로 설정하면 저장된 모델을 불러와 번역과 평가만 실행
checkpoint = Path('seq2seq_ko_en_hf.pt')

# 2. 한영 병렬 문장 데이터 다운로드
# 출처: https://huggingface.co/datasets/sentence-transformers/parallel-sentences-tatoeba
# 기존 ManyThings 서버 대신 Hugging Face의 Tatoeba 한영 데이터를 사용한다.
path = Path(__file__).resolve().parent / 'ko_en_tatoeba.parquet'

if path.exists():
    # 직접 내려받은 Parquet 파일이 있으면 인터넷 연결 없이 읽는다.
    raw_data = load_dataset('parquet', data_files=str(path), split='train')
else:
    # 영어-한국어(en-ko) 데이터만 다운로드하며, 이후에는 자동으로 캐시를 사용한다.
    print('한영 병렬 문장 다운로드 중...', flush=True)
    raw_data = load_dataset('sentence-transformers/parallel-sentences-tatoeba', 'en-ko', split='train')

print('원본 문장 쌍 개수:', len(raw_data))
print('데이터 예시:', raw_data[0])

def normalize(text):
    # 유니코드 표현을 통일하고 소문자로 변환한 후 불필요한 공백 제거
    # NFKC는 호환 문자까지 표준적인 유니코드 표현으로 변환하고 결합하는 정규화 방식이다.
    return ' '.join(unicodedata.normalize('NFKC', text).lower().split())

data = {}  # 동일한 한국어 문장이 학습/검증/테스트에 중복되는 것을 방지

for row in raw_data:
    # english는 영어 문장, non_english는 한국어 문장이다.
    # isinstance('hello', str) : True,  isinstance(123, str) : False
    if not isinstance(row['english'], str) or not isinstance(row['non_english'], str):
        continue

    eng, kor = normalize(row['english']), normalize(row['non_english'])
    # 기본 Seq2Seq 실습이므로 지나치게 긴 문장은 제외한다.
    if 0 < len(kor) <= 100 and 0 < len(eng) <= 160:
        data.setdefault(kor, eng)  # 동일한 한국어 문장은 대표 번역 1개만 사용

pairs = list(data.items())  # (한국어 문장, 영어 문장) 형태의 리스트
random.shuffle(pairs)  # 순서대로 정렬된 원본 데이터를 무작위로 섞는다.
if len(pairs) < 20:
    raise ValueError('학습 및 평가에 필요한 문장 수가 부족하다.')

# 3. 학습/검증/테스트 데이터 분리(80%, 10%, 10%)
n_train = int(len(pairs) * 0.8)
n_val = int(len(pairs) * 0.1)
train_data = pairs[:n_train]
val_data = pairs[n_train:n_train + n_val]
test_data = pairs[n_train + n_val:]
print('학습 / 검증 / 테스트:', len(train_data), len(val_data), len(test_data), flush=True)

# 4. SentencePiece를 이용한 서브워드 토큰화
# 단어를 더 작은 단위로 분리하여 사전에 없는 단어도 구성 요소로 표현할 수 있게 한다.
# 검증 및 테스트 데이터는 단어 사전 생성에 참여하지 않는다.
def make_tokenizer(texts, prefix):
    if TRAIN_MODEL:
        spm.SentencePieceTrainer.train(  # SentencePiece 토크나이저 학습
            sentence_iterator=iter(texts),  # 학습할 문장들을 반복자(iterator) 형태로 전달
            model_prefix=prefix,         # 생성할 모델 파일(.model, .vocab)의 이름 접두사
            model_type='bpe',            # BPE(Byte Pair Encoding) 기반 서브워드 토큰화 사용
            vocab_size=2000,             # 목표 어휘 사전 크기: 특수 토큰을 포함한 2000개
            hard_vocab_limit=False,      # 어휘 수가 목표 크기보다 작아도 모델 학습 허용
            character_coverage=0.9995,   # 전체 문자 등장 빈도의 99.95%를 어휘 구성에 포함하도록 설정
            pad_id=PAD_IDX,              # 패딩(Padding) 토큰의 정수 번호 지정
            unk_id=UNK_IDX,              # 미등록(Unknown) 토큰의 정수 번호 지정
            bos_id=SOS_IDX,              # 문장 시작(Beginning of Sentence) 토큰 번호 지정
            eos_id=EOS_IDX,              # 문장 종료(End of Sentence) 토큰 번호 지정
            num_threads=4,               # 토크나이저 학습에 사용할 CPU 스레드 수
            shuffle_input_sentence=False, # 입력 문장 순서를 무작위로 섞지 않음
            minloglevel=2                # INFO, WARNING 로그는 숨기고 ERROR 이상만 출력
        )
    return spm.SentencePieceProcessor(model_file=prefix + '.model')

encoder_vocab = make_tokenizer([kor for kor, _ in train_data], 'seq2seq_ko_hf')
decoder_vocab = make_tokenizer([eng for _, eng in train_data], 'seq2seq_en_hf')
print('한국어 / 영어 어휘 수:', encoder_vocab.get_piece_size(), decoder_vocab.get_piece_size())
print('한국어 토큰화 예:', encoder_vocab.encode(train_data[0][0], out_type=str))

# 5. 배치별 정수 인코딩 및 패딩
# collate_fn: 길이가 서로 다른 문장들을 배치 단위로 묶을 때 호출하는 함수
def collate_fn(batch):
    source, target = [], []

    for kor, eng in batch:
        source.append(torch.tensor(encoder_vocab.encode(kor) + [EOS_IDX], dtype=torch.long))
        # 디코더 전체 시퀀스: <sos> + 영어 문장 + <eos>
        target.append(torch.tensor([SOS_IDX] + decoder_vocab.encode(eng) + [EOS_IDX], dtype=torch.long))

    source_lengths = torch.tensor([len(seq) for seq in source], dtype=torch.long)
    # 현재 배치에서 가장 긴 문장에 맞춰 뒷부분에 PAD를 추가한다.
    source = pad_sequence(source, batch_first=True, padding_value=PAD_IDX)
    target = pad_sequence(target, batch_first=True, padding_value=PAD_IDX)

    # Teacher Forcing: 이전 정답 토큰을 다음 시점의 입력으로 사용한다.
    # 디코더 입력: <sos> i love you / 정답: i love you <eos> (개념상 예시)
    return source, source_lengths, target[:, :-1], target[:, 1:]

train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# 6. Encoder: 입력 시퀀스 → 문맥 상태(hidden, cell)
class Encoder(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(EMBED_DIM, HIDDEN_SIZE, batch_first=True)

    def forward(self, source, source_lengths):
        embedded = self.embedding(source)  # (batch_size, source_length, EMBED_DIM)

        # 패딩을 제외한 실제 문장 길이까지만 LSTM이 처리하도록 설정한다.
        packed = pack_padded_sequence(embedded, source_lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, cell) = self.lstm(packed)
        return hidden, cell  # 각각 (1, batch_size, HIDDEN_SIZE)

# 7. Decoder: 문맥 상태 + 출력 시퀀스 → 다음 토큰 분류 점수
class Decoder(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD_IDX)
        self.lstm = nn.LSTM(EMBED_DIM, HIDDEN_SIZE, batch_first=True)
        self.dropout = nn.Dropout(0.2)  # 과적합 완화
        self.output_layer = nn.Linear(HIDDEN_SIZE, vocab_size)

    def forward(self, target_input, hidden, cell):
        embedded = self.embedding(target_input)
        # 초기 상태로 Encoder의 상태 또는 이전 Decoder의 상태를 전달받는다.
        output, (hidden, cell) = self.lstm(embedded, (hidden, cell))
        logits = self.output_layer(self.dropout(output))  # (batch_size, target_length, 영어 어휘 수)
        return logits, hidden, cell  # CrossEntropyLoss 사용 시 Softmax는 적용하지 않는다.

# 8. 전체 Seq2Seq 모델: Encoder와 Decoder를 연결한다.
class Seq2Seq(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder(encoder_vocab.get_piece_size())
        self.decoder = Decoder(decoder_vocab.get_piece_size())

    def forward(self, source, source_lengths, target_input):
        hidden, cell = self.encoder(source, source_lengths)  # 한국어 문장을 문맥 상태로 변환
        logits, _, _ = self.decoder(target_input, hidden, cell)  # 모든 시점의 다음 영어 토큰 예측
        return logits

model = Seq2Seq().to(device)
criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)  # 패딩 토큰은 손실 계산에서 제외
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

# 9. 한 에포크의 학습 또는 검증
def run_epoch(loader, training=False):
    model.train(training)  # True: 학습 모드, False: 평가 모드
    total_loss, total_tokens = 0.0, 0

    with torch.set_grad_enabled(training):  # 검증할 때는 기울기를 계산하지 않는다.
        for source, source_lengths, target_input, target in loader:
            source, target_input, target = source.to(device), target_input.to(device), target.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(source, source_lengths, target_input)
            # 배치와 시점 차원을 합쳐 모든 실제 정답 토큰에 대한 분류 손실 계산
            loss = criterion(logits.reshape(-1, logits.size(-1)), target.reshape(-1))

            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 기울기 폭주 방지
                optimizer.step()

            count = (target != PAD_IDX).sum().item()  # 실제 정답 토큰의 개수
            total_loss += loss.item() * count  # 배치 평균 손실을 토큰 수만큼 누적
            total_tokens += count

    return total_loss / total_tokens  # 전체 실제 토큰의 평균 손실

# 10. 모델 학습 및 검증 손실 기반 조기 종료
if TRAIN_MODEL:
    best_loss, wait = float('inf'), 0

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(train_loader, training=True)
        val_loss = run_epoch(val_loader)
        scheduler.step(val_loss)  # 검증 손실이 개선되지 않으면 학습률을 감소시킨다.
        print(f'Epoch {epoch:02d}/{EPOCHS} - loss: {train_loss:.4f}, val_loss: {val_loss:.4f}', flush=True)

        if val_loss < best_loss:
            best_loss, wait = val_loss, 0
            torch.save(model.state_dict(), checkpoint)  # 검증 손실이 가장 낮았던 가중치 저장
        else:
            wait += 1
            if wait >= PATIENCE:
                print('Early stopping')
                break

# 검증 손실이 가장 낮았던 가중치를 복원한다.
# 재사용할 때는 .pt 파일과 한국어/영어 .model 파일이 모두 필요하다.
model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
model.eval()

# 11. 번역 함수(Greedy Decoding)
@torch.inference_mode()
def translate(sentence, max_length=100):
    sentence = normalize(sentence)
    if not sentence:
        return ''

    source_ids = encoder_vocab.encode(sentence) + [EOS_IDX]
    source = torch.tensor([source_ids], dtype=torch.long, device=device)
    source_length = torch.tensor([len(source_ids)], dtype=torch.long)
    hidden, cell = model.encoder(source, source_length)

    current_token = torch.tensor([[SOS_IDX]], dtype=torch.long, device=device)
    decoded_ids = []

    for _ in range(max_length):  # EOS가 나오지 않아도 최대 생성 길이에서 종료
        logits, hidden, cell = model.decoder(current_token, hidden, cell)
        scores = logits[0, -1].clone()  # 현재 시점의 영어 토큰별 점수
        scores[[PAD_IDX, SOS_IDX]] = float('-inf')  # 출력할 수 없는 특수 토큰 제외
        next_idx = scores.argmax().item()

        if next_idx == EOS_IDX:
            break

        decoded_ids.append(next_idx)
        # 추론에서는 정답 대신 직접 생성한 토큰을 다음 시점의 입력으로 사용한다.
        current_token = torch.tensor([[next_idx]], dtype=torch.long, device=device)

    return decoder_vocab.decode(decoded_ids)  # 서브워드 토큰을 자연스러운 문자열로 결합

print('\n[테스트 데이터 번역 결과]')
predictions, references = [], []

for i, (kor, eng) in enumerate(test_data):
    prediction = translate(kor)  # 학습하지 않은 문장으로 자기회귀 방식의 실제 번역 수행
    predictions.append(prediction)
    references.append(eng)
    if i < 5:  # 일부 결과를 직접 비교한다.
        print(f'입력: {kor}\n실제: {eng}\n번역: {prediction}\n')

# BLEU: 생성된 번역과 실제 번역의 표현이 얼마나 겹치는지 수치화한 지표(0~100)
print('테스트 BLEU:', BLEU().corpus_score(predictions, [references]).score)

print('\n[새로운 문장 번역]')
for sentence in ['오늘 날씨가 좋네요.', '나는 커피를 마시고 싶어요.', '내일 학교에 갈 거예요.']:
    print(f'{sentence} → {translate(sentence)}')

# 소규모 말뭉치와 기본 Seq2Seq의 한계로 실제 번역 품질은 낮을 수 있다.
# 다음 실습에서는 Attention을 적용하여 입력의 각 시점 정보를 활용한다.
