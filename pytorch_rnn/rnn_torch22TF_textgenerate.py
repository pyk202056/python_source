# 실습) Transformer Decoder-only 기반 텍스트 생성(Text Generation)
# Transformer의 Decoder-only 구조를 이용해 다음 단어 예측하고, 자기회귀 방식으로 새로운 문장을 생성하는 언어 모델 실습

"""
Transformer 구조별 활용 비교
구분        Encoder-only            Decoder-only            Encoder-Decoder
대표 모델    BERT                   GPT                      T5
Attention   양방향 Self-Attention   Causal Self-Attention    Self-Attention + Cross-Attention
주요 목적   문장 이해                문장 생성                입력 문장을 출력 문장으로 변환
활용        감성 분석, 문서 분류     텍스트 생성, 챗봇         번역, 요약
이번실습      X                       O                       X
"""

# 실습 취지 : GPT와 같은 언어 모델이 앞의 단어를 이용해 다음 단어를 예측하는 원리를 이해한다.
# 학습 목표 : 토큰화 -> Embedding + 위치 정보 -> Masked Self-Attention -> 다음 단어 예측 -> 텍스트 생성
# 학습은 모든 시점의 다음 단어를 예측하는 Many-to-Many 방식으로 진행한다.
# 생성은 예측한 단어를 다시 입력에 추가하는 자기회귀(Autoregressive) 방식으로 진행한다.
# 작은 학습 데이터를 사용해 텍스트 생성 원리를 이해하는 교육용 예제이다.
# - Transformer 기반 언어 모델의 구조 이해
# - Causal Mask를 이용한 미래 정보 참조 방지
# - Next Token Prediction을 이용한 언어 모델 학습
# - 자기회귀 방식의 텍스트 생성 원리 이해
# - GPT 및 생성형 AI 모델의 기초 지식 습득

# 이번 실습은 GPT의 핵심 동작 원리를 단순화하여 직접 구현한 예제이다.
# 다만 16개의 문장만 학습하므로 실제 GPT처럼 다양한 문장을 이해하고 생성하는 것이 아니라, 
# 학습된 문장 패턴을 중심으로 텍스트를 생성하는 소규모 교육용 언어 모델이다.

import torch
import torch.nn as nn

torch.manual_seed(42)  # 초기 가중치 및 난수 생성 결과 고정
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cpu':
    torch.set_num_threads(2)  # 작은 모델을 CPU에서 실행할 때 과도한 스레드 사용 방지

# 1. 학습 데이터 및 단어 사전 생성
sentences = [
    'the sun rises in the morning',
    'the sun shines in the sky',
    'the moon shines at night',
    'the stars shine at night',
    'the bird flies in the sky',
    'the fish swims in the river',
    'the dog runs in the park',
    'the cat sleeps on the sofa',
    'i like to read books',
    'i like to learn python',
    'i want to learn new things',
    'i want to read a book',
    'we learn together every day',
    'we work together every day',
    'the flowers bloom in spring',
    'the leaves fall in autumn'
]

# 문장을 공백 기준으로 토큰화하고 중복 없는 단어 목록 생성
words = sorted(set(' '.join(sentences).split()))
vocab = ['<pad>', '<bos>', '<eos>'] + words  # 패딩, 문장 시작, 문장 종료 토큰 추가
word_to_id = {word: i for i, word in enumerate(vocab)}  # 단어 -> 정수 번호
id_to_word = {i: word for word, i in word_to_id.items()}  # 정수 번호 -> 단어
PAD, BOS, EOS = 0, 1, 2
vocab_size = len(vocab)  # 예측할 전체 토큰 종류 수

# 2. 입력 시퀀스와 정답 시퀀스 구성
seq_len = max(len(s.split()) for s in sentences) + 1  # BOS를 포함한 최대 입력 길이
sequences = []

for sentence in sentences:
    ids = [BOS] + [word_to_id[w] for w in sentence.split()] + [EOS]
    ids += [PAD] * (seq_len + 1 - len(ids))  # 문장 뒤에 패딩을 추가해 길이를 통일
    sequences.append(ids)

data = torch.tensor(sequences, dtype=torch.long, device=device)
# Next Token Prediction : 입력시퀀스와 정답 퀀스를 한 칸씩 이동하여 각 시점의 다음 단어 학습.
x = data[:, :-1]  # 마지막 토큰을 제외한 입력 시퀀스
y = data[:, 1:]   # 한 칸 뒤의 토큰을 각 시점의 정답으로 사용

print('x.shape :', x.shape, ', y.shape :', y.shape)
print('입력 예시 :', [id_to_word[i] for i in x[0].tolist()])
print('정답 예시 :', [id_to_word[i] for i in y[0].tolist()])

# 3. Transformer Decoder-only 언어 모델 정의
# nn.TransformerDecoderLayer는 Encoder 출력(memory)에 대한 Cross-Attention도 포함한다.
# GPT 방식은 Cross-Attention 없이 Masked Self-Attention을 사용하므로
# nn.TransformerEncoderLayer에 Causal Mask를 적용하여 Decoder-only 구조로 활용한다.
class TextGenerator(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, 32, padding_idx=PAD)  # 토큰을 32차원 벡터로 변환
        self.position = nn.Parameter(torch.zeros(1, seq_len, 32))  # 학습 가능한 위치 정보

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=32,          # 토큰의 임베딩 벡터 크기
            nhead=4,             # Attention Head 개수
            dim_feedforward=64,  # FFN의 중간층 크기
            dropout=0.1,         # 과적합 완화
            batch_first=True     # 입력 형태: (배치, 시퀀스 길이, 특성 수)
        )
        self.decoder = nn.TransformerEncoder(encoder_layer, num_layers=1)  # Mask 적용 시 Decoder-only로 동작
        self.dense = nn.Linear(32, vocab_size)  # 모든 시점에서 다음 토큰 후보별 점수 계산

    def forward(self, x):
        length = x.size(1)  # 현재 입력 시퀀스 길이
        x = self.embedding(x) + self.position[:, :length, :]  # 임베딩에 위치 정보 추가

        # Causal Mask : 미래 토큰을 참고하지 못하도록 대각선 위쪽을 True로 설정
        #               다음 단어를 예측할 때 미래에 등장할 단어를 미리 참고하지 못하도록 제한한다.
        # True는 Attention 계산에서 제외, False는 참고할 수 있는 위치이다.
        mask = torch.triu(torch.ones(length, length, dtype=torch.bool, device=x.device), diagonal=1)

        x = self.decoder(x, mask=mask)  # 자기 자신과 이전 토큰만 참고하여 문맥 벡터 생성
        # 오른쪽 패딩은 실제 토큰보다 뒤에 있으므로 Causal Mask에 의해 가려진다.
        return self.dense(x)  # (batch, sequence_length, vocab_size), Softmax는 적용하지 않음

model = TextGenerator().to(device)

# 각 시점의 다음 단어를 다항 분류하며 패딩 정답은 손실 계산에서 제외
criterion = nn.CrossEntropyLoss(ignore_index=PAD)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

# 4. 모델 학습
epochs = 120  # 학습 문장이 적으므로 전체 데이터를 한 번에 입력하여 반복 학습
for epoch in range(epochs):
    model.train()  # 학습 모드로 전환
    optimizer.zero_grad()  # 이전 기울기 초기화

    logits = model(x)  # 모든 시점의 다음 토큰 후보에 대한 점수 계산
    # CrossEntropyLoss를 위해 배치 차원과 시퀀스 차원을 하나로 합친다.
    loss = criterion(logits.reshape(-1, vocab_size), y.reshape(-1))
    loss.backward()  # 역전파
    optimizer.step()  # 모델 가중치 수정

    if (epoch + 1) % 20 == 0:
        print(f'Epoch {epoch + 1:03d}, loss: {loss.item():.4f}', flush=True)

# 5. 자기회귀(Autoregressive) 방식으로 텍스트 생성
def generate(seed_text, max_new_words=10):
    model.eval()  # 평가 모드로 전환
    words = seed_text.lower().split()  # 시작 문장을 토큰화

    if any(word not in word_to_id or word_to_id[word] < 3 for word in words):
        return '학습 사전에 있는 일반 단어를 입력해 주세요.'

    ids = [BOS] + [word_to_id[word] for word in words]  # 시작 토큰과 입력 문장을 정수 번호로 변환
    with torch.no_grad():
        for _ in range(max_new_words):
            # 최대 문맥 길이를 유지하며 가장 최근 토큰들을 사용한다.
            x_input = torch.tensor([ids[-seq_len:]], dtype=torch.long, device=device)
            logits = model(x_input)[0, -1, :].clone()  # 마지막 시점의 다음 단어 후보 점수 추출

            # 텍스트 생성 과정에서 PAD(패딩 토큰)와 BOS(문장 시작 토큰)가 다음 단어로 선택되지 않도록 해당 토큰의 예측 점수를 -∞로 설정
            logits[PAD] = logits[BOS] = float('-inf')  # PAD와 BOS는 생성하지 않음
            next_id = torch.argmax(logits).item()  # 확률이 가장 높은 단어 선택(Greedy Decoding)

            if next_id == EOS:  # 문장 종료 토큰이 예측되면 생성 중단
                break

            ids.append(next_id)  # 새 단어 번호를 다음 예측의 입력에 추가

    return ' '.join(id_to_word[i] for i in ids[1:])  # BOS를 제외하고 단어로 복원

print('\n[텍스트 생성 결과]')
for seed in ['the sun', 'i want to', 'we learn']:
    print(seed, '->', generate(seed))

# 소량의 문장을 학습하므로 학습 문장과 유사한 결과가 생성되는 것이 자연스럽다.
# 실제 GPT와 같은 일반화된 생성 능력을 확인하는 예제는 아니다.
