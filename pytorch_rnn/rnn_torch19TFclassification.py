# 실습) Transformer Encoder를 이용한 IMDB 영화 리뷰 감성 분류(Binary Classification)
"""
RNN이나 LSTM을 사용하지 않고 Transformer Encoder의 Multi-Head Self-Attention을 이용하여 영화 리뷰의 문맥과 
특징을 학습하고, 긍정·부정 감성을 분류하는 실습이다.
PyTorch의 내장 Transformer 계층을 활용하여 자연어 처리 모델의 구축, 학습, 평가 및 새로운 문장에 대한 예측 과정을 
이해하는 것이 목적이다.


기존 감성 분류 모델과의 차이
구분              RNN / LSTM          BiLSTM + Attention        Transformer Encoder
데이터 처리       순차 처리            양방향 순차 처리           토큰 간 병렬 연산
문맥 정보         은닉 상태            은닉 상태와 Attention      Multi-Head Self-Attention
위치 정보         순차 처리로 반영      순차 처리로 반영           Positional Encoding 추가
장거리 의존성     제한적               개선                       토큰 간 직접적인 관계 계산
문장 특징 추출    마지막 은닉 상태 등   Attention 가중합           Masked Mean Pooling
순환 신경망 사용  O                     O                          X
"""

# 실습 취지 : RNN/LSTM 없이 Transformer Encoder가 문장의 특징을 학습하는 원리를 이해한다.
# 학습 목표 : Embedding -> Positional Encoding -> Multi-Head Attention -> Add & Norm
#             -> Feed Forward Network -> Add & Norm -> 문장 특징 추출 -> 긍정/부정 분류
# PyTorch 내장 nn.TransformerEncoderLayer와 nn.TransformerEncoder를 사용한다.
# 실습17에서 배운 Multi-Head Attention과 Add & Norm, FFN이 내장 계층에 포함되어 있다.

# 최초 실행: pip install torch datasets

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import math
import re
import html
import copy
from collections import Counter
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from datasets import load_dataset

# 1. 실행 환경 및 주요 설정값
torch.manual_seed(42)  # 모델 초기 가중치와 PyTorch 난수 고정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU가 없으면 CPU 사용
print("실행 장치:", device)

FAST_MODE = True  # True: 일부 데이터로 빠른 실습, False: 전체 데이터로 학습
MAX_LEN = 96      # 리뷰당 최대 토큰 수(Attention 연산량을 줄이기 위해 제한)
VOCAB_SIZE = 8000  # 패딩과 미등록 토큰을 포함한 최대 어휘 수
D_MODEL = 32      # 임베딩 및 Encoder 출력 벡터의 크기
N_HEADS = 4       # Attention Head 수(Head당 32 / 4 = 8차원)
D_FF = 64         # Feed Forward Network의 중간층 크기
BATCH_SIZE = 64   # 한 번에 학습하는 리뷰 개수
EPOCHS = 5 if FAST_MODE else 10  # 최대 반복 학습 횟수
PAD, UNK = 0, 1   # 패딩 번호 0, 미등록 단어 번호 1

# 2. IMDB 데이터 불러오기 및 학습/검증/테스트 분리
data = load_dataset("stanfordnlp/imdb")  # 영어 영화 리뷰 데이터(긍정 1, 부정 0)
split = data["train"].train_test_split(test_size=0.1, seed=42, stratify_by_column="label")
train_data, val_data, test_data = split["train"], split["test"], data["test"]  # 공식 테스트는 학습에 사용하지 않음

def subset(data, size):  # 긍정/부정의 비율을 유지하면서 일부 데이터만 추출한다.
    return data.train_test_split(train_size=size, seed=42, \
                    stratify_by_column="label")["train"] if len(data) > size else data

if FAST_MODE:  # CPU 실습 시 학습 시간을 줄이기 위한 데이터 제한
    train_data, val_data, test_data = subset(train_data, 3000), subset(val_data, 500), subset(test_data, 1000)
print("학습 / 검증 / 테스트:", len(train_data), len(val_data), len(test_data), flush=True)

# 3. 토큰화, 단어 사전 생성 및 정수 인코딩
def tokenize(text):  # HTML 태그를 제거하고 영어 리뷰를 공백·문장부호 기준으로 분리한다.
    text = re.sub(r"<[^>]+>", " ", html.unescape(text).lower())  # 이스케이프 문자 복원, 소문자화, 태그 제거
    return re.findall(r"[a-z0-9']+", text)  # 영문, 숫자, 작은따옴표를 포함한 토큰 추출

train_tokens = [tokenize(text) for text in train_data["text"]]  # 학습 문장 토큰화
counter = Counter(word for words in train_tokens for word in words)  # 학습 데이터만 사용하여 단어 빈도 계산
word_index = {"<pad>": PAD, "<unk>": UNK}  # 특수 토큰에 고정된 번호 부여

for word, _ in counter.most_common(VOCAB_SIZE - 2):  # 자주 등장하는 단어부터 사전에 등록한다.
    word_index[word] = len(word_index)  # 고유한 정수 번호를 부여한다.

def encode(words):  # 단어 목록을 일정 길이의 정수 시퀀스로 변환한다.
    ids = [word_index.get(w, UNK) for w in words[-MAX_LEN:]] or [UNK]  # 긴 리뷰는 뒤쪽토큰 사용, 빈 리뷰는 UNK 처리
    return ids + [PAD] * (MAX_LEN - len(ids))  # 부족한 길이만큼 뒤에 0을 채운다(Post-Padding).

def make_loader(data, words=None, shuffle=False):  # 리뷰와 정답을 배치 단위로 전달할 DataLoader 생성
    if words is None:  # 검증·테스트 데이터는 학습 사전으로 인코딩한다.
        words = [tokenize(text) for text in data["text"]]

    x = torch.tensor([encode(w) for w in words], dtype=torch.long)  # (샘플 수, MAX_LEN)
    y = torch.tensor(data["label"], dtype=torch.float32)  # BCEWithLogitsLoss에 사용할 실수형 정답
    return DataLoader(TensorDataset(x, y), batch_size=BATCH_SIZE, shuffle=shuffle)

train_loader = make_loader(train_data, train_tokens, shuffle=True)  # 학습용 배치만 무작위로 섞는다.
val_loader = make_loader(val_data)    # 검증용 배치
test_loader = make_loader(test_data)  # 테스트용 배치

# 4. Positional Encoding : 토큰의 순서 정보를 임베딩에 추가한다.
def positional_encoding(max_len, d_model):
    pe = torch.zeros(max_len, d_model)       # 위치별 벡터를 저장할 배열. (최대 길이, 벡터 차원)
    position = torch.arange(max_len).float().unsqueeze(1)  # 각 위치 번호를 열 벡터로 변환. (MAX_LEN, 1)
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))  # 차원별 주파수
    pe[:, 0::2] = torch.sin(position * div)  # 짝수 번째 차원에 사인 함수 적용
    pe[:, 1::2] = torch.cos(position * div)  # 홀수 번째 차원에 코사인 함수 적용(D_MODEL은 짝수)
    return pe.unsqueeze(0)                   # 배치 축을 추가하여 (1, MAX_LEN, D_MODEL)로 반환

# 5. Transformer Encoder 감성 분류 모델(Many-to-One)
class SentimentTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(word_index), D_MODEL, padding_idx=PAD)  # 단어 번호를 실수 벡터로 변환
        self.register_buffer("pe", positional_encoding(MAX_LEN, D_MODEL))  # 학습하지 않는 위치 정보를 CPU/GPU 이동과 함께 관리

        # 내장 Encoder 계층: Multi-Head Self-Attention, Add & Norm, FFN으로 구성
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL,          # 각 토큰의 임베딩 벡터 크기(32)
            nhead=N_HEADS,            # Attention Head 개수(4)
            dim_feedforward=D_FF,     # FFN 중간층 크기(64)
            dropout=0.1,              # 과적합 완화를 위한 Dropout
            batch_first=True          # 입력 형태: (배치, 토큰 수, 임베딩 크기)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1, enable_nested_tensor=False)  # 교육용으로 Encoder 계층 하나를 사용
        self.dense = nn.Linear(D_MODEL, 1)  # 문장 특징을 긍정/부정 분류 점수 하나로 변환

    def forward(self, ids):
        pad_mask = ids == PAD                # True: 패딩 위치, False: 실제 단어(내장 Attention의 Mask 규칙)
        x = self.embedding(ids) * math.sqrt(D_MODEL)  # (배치, 토큰 수, D_MODEL), 임베딩 크기 조정
        x = x + self.pe[:, :ids.size(1), :]  # 각 토큰의 임베딩에 위치 정보 추가
        x = self.encoder(x, src_key_padding_mask=pad_mask)  # 패딩 Key를 제외하고 전체 토큰의 문맥 정보 계산
        
        # Masked Mean Pooling: Padding을 제외한 실제 토큰들의 문맥 벡터를 평균하여 문장 전체를 대표하는 하나의 특징 벡터 생성기법
        #                      실제 단어의 문맥 벡터만 평균하여 문장 특징 하나를 생성
        # Transformer가 출력한 여러 토큰의 문맥 벡터를 패딩 영향 없이 하나의 문장특징벡터로 통합함으로써 Many-to-One 감성분류 가능해짐.
        valid = (~pad_mask).unsqueeze(-1)    # 실제 단어 True, 패딩 False. (배치, 토큰 수, 1)
        # ~는 비트반전연산자(Bitwise NOT)로, Boolean 텐서에서는 True를 False로, False를 True로 반전시킨다.
        pooled = (x * valid).sum(dim=1) / valid.sum(dim=1)  # 패딩을 제외하고 토큰 방향으로 평균. (배치, D_MODEL)
        
        return self.dense(pooled).squeeze(1)  # (배치, 1) -> (배치,), BCEWithLogitsLoss를 사용하므로 Sigmoid 없음


model = SentimentTransformer().to(device)  # 모델 생성 후 실행 장치로 이동
criterion = nn.BCEWithLogitsLoss()         # Sigmoid와 이진 교차 엔트로피를 함께 처리
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  # 모든 학습 가능한 가중치 갱신

# 6. 모델 학습 및 평가
def run_epoch(loader, training=False):
    model.train(training)  # True이면 학습 모드, False이면 평가 모드
    total_loss, correct, total = 0.0, 0, 0  # 손실, 정답 개수, 전체 샘플 수 누적

    with torch.set_grad_enabled(training):  # 검증·테스트에서는 기울기를 계산하지 않는다.
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)  # 입력과 정답을 실행 장치로 이동
            if training:
                optimizer.zero_grad()

            logits = model(x_batch)  # 각 리뷰의 감성 분류 점수(Logit) 계산
            loss = criterion(logits, y_batch)  # 예측 점수와 실제 정답의 손실 계산
            if training:
                loss.backward()
                optimizer.step()

            predicted = (torch.sigmoid(logits.detach()) >= 0.5).float()  # 긍정 확률 0.5 이상이면 1
            total_loss += loss.item() * len(y_batch)  # 배치 손실을 샘플 수로 가중하여 누적
            correct += (predicted == y_batch).sum().item()  # 올바르게 분류한 리뷰 수
            total += len(y_batch)               # 평가에 사용된 전체 리뷰 수
    return total_loss / total, correct / total  # 평균 손실과 정확도

best_loss, best_state = float("inf"), None  # 검증 손실이 가장 낮은 모델을 보관
for epoch in range(1, EPOCHS + 1):
    print(f"Epoch {epoch}/{EPOCHS} 학습 중...", flush=True)
    train_loss, train_acc = run_epoch(train_loader, training=True)  # 모델 학습
    val_loss, val_acc = run_epoch(val_loader)  # 검증 데이터로 성능 확인

    if val_loss < best_loss:  # 검증 손실이 개선되면 해당 모델을 보관한다.
        best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
    
    print(f"loss: {train_loss:.4f}, acc: {train_acc:.4f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}", flush=True)

model.load_state_dict(best_state)  # 검증 손실이 가장 낮았던 모델 복원
test_loss, test_acc = run_epoch(test_loader)  # 학습에 사용하지 않은 테스트 데이터 평가
print(f"테스트 손실: {test_loss:.4f}, 정확도: {test_acc:.4f} (리뷰 {len(test_data)}개)")

# 7. 새로운 리뷰의 감성 분류
model.eval()  # Dropout 비활성화
with torch.inference_mode():  # 예측에서는 기울기 계산이 필요하지 않다.
    for text in ["This movie was wonderful. I loved the acting.", \
                "The movie was boring and the story was terrible."]:
        x = torch.tensor([encode(tokenize(text))], dtype=torch.long, device=device)  # 학습과 동일한 전처리 적용
        prob = torch.sigmoid(model(x)).item()  # 긍정 확률로 변환
        label = "긍정" if prob >= 0.5 else "부정"  # 임계값 0.5로 이진 분류
        print(f"{text} -> {label} (긍정 확률: {prob:.4f})")

# FAST_MODE에서는 테스트 데이터 일부만 평가하므로 전체 IMDB 평가와 같은 의미가 아니다.
# 짧은 학습과 어휘·문장 길이 제한으로 인해 새로운 문장을 틀리게 분류할 수 있다.
