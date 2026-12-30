# 실습10) 네이버 쇼핑 리뷰 분류(GRU, Many-to-One 방식)
# 형태소 분석, 불용어 제거, 정수 인코딩을 거쳐 리뷰를 긍정(1) 또는 부정(0)으로 분류한다.

# pip install tqdm       <== 형태소 분석 진행률 표시
# pip install kiwipiepy  <== 형태소 분석기
# Kiwi 형태소 분석기는 Java가 필요하지 않으며 여러 리뷰를 병렬로 처리할 수 있다.

import re
import hashlib  # 문자열, 파일 등의 데이터를 일정한 길이의 해시값(Hash Value)으로 변환
from importlib.metadata import version   # 설치된 라이브러리의 버전 정보 조회
from pathlib import Path
from urllib.request import urlretrieve
from collections import Counter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from kiwipiepy import Kiwi
from tqdm import tqdm

torch.manual_seed(42)  # 모델의 초기 가중치와 난수 생성 결과 고정

# 1. 네이버 쇼핑 리뷰 데이터 다운로드 및 로드
url = 'https://raw.githubusercontent.com/bab2min/corpus/master/sentiment/naver_shopping.txt'
path = Path('ratings_total.txt')
if not path.exists():  # 데이터 파일이 없을 때만 다운로드
    urlretrieve(url, path)

total_data = pd.read_table(path, names=['ratings', 'reviews'])
print('전체 리뷰 개수:', len(total_data))
print(total_data.head())

# 2. 평점을 기준으로 긍정/부정 label 생성 및 리뷰 정제
total_data = total_data.dropna().copy()  # 평점이나 리뷰가 없는 데이터 제거
total_data = total_data[total_data['ratings'].isin([1, 2, 4, 5])].copy()  # 중립적인 3점은 이진 분류에서 제외
total_data['label'] = (total_data['ratings'] > 3).astype(int)  # 4, 5점은 긍정(1), 1, 2점은 부정(0)

def clean_review(text):
    text = re.sub(r'[^ㄱ-ㅎㅏ-ㅣ가-힣 ]', ' ', str(text))  # 한글과 공백만 남기되 제거할 문자는 공백으로 대체
    return re.sub(r'\s+', ' ', text).strip()  # 여러 공백을 하나로 변경하고 앞뒤 공백 제거

total_data['reviews'] = total_data['reviews'].apply(clean_review)  # 동일한 정제 규칙을 전체 리뷰에 적용
total_data = total_data[total_data['reviews'] != ''].copy()  # 정제 후 빈 문자열 제거

# 동일한 정제 리뷰의 긍정/부정 라벨이 서로 충돌하는 데이터는 제외한다.
consistent = total_data.groupby('reviews')['label'].transform('nunique') == 1
total_data = total_data[consistent].drop_duplicates(subset=['reviews']).reset_index(drop=True)
print('전처리 및 중복 제거 후 리뷰 개수:', len(total_data))

# 3. Kiwi 형태소 분석기 생성 및 불용어 제거
kiwi = Kiwi(num_workers=4)  # 형태소 분석에 사용할 작업 스레드 수
# Kiwi 동작 테스트
print(kiwi.tokenize('와 이런 것도 상품이라고 차라리 내가 만드는 게 나을 뻔'))

# 불용어 목록: 감성 판단에 중요한 안, 못, 않다, 너무, 별로 등은 제거하지 않는다.
stopwords = {'도', '는', '다', '의', '가', '이', '은', '에', '고', '을', '를', '인',
            '과', '와', '들', '임', '게', '것'}

def filter_tokens(tokens):
    words = []
    for token in tokens:
        word = token.form  # 형태소의 문자열 추출
        tag = token.tag.split('-')[0]  # 불규칙 용언 등의 세부 태그 제외
        if tag in {'VV', 'VA', 'VX'}:  # 동사, 형용사, 보조 용언을 기본형으로 표현
            word += '다'
        if word and word not in stopwords:
            words.append(word)  # 불용어 제거
    return words

def tokenize_and_remove_stopwords(text):
    tokens = kiwi.tokenize(text)  # 문장을 형태소 단위로 분리
    return filter_tokens(tokens)  # 학습 데이터와 새 리뷰에 동일한 규칙 적용

# 형태소 분석은 단어 사전을 학습하는 작업이 아니므로 분리 전에 한 번만 수행한다.
TOKENIZED_PATH = Path('shopping_tokenized_kiwi.pkl')  # 형태소 분석 결과 저장 파일

# 원본 정제 데이터, 불용어 또는 Kiwi 버전이 달라지면 다시 형태소 분석한다.
# 기존에 저장한 형태소 분석 결과를 다시 사용해도 되는지 판단하기 위한 캐시(Cache) 검증 코드
# 원본 데이터, 불용어 목록, Kiwi 버전이 동일한 경우에만 저장된 형태소 분석 결과를 재사용한다.
# pd.util.hash_pandas_object(data, index=False) : 각 행의 데이터를 고유한 해시값으로 변환한다.
# 예) 상품이 좋아요	1(label)	182456234(해시값)
# index=False : DataFrame의 인덱스는 해시값 계산에서 제외(리뷰 내용이나 레이블이 변경되면 해시값도 달라질 수 있다)
# hash_values.tobytes() : NumPy 배열을 바이트(bytes) 데이터로 변환한다. 이후 SHA-256 해시 계산에 사용하기 위함
data_hash = pd.util.hash_pandas_object(total_data[['reviews', 'label']], index=False).to_numpy().tobytes()

# version('kiwipiepy') : 현재 설치된 Kiwi 라이브러리의 버전을 반환 -  예 '0.22.1'
# 집합(set)은 순서가 보장되지 않기 때문에 정렬하여 항상 일정한 순서로 비교한다.
# 'kiwi_v1' : 사용자가 직접 지정한 전처리 규칙의 버전 이름이다.
# config_string = repr(config):튜플을 문자열로 변환, cache_config = config_string.encode('utf-8'):문자열을 바이트로 변환
cache_config = repr((version('kiwipiepy'), sorted(stopwords), 'kiwi_v1')).encode('utf-8')
cache_key = hashlib.sha256(data_hash + cache_config).hexdigest()  # 최종 캐시 식별값 생성
# 원본 데이터 정보와 형태소 분석 설정 정보를 합쳐 하나의 SHA-256 해시값을 생성한다.

# 이 코드는 단순히 저장 파일의 존재 여부만 확인하는 것이 아니라, 저장된 분석 결과가 
# 현재 데이터와 설정에 적합한지를 확인하여 불필요한 형태소 분석을 방지하는 캐싱 기법이다.

cached_data = pd.read_pickle(TOKENIZED_PATH) if TOKENIZED_PATH.exists() else None  # 자신이 생성한 파일만 불러온다.

if cached_data is not None and cached_data.attrs.get('cache_key') == cache_key:
    total_data = cached_data
    print('저장된 형태소 분석 데이터 불러오기 완료:', TOKENIZED_PATH)
else:
    print('Kiwi 형태소 분석 시작')   # 형태소 분석 다시 수행

    # 전체 리뷰를 한 번에 전달하여 여러 스레드에서 병렬로 형태소 분석한다.
    tokenized = kiwi.tokenize(total_data['reviews'].tolist())
    total_data['tokenized'] = [
        filter_tokens(tokens) for tokens in tqdm(tokenized, total=len(total_data), desc='Kiwi Tokenizing')
    ]
    total_data = total_data[total_data['tokenized'].map(len) > 0].copy()  # 토큰화 후 단어가 없는 리뷰 제외

    total_data.attrs['cache_key'] = cache_key  # 다음 실행 때 동일한 전처리 데이터인지 확인
    total_data.to_pickle(TOKENIZED_PATH)  # 형태소 분석 결과를 파일로 저장
    print('형태소 분석 및 파일 저장 완료:', TOKENIZED_PATH)

print('형태소 분석 후 리뷰 개수:', len(total_data))


# 4. 훈련, 검증, 테스트 데이터 분리
# 긍정과 부정의 비율을 유지하면서 전체의 25%를 테스트 데이터로 분리한다.
train_data, test_data = train_test_split(
    total_data, test_size=0.25, random_state=42, stratify=total_data['label']
)
# 나머지 75% 중 20%를 검증 데이터로 분리한다(전체 기준 학습 60%, 검증 15%, 테스트 25%).
train_data, val_data = train_test_split(
    train_data, test_size=0.2, random_state=42, stratify=train_data['label']
)
print('학습/검증/테스트 리뷰 개수:', len(train_data), len(val_data), len(test_data))
print(train_data[['reviews', 'tokenized', 'label']].head())

# 5. 긍정/부정 리뷰 단어 빈도 및 길이 분포 확인
for label, name in [(0, '부정'), (1, '긍정')]:
    reviews = train_data.loc[train_data['label'] == label, 'tokenized']  # 해당 감성의 실제 학습 데이터 추출
    word_count = Counter(word for tokens in reviews for word in tokens)  # 형태소별 등장 빈도 계산
    print(f'{name} 리뷰 빈도 상위 20개:', word_count.most_common(20))
    print(f'{name} 리뷰 평균 길이:', reviews.map(len).mean())

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
train_data['label'].value_counts().sort_index().plot(kind='bar', ax=axes[0])
axes[0].set_title('Label Distribution')
# 부정 리뷰와 긍정 리뷰의 형태소 개수 분포를 각각 히스토그램으로 시각화
# 첫 번째 axes[1] 0	Negative   두 번째 axes[2]  1  Positive
# 즉, 첫 번째 반복에서는 부정 리뷰를, 두 번째 반복에서는 긍정 리뷰를 처리한다.
for ax, label, name in [(axes[1], 0, 'Negative'), (axes[2], 1, 'Positive')]:
    # 각 리뷰에 포함된 형태소 개수 계산 .map(len)
    # 예) tokenized       label  map(len)
    #    ['상품', '좋다']    1      2
    ax.hist(train_data.loc[train_data['label'] == label, 'tokenized'].map(len), bins=50)
    ax.set_title(name + ' Reviews')
    ax.set_xlabel('Length')

plt.tight_layout()
plt.show()

# 6. 희귀 단어 분석 및 Tokenizer 학습
# PyTorch에서 사용할 단어 번호 사전을 직접 정의한다.
PAD, OOV = 0, 1  # 패딩 번호 0, 미등록 단어 번호 1

class Tokenizer:
    def __init__(self, min_freq=2):
        self.min_freq = min_freq  # 단어 사전에 등록할 최소 등장 횟수
        self.word_counts = Counter()
        self.word_index = {}

    def fit_on_texts(self, texts):
        self.word_counts = Counter(word for tokens in texts for word in tokens)  # 모든 형태소의 등장 빈도 계산
        words = [word for word, count in self.word_counts.most_common() if count >= self.min_freq]
        self.word_index = {word: i + 2 for i, word in enumerate(words)}  # PAD와 OOV를 제외한 2번부터 번호 부여

    def texts_to_sequences(self, texts):
        # 희귀 단어 및 학습하지 않은 단어는 삭제하지 않고 OOV 번호로 처리한다.
        return [[self.word_index.get(word, OOV) for word in tokens] or [OOV] for tokens in texts]

threshold = 2  # 두 번 이상 등장한 단어만 사전에 등록
tokenizer = Tokenizer(min_freq=threshold)
tokenizer.fit_on_texts(train_data['tokenized'])  # 실제 학습 데이터만 사용하여 사전 생성(데이터 누수 방지)

rare_counts = [count for count in tokenizer.word_counts.values() if count < threshold]
total_cnt = len(tokenizer.word_counts)  # 희귀 단어를 제외하기 전 고유 단어 개수
total_freq = sum(tokenizer.word_counts.values())  # 전체 단어 등장 횟수
vocab_size = len(tokenizer.word_index) + 2  # 실제 등록 단어 개수 + PAD + OOV
print('단어 집합 크기:', total_cnt)
print('희귀 단어 수:', len(rare_counts), '희귀 단어 비율:', len(rare_counts) / total_cnt * 100)
print('희귀 단어 등장 빈도 비율:', sum(rare_counts) / total_freq * 100)
print('최종 단어 집합 크기:', vocab_size)

# 7. 정수 인코딩, 패딩 및 DataLoader 구성
max_len = 80  # 최대 80개의 형태소를 하나의 입력 시퀀스로 사용
lengths = train_data['tokenized'].map(len)  # 학습 리뷰의 형태소 개수
print('리뷰 최대 길이:', lengths.max(), '평균 길이:', lengths.mean())
print(f'길이가 {max_len} 이하인 리뷰 비율: {(lengths <= max_len).mean() * 100:.2f}%')

# 문장이 길면 뒤쪽을 자르고, 짧으면 뒷부분에 0을 채운다(Post-Padding).
def pad_sequences(sequences, maxlen):
    result = np.zeros((len(sequences), maxlen), dtype=np.int64)
    for i, sequence in enumerate(sequences):
        sequence = sequence[:maxlen]  # 최대 길이보다 긴 문장은 앞쪽 80개 형태소만 사용
        result[i, :len(sequence)] = sequence  # 실제 단어를 앞에 채우고 나머지는 PAD로 유지

    return result

def make_loader(data, shuffle):
    sequences = tokenizer.texts_to_sequences(data['tokenized'])  # 형태소를 정수 번호 시퀀스로 변환
    x = torch.tensor(pad_sequences(sequences, max_len), dtype=torch.long)  # Embedding 입력은 정수형
    y = torch.tensor(data['label'].to_numpy(), dtype=torch.float32)  # 이진 분류의 정답은 실수형
    return DataLoader(TensorDataset(x, y), batch_size=64, shuffle=shuffle)

train_loader = make_loader(train_data, True)  # 매 Epoch마다 학습 데이터의 샘플 순서 변경
validation_loader = make_loader(val_data, False)  # 검증 데이터 순서는 유지
test_loader = make_loader(test_data, False)  # 테스트 데이터 순서는 유지

# 8. GRU 감성 분류 모델 생성(Many-to-One 방식)
embedding_dim = 100
hidden_units = 128

class SentimentGRUModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 정수 형태의 단어 번호를 100차원 벡터로 변환한다.
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.gru = nn.GRU(input_size=embedding_dim, hidden_size=hidden_units, batch_first=True)
        self.output = nn.Linear(hidden_units, 1)  # 긍정 여부를 나타내는 하나의 점수를 출력한다.

    def forward(self, x):
        lengths = (x != PAD).sum(dim=1)  # 패딩을 제외한 각 문장의 실제 형태소 개수
        x = self.embedding(x)  # (batch_size, max_len, embedding_dim)
        gru_output, hidden = self.gru(x)  # (batch_size, max_len, hidden_units)
        rows = torch.arange(x.size(0), device=x.device)  # 배치 안에서 각 문장의 위치 번호
        x = gru_output[rows, lengths - 1]  # 패딩 이전 마지막 실제 형태소의 은닉 상태 추출
        logits = self.output(x)  # (batch_size, 1)

        return logits.squeeze(1)  # (batch_size,): BCEWithLogitsLoss 사용하므로 Sigmoid 적용 X

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('사용 장치:', device)
model = SentimentGRUModel().to(device)
print(model)

# BCEWithLogitsLoss는 Sigmoid와 이진 교차 엔트로피를 함께 처리한다.
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.RMSprop(model.parameters(), lr=0.001)  # 초기 학습률과 가중치 수정 방법 설정

# 9. 학습 및 평가 공통 함수
def run_epoch(model, loader, training=False):
    model.train(training)  # 학습 모드 또는 평가 모드로 전환
    total_loss, correct_count, total_count = 0.0, 0, 0  # 전체 손실, 맞힌 리뷰 수, 전체 리뷰 수
    predictions = []  # 분류 결과를 저장할 리스트

    with torch.set_grad_enabled(training):  # 학습할 때만 기울기를 계산한다.
        for x_batch, y_batch in loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)  # 입력과 정답을 연산 장치로 이동
            if training:
                optimizer.zero_grad(set_to_none=True)  # 이전에 계산된 기울기를 초기화한다.

            logits = model(x_batch)  # 긍정 리뷰 여부에 대한 logits를 예측한다.
            loss = criterion(logits, y_batch)  # 손실값을 계산한다.

            if training:
                loss.backward()  # 역전파를 수행한다.
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)  # 기울기 폭주 완화
                optimizer.step()  # 모델의 가중치를 수정한다.

            total_loss += loss.item() * len(x_batch)  # 평균 손실에 배치 크기를 곱하여 누적
            predicted = (logits.detach() >= 0).long()  # Sigmoid 출력이 0.5 이상이면 긍정(1)
            correct_count += (predicted == y_batch).sum().item()
            total_count += len(y_batch)
            if not training:
                predictions.extend(predicted.cpu().tolist())  # 평가할 때만 분류 결과 저장

    return total_loss / total_count, correct_count / total_count, predictions

# 10. 모델 학습 및 EarlyStopping, ModelCheckpoint 설정
epochs = 15
patience = 4  # 검증 손실이 4회 연속 개선되지 않으면 학습 종료
best_val_loss, early_stop_count = float('inf'), 0
best_saved = False  # 이번 학습에서 최적 모델이 저장되었는지 확인
checkpoint_path = 'best_shopping_gru_kiwi_model.pt'  # Okt 모델 파일과 구분
history = {'loss': [], 'accuracy': [], 'val_loss': [], 'val_accuracy': []}

for epoch in range(epochs):
    train_loss, train_accuracy, _ = run_epoch(model, train_loader, training=True)
    val_loss, val_accuracy, _ = run_epoch(model, validation_loader)  # 가중치 수정 없이 검증 성능 확인
    history['loss'].append(train_loss)
    history['accuracy'].append(train_accuracy)
    history['val_loss'].append(val_loss)
    history['val_accuracy'].append(val_accuracy)

    print(f'Epoch {epoch + 1}/{epochs} - loss: {train_loss:.4f} - accuracy: {train_accuracy:.4f} - '
        f'val_loss: {val_loss:.4f} - val_accuracy: {val_accuracy:.4f}')

    # 조기 종료와 최적 모델 저장의 기준을 모두 검증 손실로 통일한다.
    if val_loss < best_val_loss:
        best_val_loss, early_stop_count = val_loss, 0  # 최소 검증 손실 갱신 및 대기 횟수 초기화
        # 모델 가중치와 단어 사전, 모델 재구성에 필요한 설정값을 함께 저장한다.
        torch.save({'model_state_dict': model.state_dict(), 'word_index': tokenizer.word_index,
                    'max_len': max_len, 'vocab_size': vocab_size, 'embedding_dim': embedding_dim,
                    'hidden_units': hidden_units, 'stopwords': sorted(stopwords),
                    'morph_analyzer': 'Kiwi', 'kiwi_version': version('kiwipiepy')}, checkpoint_path)
        best_saved = True
    else:
        early_stop_count += 1
        if early_stop_count >= patience:
            print('Early stopping')
            break

# 11. 최적 모델 불러오기 및 테스트 데이터 평가
if not best_saved:
    raise RuntimeError('이번 학습에서 최적 모델을 저장하지 못함.')

loaded_model = SentimentGRUModel().to(device)  # 학습에 사용한 것과 동일한 구조의 모델 생성
checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
loaded_model.load_state_dict(checkpoint['model_state_dict'])  # 검증 손실이 가장 낮았던 모델의 가중치 복원
loaded_model.eval()

loss, accuracy, test_pred = run_epoch(loaded_model, test_loader)
print('테스트 정확도: %.4f' % accuracy)
print(classification_report(test_data['label'], test_pred, labels=[0, 1],
                target_names=['negative', 'positive'], zero_division=0))

# 학습 및 검증 손실 시각화
plt.plot(history['loss'], label='train loss')
plt.plot(history['val_loss'], label='val loss')
plt.xlabel('epoch')
plt.legend()
plt.show()

# 12. 새 리뷰 감성 예측 함수
def sentiment_predict(new_sentence):
    # 학습 데이터와 동일한 정제 및 형태소 분석
    tokens = tokenize_and_remove_stopwords(clean_review(new_sentence))  
    encoded = tokenizer.texts_to_sequences([tokens])  # 기존 단어 사전을 이용해 정수 인코딩

    if not tokens or all(idx == OOV for idx in encoded[0]):  # 등록된 형태소가 없으면 분류하지 않는다.
        print('분류 불가: 학습한 형태소가 포함된 리뷰를 입력해 주세요.')
        return

    pad_new = pad_sequences(encoded, max_len)  # 학습 데이터와 동일한 Post-Padding 적용
    input_tensor = torch.tensor(pad_new, dtype=torch.long, device=device)

    with torch.inference_mode():  # 예측할 때는 기울기 계산이 필요하지 않다.
        score = torch.sigmoid(loaded_model(input_tensor)).item()  # Logit을 0~1 사이 긍정 점수로 변환

    sentiment = '긍정' if score >= 0.5 else '부정'  # 0.5를 기준으로 이진 분류
    print(f'{new_sentence} → {sentiment} (긍정 점수: {score * 100:.2f}%)')

# 13. 예측 테스트
sentiment_predict('이 상품 진짜 좋아요... 저는 강추합니다. 대박')
sentiment_predict('진짜 배송도 늦고 개짜증나네요. 뭐 이런 걸 상품이라고 만듬?')


# 실행 시 생성되는 파일
# ratings_total.txt                 : 원본 리뷰 데이터
# shopping_tokenized_kiwi.pkl       : 형태소 분석 결과
# best_shopping_gru_kiwi_model.pt   : 최적 GRU 모델 및 단어 사전