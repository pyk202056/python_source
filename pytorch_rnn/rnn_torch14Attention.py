# 실습14) Scaled Dot-Product Attention (Tokenizer + Padding + Attention Mask)
"""
Seq2Seq 및 Transformer 기반 번역 모델에서 입력 문장의 전처리부터 Attention Mask 적용, 
Scaled Dot-Product Attention을 통한 문맥 벡터 생성까지의 과정을 이해하기 위한 실습이다.
앞선 Attention 예제에 토큰화, 패딩, Attention Mask, Teacher Forcing 개념을 추가하여 
실제 번역 모델의 데이터 처리 구조에 좀 더 가깝게 구성한 것이다.

학습 목표: 자연어를 신경망이 처리할 수 있는 형태로 변환하는 과정과 Encoder-Decoder 사이의 
Cross-Attention 계산 원리를 이해하여 Transformer 기반 번역 모델의 학습을 위한 기초 지식을 습득한다.

※ 실제 번역 모델을 구축하거나 학습하는 예제는 아니다. 
Query를 직접 설정하고 미리 정의된 정답 문장을 복원하는 방식으로, 
번역 모델의 내부 처리 원리를 모의 실습하는 예제이다.
"""

# 문장을 정수 인코딩한 후 출력 위치별 Attention Weight와 Context Vector를 확인한다.
# 실제 번역 모델을 학습하는 것이 아니라 Attention 계산 원리를 이해하는 예제이다.

# 이번 코드는 실제 자연어 처리에서 문장을 Attention에 적용하기 위해 어떻게 전처리하고, 
# 필요한 정보에 집중하도록 만드는지 설명하는 예제이다.

# 이번 실습의 가장 중요한 개념: Attention Mask
# 딥러닝 모델에 여러 문장을 입력하려면 문장의 길이를 동일하게 맞추는 패딩 작업이 필요할 수 있다.

# 자연어 처리에서의 Scaled Dot-Product Attention 이해
# 입력 문장을 토큰화하고 정수 인코딩 및 패딩을 수행한 후 Attention을 이용하여 출력 단어별 문맥 벡터를 생성한다.
# Attention Mask를 사용하여 실제 단어가 아닌 패딩 정보는 Attention 계산 결과에 영향을 주지 않도록 처리한다.
# 실제 번역 모델을 학습하기 전에 자연어 전처리와 Attention의 연결 과정 및 Attention Mask의 역할을 이해하기 위한 실습이다.

import math
from collections import Counter
import torch
import torch.nn.functional as F

torch.set_printoptions(precision=3, sci_mode=False)  # 텐서 출력 시 소수점 이하 표시 자릿수를 3자리로 설정하고 지수 표기법을 사용하지 않는다.

# 간단한 토크나이저 함수
# PyTorch에는 Keras Tokenizer와 동일한 기본 클래스가 없으므로
# 공백 단위 토큰화를 간단한 함수로 구현한다.
def tokenizerFunc(text):  # 문자열을 단어로 분리한 후 정수 시퀀스와 단어 사전을 생성하는 함수
    words = text.split()  # 공백을 기준으로 문자열을 단어 단위로 분리한다.
    word_counts = Counter(words)  # 단어별 등장 횟수 계산

    # 단어 인덱스는 1부터 시작한다. 0은 padding 값으로 사용한다.
    word_index = {word: idx for idx, word in enumerate(word_counts, start=1)}  # 고유 단어마다 1부터 순서대로 번호를 부여한다(단어 → 번호).
    index_word = {idx: word for word, idx in word_index.items()}  # 정수 번호를 다시 단어로 복원하기 위한 역방향 사전(번호 → 단어)
    sequence = [word_index[word] for word in words]  # 문장의 단어 순서를 유지하면서 각 단어를 정수 번호로 변환한다.

    return sequence, word_index, word_counts, index_word  # 정수 시퀀스, 단어 사전, 빈도 정보, 역방향 사전을 반환한다.

# 입출력 문장
input_text = "I have a pen"
output_text = "<sos> 나는 펜을 갖고 있다 <eos>"  # 문장 시작과 종료를 나타내는 특수 토큰을 포함한 목표 문장

# 토큰 처리 ------------------------
# 영어 문장의 정수 인코딩 및 사전 생성
input_seq, input_word_index, input_word_counts, input_index_word = tokenizerFunc(input_text) 
# 한국어 문장의 정수 인코딩 및 별도 사전 생성
output_seq, output_word_index, output_word_counts, output_index_word = tokenizerFunc(output_text)  
print("input_word_index :", input_word_index)   # 영어 단어별 정수 번호 확인
print("input_word_counts:", input_word_counts)  # 영어 단어별 등장 횟수 확인
print("output_word_index:", output_word_index)  # 한국어 단어 및 특수 토큰의 번호 확인

# 문장을 숫자 시퀀스로 변환. batch 차원을 포함하여 2차원 텐서로 만든다.
input_seq = torch.tensor([input_seq], dtype=torch.long)  # 정수 시퀀스를 배치 크기 1인 텐서로 변환한다. shape: (1, 4)
output_seq = torch.tensor([output_seq], dtype=torch.long)  # 시작·종료 토큰을 포함한 정수 텐서로 변환한다. shape: (1, 6)
print("input_seq :", input_seq)   # 입력 문장 정수 인코딩 결과 확인
print("output_seq:", output_seq)  # 목표 문장 정수 인코딩 결과 확인

# 시퀀스 패딩 : Attention Mask 확인을 위해 입력 문장 뒤에 0을 2개 추가한다.
max_input_len = input_seq.size(1) + 2  # 실제 단어 4개에 패딩 2개를 포함한 길이 6을 설정한다.
# 왼쪽에는 추가하지 않고 오른쪽에 0을 2개 채운다. shape: (1, 6)
input_pad = F.pad(input_seq, pad=(0, max_input_len - input_seq.size(1)), value=0)  
src_mask = input_pad[0] != 0  # True: 실제 단어, False: 패딩 위치
print("input_pad :", input_pad)  # 패딩 결과: [[1, 2, 3, 4, 0, 0]]
print("src_mask  :", src_mask)   # 실제 토큰 위치와 패딩 위치를 구분하는 불리언 텐서 확인

# 디코더 입력과 정답 분리(Teacher Forcing 학습용 데이터 구성 원리)
# 디코더 입력 : <sos> 나는 펜을 갖고 있다
# 디코더 정답 : 나는 펜을 갖고 있다 <eos>
decoder_input = output_seq[:, :-1]  # 마지막 <eos>를 제외하고 이전 정답 토큰을 입력으로 구성한다. shape: (1, 5)
decoder_target = output_seq[:, 1:]  # 첫 번째 <sos>를 제외하고 입력보다 한 칸 뒤의 정답을 구성한다. shape: (1, 5)
print("decoder_input :", decoder_input)  # 디코더에 입력할 토큰 번호 확인
print("decoder_target:", decoder_target)  # 각 출력 시점에 해당하는 정답 토큰 번호 확인

# Q, K, V 구성
n_src = input_pad.shape[1]          # 패딩을 포함한 입력 시퀀스 길이
n_tgt = decoder_target.shape[1]     # 예측 대상이 되는 출력 시퀀스 길이

# 입력 위치를 구분하기 위해 단위행렬 사용
# 실제 모델에서는 입력의 은닉 상태나 임베딩 등으로 Key와 Value를 만든다.
K = torch.eye(n_src)  # (n_src, n_src) 각 입력 위치가 서로 다른 원-핫 벡터가 되도록 6×6 단위행렬을 생성한다.
V = K.clone()  # 교육용 계산을 단순하게 하기 위해 Key를 복사하여 Value로 사용한다.

# 개념 이해용 예제이므로 Query가 어느 입력 위치에 집중할지 직접 지정한다.
# 아래 값은 Attention Weight가 아니라 내적 계산을 위한 Query의 예시 값이다.
Q = torch.zeros((n_tgt, n_src))  # 출력 위치 5개에 대한 Query 벡터를 0으로 초기화한다. shape: (5, 6)
Q[0, 0] = 6.0  # '나는' -> 'I'   / 0번 출력 위치가 0번 입력 위치에 높은 내적 점수를 갖도록 설정한다.
Q[1, 2:4] = torch.tensor([2.0, 6.0])  # '펜을' -> 'a pen'(pen에 더 집중)   / 두 번째 출력 위치에서 a보다 pen에 더 큰 관련성 점수를 부여한다.
Q[2:4, 1] = 6.0  # '갖고', '있다' -> 'have'   / 두 출력 위치 모두 have에 높은 내적 점수를 갖도록 설정한다.
# 마지막 <eos>는 특정 입력 단어에 집중하지 않도록 Query를 0으로 유지한다.


# Scaled Dot-Product Attention 함수
def attentionFunc(q, K, V, mask):  # Query 하나와 모든 Key, Value 및 마스크를 받아 Attention을 계산한다.
    # Query와 모든 Key의 내적 계산 : q (n_src,), K.T (n_src, n_src)
    scores = torch.matmul(q, K.T)  # (n_src,)   / Query 하나를 여섯 Key 모두와 내적하여 입력 위치별 점수를 계산한다.

    # Key 벡터 차원의 제곱근으로 나누어 스케일링
    # Key의 벡터 차원인 6의 제곱근으로 나누어 점수가 지나치게 커지는 현상을 완화한다.
    scores = scores / math.sqrt(K.shape[1])  

    # Attention Mask : 패딩 위치의 점수를 -무한대로 변경한다.
    # Softmax 적용 시 패딩 위치의 가중치는 0이 된다.
    scores = scores.masked_fill(~mask, float('-inf'))  # ~mask가 True인 패딩 위치에만 -inf를 채운다.

    # 각 입력 위치에 대한 Attention Weight (전체 합은 1)
    weights = torch.softmax(scores, dim=0)  # 6개의 입력 위치를 기준으로 정규화하며 패딩 위치의 가중치는 0이 된다. shape: (6,)

    # Value의 가중합으로 Context Vector 생성
    # 각 Value에 해당 가중치를 곱한 뒤 모두 합하여 문맥 정보를 표현하는 벡터를 생성한다. shape: (6,)
    context = torch.matmul(weights, V)  
    return context, weights  # 현재 출력 위치의 문맥 벡터와 입력 위치별 Attention Weight를 반환한다.


# Attention 실행 : 디코더의 각 출력 시점에 대응하는 계산을 모의 실습한다.
print("\nAttention 결과\n")

# Attention Weight는 입력 시퀀스의 각 위치에 대응한다.
# 패딩 위치도 단어 이름으로 표시하도록 <pad>를 두 개 추가한다.
input_words = input_text.split() + ['<pad>'] * (max_input_len - input_seq.size(1))  

for i in range(n_tgt):  # 정답 토큰 5개에 대해 출력 위치별로 Attention을 계산한다.
    # 현재 출력 위치의 Query 하나를 사용하여 문맥 벡터와 중요도를 계산
    context, weights = attentionFunc(Q[i], K, V, src_mask)  
    # 정답 텐서에서 현재 위치의 번호를 꺼내 실제 목표 단어로 변환
    tgt_word = output_index_word[decoder_target[0, i].item()]  
    print(f"[Output 위치 {i} : {tgt_word}]")  # 현재 Attention 계산이 어느 목표 단어에 해당하는지 표시

    for src_word, weight in zip(input_words, weights):  # 입력단어와 해당위치 Attention Weight 짝
        print(f"  - {src_word:>5} -> Attention: {weight.item():.3f}")  # 오른쪽 정렬

    print("  -> Context 벡터:", context, "\n")  # 현재 출력 위치의 문맥 벡터를 확인한다.

# 미리 정의한 목표 시퀀스를 문자열로 복원한다.
# 실제 모델이 예측한 번역 결과가 아니며, 정수 인코딩의 역변환을 확인하는 과정이다.
reconstructed = []  # 복원한 단어를 순서대로 저장할 리스트

for idx in decoder_target[0]:  # 배치에서 첫 번째 목표 문장의 정수 토큰을 순서대로 추출.
    # 정수 번호를 대응하는 단어로 변환하고 사전에 없으면 패딩 표시를 사용한다.
    word = output_index_word.get(idx.item(), "<pad>")  
    if word in ["<pad>", "<sos>", "<eos>"]:  # 문장 내용이 아닌 패딩·시작·종료 토큰인지 확인.
        continue  # 특수 토큰은 문장 복원 대상에서 제외.
    
    reconstructed.append(word)  # 실제 단어만 기존 순서대로 리스트에 추가한다.

print("입력 시퀀스 :", input_pad)       # 패딩을 포함한 입력 정수 시퀀스 출력
print("목표 시퀀스 :", decoder_target)  # 미리 준비한 디코더 정답 시퀀스 출력
print("\n목표 문장 복원 결과 :", " ".join(reconstructed)) # 정수 인코딩을 역변환한 결과 표시
