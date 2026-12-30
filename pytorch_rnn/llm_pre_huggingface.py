"""
Transformer 모델을 직접 설계하고 학습하는 방식에서 벗어나, 
이미 학습된 모델(Pre-trained Model)을 불러와 추론(Inference)하는 방법을 공부.

앞선 실습에서 다루었던 감성 분류와 텍스트 생성을 Hugging Face의 pipeline()을 이용하여 구현.
Hugging Face는 인공지능 모델, 데이터셋, 개발 도구를 공유하고 활용할 수 있는 AI 개발 플랫폼이다.
개발자가 딥러닝 모델을 처음부터 직접 학습하지 않아도 공개된 사전 학습 모델(Pre-trained Model)을 다운로드하여 활용하거나 추가 학습할 수 있다.
공식 사이트: https://huggingface.co

구성 요소        설명
Model Hub       BERT, GPT, Llama 등 다양한 AI 모델 공유
Transformers    사전 학습된 모델의 학습 및 추론을 지원하는 라이브러리
Datasets        다양한 학습용 데이터셋 제공
Tokenizers      텍스트를 토큰 단위로 변환하는 도구
Spaces          AI 애플리케이션의 실행 및 공유 환경
Pipeline        사전 학습 모델을 간편하게 사용하는 추론 기능

PyTorch와 Hugging Face의 차이
PyTorch                       Hugging Face
딥러닝 개발 프레임워크          AI 모델 공유 및 활용 플랫폼·라이브러리
모델 직접 설계 및 학습 가능     사전 학습 모델을 간편하게 활용 가능
신경망 연산과 자동 미분 지원    토큰화, 모델 로딩, 추론, 추가 학습 지원

- Hugging Face는 PyTorch를 대체하는 것이 아니라, 
  PyTorch 등의 딥러닝 프레임워크를 기반으로 AI 모델을 더욱 편리하게 활용하도록 지원한다.
- GitHub가 소스 코드를 공유하는 대표적인 플랫폼이라면, 
  Hugging Face는 AI 모델과 데이터셋을 공유하고 활용하는 대표적인 플랫폼이다.


Hugging Face Pipeline이란?
: Hugging Face Transformers에서 제공하는 pipeline()은 모델 로딩, 데이터 전처리, 
추론, 결과 후처리 과정을 간편하게 수행할 수 있는 기능. 
"""

from transformers import pipeline
# 사전 학습된 감성 분류 모델 불러오기
classifier = pipeline('sentiment-analysis')
# 별도의 학습 과정 없이 감성 분류 수행
result = classifier('I love this movie.')
print('result : ', result)  # [{'label': 'POSITIVE', 'score': 0.9998736381530762}]


print('\nHugging Face Pipeline을 이용한 사전 학습된 Transformer 사용 ---')
# 실습 취지 : Transformer 모델을 직접 학습하지 않고 이미 학습된 모델을 사용하는 방법을 이해한다.
# 학습 목표 : Pipeline 생성 -> 사전 학습 모델 및 Tokenizer 로드 -> 추론 -> 출력 결과 확인
# DistilBERT(Encoder 기반 감성 분류)와 DistilGPT2(Decoder-only 기반 텍스트 생성)를 비교한다.
# 최초 실행 : pip install torch transformers
# 공개 모델을 처음 다운로드할 때 인터넷이 필요하며 별도의 API Key는 필요하지 않다.

import torch
from transformers import pipeline, set_seed

set_seed(42)  # 난수 생성 결과를 재현하기 위한 시드 설정
device = 0 if torch.cuda.is_available() else -1  # 0: 첫 번째 GPU, -1: CPU
print('사용 장치 :', 'GPU' if device == 0 else 'CPU')

# 1. 감성 분류(Sentiment Analysis, Binary Classification)
# 영어 감성 분류 데이터로 추가 학습된 DistilBERT 모델을 사용한다.
print('\n[감성 분류 모델 불러오는 중...]', flush=True)
classifier = pipeline(
    task='sentiment-analysis',  # 긍정/부정 감성 분류 작업 지정
    model='distilbert/distilbert-base-uncased-finetuned-sst-2-english',
    device=device
)  # 해당 모델과 Tokenizer를 자동으로 불러온다.

texts = [
    'This movie was wonderful. I loved the acting.',
    'The movie was boring and the story was terrible.',
    'The movie was not bad.'
]

# Pipeline 내부에서 토큰화, 정수 인코딩, 모델 추론 및 결과 변환을 자동으로 수행한다.
results = classifier(texts, truncation=True)

for text, result in zip(texts, results):
    label = result['label']  # POSITIVE 또는 NEGATIVE
    score = result['score']  # 선택된 클래스에 대해 모델이 계산한 점수(0~1)
    print(f'{text} -> {label} (score: {score:.4f})')

# 2. Pipeline에 포함된 Tokenizer 확인
# 이전 실습에서 직접 구현한 토큰화와 정수 인코딩을 사전 학습된 Tokenizer로 확인한다.
sample = texts[0]
tokens = classifier.tokenizer.tokenize(sample)  # 문장을 모델의 토큰 단위로 분리
ids = classifier.tokenizer(sample)['input_ids']  # 특수 토큰을 포함한 정수 번호 시퀀스
print('\n[Tokenizer 확인]')
print('토큰 :', tokens)
print('정수 번호(특수 토큰 포함) :', ids)

# 3. 텍스트 생성(Text Generation)
# 영어 텍스트 생성용 사전 학습 모델 DistilGPT2를 사용한다.
print('\n[텍스트 생성 모델 불러오는 중...]', flush=True)
generator = pipeline(
    task='text-generation',  # 다음 토큰을 반복 예측하는 텍스트 생성 작업 지정
    model='distilbert/distilgpt2',
    device=device
)

prompt = 'Artificial intelligence is useful because'  # 생성의 시작이 되는 문장
result = generator(
    prompt,
    max_new_tokens=40,  # 시작 문장 이후 최대 40개 토큰 생성
    do_sample=True,     # 확률에 따라 다음 토큰을 무작위로 선택
    temperature=0.7,    # 낮을수록 상대적으로 높은 확률의 토큰을 선택
    top_k=30,           # 점수가 높은 상위 30개 후보 중에서 선택
    num_return_sequences=1,  # 생성할 문장 시퀀스 수
    pad_token_id=generator.tokenizer.eos_token_id  # GPT2의 EOS 번호를 패딩 번호로 사용
)

print('\n[텍스트 생성 결과]')
print(result[0]['generated_text'])  # 입력 문장과 새롭게 생성된 텍스트 출력

# 이전 실습과 달리 모델 정의, 손실 계산, 역전파, optimizer, Epoch 반복이 필요하지 않다.
# 이미 학습된 모델의 가중치를 이용하여 바로 추론(Inference)을 수행한다.
# DistilGPT2는 대화형 챗봇이 아닌 영문 문장 이어쓰기용 모델이다.
# 분류 점수와 생성 문장은 모델의 판단 결과이며 사실이나 정답을 보장하지 않는다.


