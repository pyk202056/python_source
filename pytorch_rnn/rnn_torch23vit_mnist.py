# 실습21) Vision Transformer(ViT)를 이용한 MNIST 이미지 분류(Multi-class Classification)

"""
CNN과 Vision Transformer의 차이
구분            CNN                            Vision Transformer
기본 연산       Convolution                    Self-Attention
입력 처리       픽셀 및 특징맵                  Patch 토큰
특징 추출       필터를 통한 지역적 특징 추출     Patch 간 관계 학습
전체 영역 관계  여러 계층을 거쳐 수용 영역 확대   Attention으로 직접 관계 계산
위치 정보       합성곱의 공간적 구조             Positional Embedding
최종 특징 추출  Flatten, GAP 등                 CLS Token, Pooling 등
데이터 요구량   비교적 적은 데이터에서도 효과적   일반적으로 많은 학습 데이터가 유리
"""

# 자연어 처리에 주로 사용되던 Transformer를 이미지 처리에 적용하여, 이미지를 작은 Patch 단위로 
# 분할하고 Multi-Head Self-Attention으로 Patch 간의 관계를 학습하는 원리를 이해하는 것이 목적이다.
# CNN의 합성곱 계층을 사용하지 않고 Transformer Encoder를 이용하여 이미지 분류 모델을 구축한다.

# 실습 취지 : Transformer가 자연어뿐 아니라 이미지 분류에도 적용될 수 있음을 이해한다.
# 학습 목표 : 이미지 -> Patch 분리 -> Patch Embedding -> CLS 토큰과 위치 정보
#             -> Transformer Encoder -> 숫자 0~9 분류
# 28×28 흑백 이미지를 7×7 크기의 Patch 16개로 나누어 토큰처럼 처리한다.

"""
이미지를 Patch 단위로 분할하고, 각 Patch를 토큰처럼 처리하여 Transformer Encoder의 Self-Attention으로 
이미지의 특징을 학습하며, CLS 토큰을 이용해 다중 클래스 이미지 분류 모델을 구축하는 방법을 습득한다.

참고로 이번 실습은 사전 학습된 ViT를 사용하는 전이학습이 아니라, Vision Transformer의 핵심 구조를 
PyTorch로 직접 구현하고 처음부터 학습하는 예제이다.
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import copy
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

torch.manual_seed(42) 
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cpu':
    torch.set_num_threads(2)  # 작은 모델의 CPU 학습 시 과도한 스레드 사용 방지

FAST_MODE = True  # True: 일부 데이터로 빠른 실습, False: 전체 데이터 사용
batch_size = 128
epochs = 15 if FAST_MODE else 20  # 충분한 학습을 위해 Epoch 수 증가

# 1. MNIST 손글씨 이미지 데이터 불러오기
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))])  # MNIST 학습 데이터의 통계로 표준화
full_train = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_data = datasets.MNIST(root='./data', train=False, download=True, transform=transform)

# 학습 데이터에서 검증 데이터를 분리한다. 공식 테스트 데이터는 최종 평가에만 사용한다.
train_size, val_size = (20000, 4000) if FAST_MODE else (54000, 6000)
indices = torch.randperm(len(full_train)).tolist()  # 이미지 번호를 무작위로 섞는다.
train_data = Subset(full_train, indices[:train_size])
val_data = Subset(full_train, indices[train_size:train_size + val_size])

if FAST_MODE:  # 빠른 실습을 위해 테스트 데이터 일부만 선택
    test_data = Subset(test_data, torch.randperm(len(test_data))[:2000].tolist())

train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False)
print('학습 / 검증 / 테스트 :', len(train_data), len(val_data), len(test_data))

# 2. Vision Transformer 모델 구축(Many-to-One)
class SimpleViT(nn.Module):
    def __init__(self):
        super().__init__()

        # 28×28 이미지를 겹치지 않는 7×7 크기의 Patch 16개로 분리
        self.patch = nn.Unfold(kernel_size=7, stride=7)

        # Patch 하나에 포함된 49개 픽셀을 64차원 벡터로 변환
        self.embedding = nn.Linear(7 * 7, 64)

        # 이미지 전체의 정보를 모으기 위한 학습 가능한 분류용 CLS 토큰
        self.cls_token = nn.Parameter(torch.randn(1, 1, 64) * 0.02)

        # CLS 토큰 1개와 Patch 16개의 위치를 구분하기 위한 학습 가능한 벡터
        self.position = nn.Parameter(torch.randn(1, 17, 64) * 0.02)

        # Transformer Encoder 계층 : Multi-Head Attention + Add & Norm + FFN
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,          # 각 Patch 임베딩 벡터의 크기
            nhead=4,             # Attention Head 개수
            dim_feedforward=128,  # Feed Forward Network의 중간층 크기
            dropout=0.1,         # 과적합 완화
            activation='gelu',   # ViT에서 주로 사용하는 활성화 함수
            batch_first=True     # 입력 형태: (배치, 토큰 수, 벡터 크기)
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)  # Encoder 계층 두 개로 문맥 정보 학습 강화
        self.dense = nn.Linear(64, 10)  # CLS 토큰의 특징을 숫자 0~9의 분류 점수로 변환

    def forward(self, x):  # 입력 이미지 : (batch, 1, 28, 28)
        x = self.patch(x)      # (batch, 49, 16) : 16개 Patch 추출
        x = x.transpose(1, 2)  # (batch, 16, 49) : Patch를 하나의 토큰처럼 취급
        x = self.embedding(x)  # (batch, 16, 64) : Patch Embedding

        # 이미지마다 CLS 토큰 하나를 앞에 추가한다.
        cls = self.cls_token.expand(x.size(0), -1, -1)  # (batch, 1, 64)
        x = torch.cat([cls, x], dim=1)  # (batch, 17, 64)
        x = x + self.position  # 각 Patch와 CLS 토큰에 위치 정보 추가

        x = self.encoder(x)  # Self-Attention으로 모든 Patch 사이의 관계 계산
        x = x[:, 0, :]  # CLS 토큰의 최종 문맥 벡터 추출 (batch, 64)
        return self.dense(x)  # (batch, 10), CrossEntropyLoss 사용 시 Softmax 생략

model = SimpleViT().to(device)
print(model)
criterion = nn.CrossEntropyLoss()  # 다항 분류 손실 함수: 클래스 번호 0~9를 정답으로 사용
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)  # 가중치 감쇠를 포함한 최적화

# 3. 학습 및 평가 함수
def run_epoch(loader, training=False):
    model.train(training)  # True: 학습 모드, False: 평가 모드
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):  # 검증 및 테스트에서는 기울기 계산 비활성화
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)

            if training:
                optimizer.zero_grad()

            logits = model(images)  # 이미지마다 10개 숫자에 대한 분류 점수 계산
            loss = criterion(logits, labels)  # 분류 점수와 실제 정답 사이의 손실 계산

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(labels)    # 배치별 손실 누적
            predicted = logits.detach().argmax(dim=1)  # 가장 높은 점수의 숫자 선택
            correct += (predicted == labels).sum().item()  # 정답 개수 누적
            total += len(labels)

    return total_loss / total, correct / total  # 전체 평균 손실과 정확도

# 4. ViT 모델 학습 및 검증
best_loss, best_state = float('inf'), None
for epoch in range(epochs):
    print(f'Epoch {epoch + 1}/{epochs} 학습 중...', flush=True)
    train_loss, train_acc = run_epoch(train_loader, training=True)
    val_loss, val_acc = run_epoch(val_loader)

    if val_loss < best_loss:  # 검증 손실이 가장 낮았던 가중치 보관
        best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())

    print(f'loss: {train_loss:.4f}, acc: {train_acc:.4f}, \
        val_loss: {val_loss:.4f}, val_acc: {val_acc:.4f}', flush=True)

model.load_state_dict(best_state)  # 검증 손실이 가장 낮은 모델 복원
test_loss, test_acc = run_epoch(test_loader)  # 학습에 사용하지 않은 테스트 이미지 평가
print(f'테스트 정확도 : {test_acc:.4f} (이미지 {len(test_data)}개)')  # 0.9585

# 5. 테스트 이미지 예측 및 시각화
model.eval()
images, labels = next(iter(test_loader))  # 테스트 데이터의 첫 번째 배치

with torch.no_grad():
    predictions = model(images[:5].to(device)).argmax(dim=1).cpu()

fig, axes = plt.subplots(1, 5, figsize=(10, 3))
for i, ax in enumerate(axes):
    ax.imshow(images[i, 0] * 0.3081 + 0.1307, cmap='gray', vmin=0, vmax=1)  # 표준화 이전의 이미지 복원
    ax.set_title(f'True: {labels[i].item()}\nPred: {predictions[i].item()}')
    ax.axis('off')
plt.tight_layout()
plt.show()

# ViT는 문장의 단어 대신 이미지의 Patch를 토큰처럼 처리한다.
# 빠른 실습 모드에서는 일부 테스트 데이터만 평가하며, 결과는 학습 설정에 따라 달라질 수 있다.
