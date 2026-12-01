"""
CIFAR-10은 10개 클래스로 구성된 32×32 컬러 이미지 60,000장으로 이루어진 대표적인 이미지 분류 벤치마크 데이터.
데이터셋 구조
• 총 이미지 수: 60,000장 (RGB 3채널, 해상도 32×32 픽셀)
• 데이터 분할: 학습용 50,000장(클래스당 5,000장), 테스트용 10,000장(클래스당 1,000장)
• 클래스(10개): airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
• 실사 컬러 이미지: 흑백 손글씨 위주인 MNIST보다 배경, 각도, 조명 변화가 커 CNN 등 이미지 분류 모델 학습에 적합.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from torchvision import datasets, transforms

# 시드 고정
np.random.seed(42)
torch.manual_seed(42)

# 장치 설정
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print('사용 장치 : ', device)

NUM_CLASSES = 10
BATCH_SIZE = 128
EPOCHS = 100
LEARNING_RATE = 0.001

transform = transforms.Compose([ transforms.ToTensor()])

# 구글 서버의 RAM을 사용 - 휘발성
# train_full_dataset = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
# test_dataset = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
# print(train_full_dataset.data[0])
# print(train_full_dataset.data.shape)

# 구글 드라이버로 다운로드해서 읽기 - colab 전용
import os
from google.colab import drive

drive.mount("/content/drive")

DATA_DIR = "/content/drive/MyDrive/datasets/cifar10"
os.makedirs(DATA_DIR, exist_ok=True)
print('데이처 저장 위치 : ', DATA_DIR)

train_full_dataset = datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=transform)
test_dataset = datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=transform)
print("전체 train 데이터 수 : ", len(train_full_dataset))
print("전체 test 데이터 수 : ", len(test_dataset))

# 0번째 이미지와 레이블 보기
image, label = train_full_dataset[0]
print('이미지 shape : ', image.shape)   # torch.Size([3, 32, 32])
print('라벨 번호 : ', label)            # 6
print('라벨 이름 : ', train_full_dataset.classes[label])   # frog

# PyTorch (C, H, W)임. 그런데 matplotlib는 (H,W,C)
plt.imshow(image.permute(1, 2, 0))  # 그래서 순서 변경
plt.title(train_full_dataset.classes[label])
plt.axis('off')
plt.show()

CLASSES = np.array([
    'airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'
])

# train / validation 분리 : 학습 데이터 50000개 중 10%를 검증 데이터로 분리
train_size = int(0.9 * len(train_full_dataset))
val_size = len(train_full_dataset) - train_size

train_dataset, val_dataset = random_split(
    train_full_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)
print('train size : ', len(train_dataset))   # 45000
print('val size : ', len(val_dataset))       # 5000
print('test size : ', len(test_dataset))     # 10000

# DataLoader 생성
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# CNN 블럭 정의
class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels=in_channels, out_channels=out_channels,
                kernel_size=3, padding=1, stride=1, bias=False   # Conv2d 에서는 편향을 사용X
            ),
            nn.BatchNorm2d(out_channels),  # 합성곱 층에서 추출한 특징맵을 채널별로 정규화(학습이 안정화, 학습 속도 향상)
            nn.ReLU()
        )

    def forward(self, x):
        return self.block(x)

# CNN 모델 정의
class Cifa10CNNModel(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        # Stage1 : 입력 shape은 (batch_size, 3, 32, 32)
        self.stage1 = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 32),
            nn.MaxPool2d(kernel_size=2)
        )
        # 출력 shape은 (batch_size, 32, 16, 16)

        self.stage2 = nn.Sequential(
            ConvBlock(32, 64),
            ConvBlock(64, 64),
            nn.MaxPool2d(kernel_size=2)
        )
        # 출력 shape은 (batch_size, 64, 8, 8)

        self.stage3 = nn.Sequential(
            ConvBlock(64, 128),
            ConvBlock(128, 128),
            nn.MaxPool2d(kernel_size=2)
        )
        # 출력 shape은 (batch_size, 128, 4, 4)

        # (batch_size, 128, 4, 4) -> (batch_size, 128, 1, 1)로 만듦
        self.global_avg_pool = nn.AdaptiveAvgPool2d((1, 1))  # 각 채널의 전체 공간 영역을 평균내서 1 * 1로 줄이는 층

        # 완전 연결층(Dense, 분류기)
        self.classifier = nn.Sequential(
            # nn.Flatten()   # 권장

            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(128, NUM_CLASSES)
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        x = self.global_avg_pool(x)

        # (batch_size, 128, 1, 1) -> (batch_size, 128)
        x = torch.flatten(x, start_dim=1)  # 0 번차원인 batch는 그대로 두고, 1번 차원부터 끝까지 펼침

        x = self.classifier(x)

        return x

model = Cifa10CNNModel(num_classes=NUM_CLASSES).to(device)
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

# 정확도 계산 함수
def calculate_accuracy(outputs, labels):
    # outputs shape : (batch_size, 10), labels shape : (batch_size)
    _, preds = torch.max(outputs, dim=1)  # 각 sample마다 가장 큰 출력값을 가진 class index 선택
    correct = (preds == labels).sum().item()
    return correct

# EarlyStopping 클래스 구현
class EarlyStoppingClass:
    def __init__(self, patience=6):
        self.patience = patience
        self.best_score = None
        self.counter = 0
        self.best_model_state = None
        self.early_stop = False

    def __call__(self, val_acc, model):
        score = val_acc

        if self.best_score is None:
            self.best_score = score
            self.best_model_state = {  # 현재 모델 가중치를 따로이 저장
                key:value.cpu().clone() for key, value in model.state_dict().items()
            }
        elif score <= self.best_score:    # 검증 정확도가 개선되지 않은 경우
            self.counter += 1
            print(f'조기종료 카운터 : {self.counter} / {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:   # 검증 정확도가 개선되는 경우
            self.best_score = score
            self.best_model_state = {
                key:value.cpu().clone() for key, value in model.state_dict().items()
            }
            self.counter = 0

    def restore_best_weights(self, model):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)

early_stopping = EarlyStoppingClass(patience=6)

# 학습 함수
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()   # 학습모드 : Dropout이 활성화

    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)    # images shape : (batch_size, 3, 32, 32)
        labels = labels.to(device)    # labels shape : (batch_size)

        optimizer.zero_grad()
        outputs = model(images)  # 순전파
        loss = criterion(outputs, labels)
        loss.backward()   # 역전파
        optimizer.step()

        running_loss += loss.item() * images.size(0)   # batch loss 누적
        running_correct += calculate_accuracy(outputs=outputs, labels=labels)  # batch 정확도 누적
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    return epoch_loss, epoch_acc

def evaluate(model, data_loader, criterion, device):
    model.eval()    # 검증모드 : Dropout이 비활성화

    running_loss = 0.0
    running_correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)   # batch loss 누적
            running_correct += calculate_accuracy(outputs=outputs, labels=labels)  # batch 정확도 누적
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    return epoch_loss, epoch_acc

# 전체 학습 진행
history = {
    'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]
}

for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)
    print(f'Epoch [{epoch + 1:03d}/{EPOCHS}] '
        f'train_loss : {train_loss:.4f} '
        f'train_acc : {train_acc:.4f} '
        f'val_loss : {val_loss:.4f} '
        f'val_acc : {val_acc:.4f}'
    )

    early_stopping(val_acc, model)  # 조기 종료 검사
    if early_stopping.early_stop:
        print('조기 종료 발생 - 학습 중단')
        break

# 가장 좋은 검증 정확도를 기록한 모델 가중치 복원
early_stopping.restore_best_weights(model)

# test dataset으로 평가
test_loss, test_acc = evaluate(model, test_loader, criterion, device)
print(f'test loss:{test_loss:.4f}, test acc:{test_acc:.4f}')

print()
# test 데이터 중 앞 10개 예측
model.eval()
images, labels = next(iter(test_loader))  # 첫번째 batch만 가져오기
images_10 = images[:10].to(device)
labels_10 = labels[:10]

with torch.no_grad():
    outputs = model(images_10)
    preds_10 = torch.argmax(outputs, dim=1).cpu()

pred = CLASSES[preds_10.numpy()]
actual = CLASSES[labels_10.numpy()]
print('예측값 : ', pred)
print('실제값 : ', actual)
print('분류 실패 수 : ', (pred != actual).sum())

# 예측 결과 시각화
fig = plt.figure(figsize=(15, 3))
fig.subplots_adjust(hspace=0.4, wspace=0.4)  # subplot 사이에 간격 조정

for i in range(10):
    img = images[i].permute(1, 2, 0).numpy()

    ax = fig.add_subplot(1, 10, i + 1)
    ax.axis('off')
    ax.imshow(img)

    # 예측값, 실제값 텍스트 표시
    ax.text(0.5, -0.35, "pred=" + str(pred[i]), fontsize=10, ha="center", transform=ax.transAxes)  # transform=ax.transAxes : Axes별 상대좌표 지정
    ax.text(0.5, -0.7, "act=" + str(actual[i]), fontsize=10, ha="center", transform=ax.transAxes)

plt.show()

# 학습과정에서의 loss, accuracy 시각화
plt.figure(figsize=(8, 4))
plt.plot(history['train_loss'], label='train_loss')
plt.plot(history['val_loss'], label='val_loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend()
plt.title('Loss')
plt.show()

plt.figure(figsize=(8, 4))
plt.plot(history['train_acc'], label='train_acc')
plt.plot(history['val_acc'], label='val_acc')
plt.xlabel('epoch')
plt.ylabel('accuracy')
plt.legend()
plt.title('Accuracy')
plt.show()