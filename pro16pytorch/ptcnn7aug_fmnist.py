# FashionMNIST dataset에 이미지 보강 후 분류 모델 작성
# 데이터 증강은 구현방식에 따라
# 1) 실제 데이터 수 늘리기
# 2) 데이터 수는 유지하면서 다양성만 확보
# 로 나눌 수 있다.
# 목적은 모델의 일반화 성능을 향상시키기
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
from sklearn.model_selection import train_test_split
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

seed = 0
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class_names = ["T-shirt/top","Trouser","Pullover","Dress","Coat","Sandal","Shirt","Sneaker","Bag","Ankle boot"]

from torch.utils.data.dataset import random_split
# Transform 정의
# Compose : 여러 이미지 전처리, 데이터 증강 작업 등을 하나로 묶어 순서대로 실행해 줌
train_transform = transforms.Compose([
    transforms.RandomRotation(degrees=10),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1), shear=0.5), # 회전,이동,확대,축소,기울이기
    transforms.RandomHorizontalFlip(p=0.5),  # 수평 반전
    # transforms.RandomVerticalFlip(p=0.5),    # 수직 반전
    transforms.ToTensor()     # 텐서화 및 픽셀값 스케일링
])

test_transform = transforms.Compose([transforms.ToTensor()])

# data loading
train_full_dataset = datasets.FashionMNIST(
    root="./data", train=True, download=True, transform=train_transform
)
test_dataset = datasets.FashionMNIST(
    root="./data", train=False, download=True, transform=test_transform
)

# train / validation split
train_size = int(len(train_full_dataset) * 0.8)
val_size = len(train_full_dataset) - train_size

train_dataset, val_dataset = random_split(
    train_full_dataset, [train_size, val_size], generator=torch.Generator().manual_seed(seed)
)
print()
print('train 데이터 수 : ', len(train_dataset))  # 48000
print('val 데이터 수 : ', len(val_dataset))      # 12000
print('test 데이터 수 : ', len(test_dataset))    # 10000

# DataLoader
batch_size = 64

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 원본 이미지 100 개 시각화
original_train_dataset = datasets.FashionMNIST(
    root="./data", train=True, download=True, transform=test_transform
)

plt.figure(figsize=(10, 2))
for c in range(10):
    img, label = original_train_dataset[c]
    plt.subplot(1, 10, c + 1)
    plt.axis('off')
    plt.imshow(img.squeeze(0), cmap='gray')
plt.show()

# 증강 이미지 일부 시각화
plt.figure(figsize=(10, 2))
for c in range(10):
    img, label = train_full_dataset[c]
    plt.subplot(1, 10, c + 1)
    plt.axis('off')
    plt.imshow(img.squeeze(0), cmap='gray')
    plt.title(str(label))
plt.show()

from torch.nn.modules.dropout import Dropout
# 모델 작성
class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()

        self.features = nn.Sequential(
            # 입력 shape (batch, 1, 28, 28)
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.1),     # 합성곱 특징 추출층에서 권장

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1, stride=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=0.1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(64 * 7 * 7, 64),
            nn.ReLU(),
            nn.Dropout(p=0.2),    # 완전 연결층에서 사용

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(32, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)   # 다중분류 모델이니까 squeeze() X
        return x

model = FashionCNN().to(device)
print(model)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 학습 함수
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()   # 학습모드 : Dropout이 활성화

    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)  # 순전파
        loss = criterion(outputs, labels)
        loss.backward()   # 역전파
        optimizer.step()

        running_loss += loss.item() * images.size(0)   # batch loss 누적
        preds = outputs.argmax(dim=1)
        running_correct += (preds == labels).sum().item()  # batch 정확도 누적
        total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    return epoch_loss, epoch_acc

# 평가 함수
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
            preds = outputs.argmax(dim=1)
            running_correct += (preds == labels).sum().item()  # batch 정확도 누적
            total += labels.size(0)

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    return epoch_loss, epoch_acc

# 모델 저장 디렉토리 생성
MODEL_DIR = "./fmnist/"
if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)

# 조기 종료 준비
epochs = 500
patience = 5

best_val_loss = float('inf')
patience_counter = 0
best_model_path = os.path.join(MODEL_DIR, 'best_fashion_cnn.pth')

train_acc_history = []
val_acc_history = []
train_loss_history = []
val_loss_history = []

# 모델 학습 실행
for epoch in range(epochs):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = evaluate(model, test_loader, criterion, device)

    train_loss_history.append(train_loss)
    train_acc_history.append(train_acc)
    val_loss_history.append(val_loss)
    val_acc_history.append(val_acc)
    print(f'Epoch [{epoch + 1:03d}/{epochs}] '
        f'train_loss : {train_loss:.4f} '
        f'train_acc : {train_acc:.4f} '
        f'val_loss : {val_loss:.4f} '
        f'val_acc : {val_acc:.4f}'
    )

    # val_loss가 더 이상 개선되지 않으면 조기종료 후 모델 저장
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), best_model_path)
        print(f'  -> best 모델 저장 : {best_model_path}')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print('조기 종료 실행됨')
            break

# best model 불러 오기
model.load_state_dict(torch.load(best_model_path, map_location=device))
model.to(device)

# test 정확도 확인
test_loss, test_acc = evaluate(model, test_loader, criterion, device)
print(f'test acc : {test_acc:.4f}')     # 0.9040
print(f'test loss : {test_loss:.4f}')   # 0.2641

# Accuracy 시각화
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(train_acc_history, marker='o', label='train acc')
plt.plot(val_acc_history, marker='s', label='val acc')
plt.xlabel('epoch')
plt.title('Accuracy')
plt.legend(loc='lower right')

# Loss 시각화
plt.subplot(1, 2, 2)
plt.plot(train_loss_history, marker='o', label='train loss')
plt.plot(val_loss_history, marker='s', label='val loss')
plt.xlabel('epoch')
plt.title('Loss')
plt.legend(loc='upper right')

plt.show()

# 테스트 이미지 예측 시각화
model.eval()

plt.figure(figsize=(16, 4))
with torch.no_grad():
    for i in range(10):
        image, label = test_dataset[i]
        input_image = image.unsqueeze(0).to(device)
        output = model(input_image)
        pred = output.argmax(dim=1).item()

        plt.subplot(1, 10, i+1)
        plt.imshow(image.squeeze(0), cmap="gray")
        plt.axis('off')

        title_color = "black" if pred == label else "red"
        plt.title(
            f'pred:{class_names[pred]}\ntrue:{class_names[label]}', fontsize=8, color=title_color
        )

plt.tight_layout()
plt.show()