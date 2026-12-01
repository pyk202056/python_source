# MNIST dataset으로 CNN 처리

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

# 데이터 로드
# # 이미지 전처리 및 데이터 증강을 위한 모듈
transform = transforms.ToTensor()   # Image 또는 ndarray 형태의 이미지를 텐서로 변환하는 전처리 객체

train_full_dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)
test_dataset = datasets.MNIST(root='./data', train=False, download=True, transform=transform)
print(train_full_dataset.data[0])
print(train_full_dataset.data.shape)  # torch.Size([60000, 28, 28])

x_sample, y_sample = train_full_dataset[0]
print(x_sample.shape)  # torch.Size([1, 28, 28])
print(y_sample)   # 5

# train /validation 분리 : 학습 데이터 60000개 중 10%를 검증 데이터로 분리
train_size = int(0.9 * len(train_full_dataset))
val_size = len(train_full_dataset) - train_size

train_dataset, val_dataset = random_split(
    train_full_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)
print('train size : ', len(train_dataset))   # 54000
print('val size : ', len(val_dataset))       # 6000
print('test size : ', len(test_dataset))     # 10000

# DataLoader 생성
batch_size = 128
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

# 전체 train 평가용 DataLoader
train_eval_loader = DataLoader(train_full_dataset, batch_size=batch_size, shuffle=False)

# CNN 모델 정의 : 입력 shape은 (batch, 1, 28, 28)
# 입력 : 1 * 28 * 28
# Conv2d : 16 * 28 * 28      MaxPool2D : 16 * 14 * 14
# Conv2d : 32 * 14 * 14      MaxPool2D : 32 * 7 * 7
class CNNModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()

        self.conv_layer = nn.Sequential(
            # (padding=0과 padding='valid' 동일, 기본값), (padding=1과 padding='same' 유사)
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2)),   # stride는 kernel_size와 동일인 경우 생략
            nn.Dropout(p=0.2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=(3,3), stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,2)),   # stride는 kernel_size와 동일인 경우 생략
            nn.Dropout(p=0.2)
        )

        self.fc_layer = nn.Sequential(
            nn.Flatten(),    # 주요 특징으로 구성된 텐서를 한 줄로 나열하기

            nn.Linear(in_features=32*7*7, out_features=64),
            nn.ReLU(),
            nn.Dropout(p=0.3),

            nn.Linear(in_features=64, out_features=32),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(in_features=32, out_features=10)
        )

    def forward(self, x):
        x = self.conv_layer(x)
        x = self.fc_layer(x)
        return x

model = CNNModel().to(device)
print(model)

# 손실함수와 최적화 함수 정의
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 학습 / 평가 함수 정의
def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    total_correct = 0
    total_count = 0

    for x_batch,y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        y_pred = model(x_batch)
        loss = criterion(y_pred, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x_batch.size(0)
        preds = torch.argmax(y_pred, dim=1)
        total_correct += (preds == y_batch).sum().item()
        total_count += y_batch.size(0)

    avg_loss = total_loss / total_count
    avg_acc = total_correct / total_count

    return avg_loss, avg_acc

def evaluate(model, val_loader, criterion, device):
    # 평가모드 : Dropout 비활성화
    model.eval()

    total_loss = 0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for x_batch, y_batch in val_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)
            y_pred = model(x_batch)
            loss = criterion(y_pred, y_batch)

            total_loss += loss.item() * x_batch.size(0)
            preds = torch.argmax(y_pred, dim=1)
            total_correct += (preds == y_batch).sum().item()
            total_count += y_batch.size(0)

    avg_loss = total_loss / total_count
    avg_acc = total_correct / total_count

    return avg_loss, avg_acc

# 조기 종료 클래스로 작성
class MyEarlyStopping:
    def __init__(self, patience=3):
        self.patience = patience
        self.counter = 0
        self.best_loss = np.inf
        self.best_model_state = None

    def step(self, val_loss, model):
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            # 가장 좋은 모델 가중치 저장
            self.best_model_state = {
                key:value.cpu().clone() for key, value in model.state_dict().items()
            }
            return False
        else:
            self.counter += 1

            if self.counter >= self.patience:
                return True

            return False

    def restore_best_weights(self, model):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)


# 모델 학습
epochs = 1000
early_stopping = MyEarlyStopping(patience=3)

history = {'accuracy':[], 'val_accuracy':[], 'loss':[], 'val_loss':[]}

for epoch in range(epochs):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)

    history['loss'].append(train_loss)
    history['accuracy'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_accuracy'].append(val_acc)
    print(f'Epoch [{epoch + 1} / {epochs}] '
          f'loss:{train_loss:.4f}, acc:{train_acc:.4f} '
          f'val_loss:{val_loss:.4f}, val_acc:{val_acc:.4f}'
    )

    stop = early_stopping.step(val_loss, model)
    if stop:
        print('조기 종료 발생')
        break

early_stopping.restore_best_weights(model)   # 가장 성능이 좋았던 가중치로 복원

# 모델 평가
train_loss, train_acc = evaluate(model, train_eval_loader, criterion, device)
print(f'train_loss:{train_loss:.4f}, train_acc:{train_acc:.4f}')
test_loss, test_acc = evaluate(model, test_loader, criterion, device)
print(f'test_loss:{test_loss:.4f}, test_acc:{test_acc:.4f}')

# 모델 저장
SAVE_PATH = "cnn1model.pth"
torch.save(model.state_dict(), SAVE_PATH)
print("모델 저장 완료 : ", SAVE_PATH)

# 모델 읽기
loaded_model = CNNModel().to(device)
loaded_model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
loaded_model.eval()

test_loss, test_acc = evaluate(loaded_model, test_loader, criterion, device)
print(f'test_loss:{test_loss:.4f}, test_acc:{test_acc:.4f}')

# 분류 예측 : 편의상 test dataset의 첫번째 자료 사용
idx = 0

x_one_data, y_label = test_dataset[idx]
print(x_one_data.shape, y_label)   # torch.Size([1, 28, 28]) 7

x_one_batch = x_one_data.unsqueeze(0).to(device)    # [1, 28, 28] -> [1, 1, 28, 28]  처럼 batch 차원 추가
loaded_model.eval()
with torch.no_grad():
    logits = loaded_model(x_one_batch)
    probs = torch.softmax(logits, dim=1)[0]  # 확률값을 보고 싶을 때는 softmax() 사용
    y_pred = int(torch.argmax(probs).item())

print('probs : ', probs.cpu().numpy())   # [4.7787696e-13 1.2683299e-08 ...
print(f'실제값 : {y_label}, 예측값 : {y_pred}')   # 실제값 : 7, 예측값 : 7

# 시각화
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(history['accuracy'], label='train acc')
plt.plot(history['val_accuracy'], label='val acc')
plt.title('Accuracy')
plt.xlabel('epoch')
plt.ylabel('accuracy')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(history['loss'], label='train loss')
plt.plot(history['val_loss'], label='val loss')
plt.title('Loss')
plt.xlabel('epoch')
plt.ylabel('loss')
plt.legend()
plt.grid(True, alpha=0.3)

plt.show()

# 혼동행렬
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

all_preds = []
all_labels = []

loaded_model.eval()

with torch.no_grad():
    for x_batch, y_batch in test_loader:
        x_batch = x_batch.to(device)

        outputs = loaded_model(x_batch)
        preds = torch.argmax(outputs, dim=1)

        all_preds.extend(preds.cpu().numpy())   # append 말고 extend : 배열 내부의 원소를 하나씩 추가
        all_labels.extend(y_batch.numpy())

cm = confusion_matrix(all_labels, all_preds, labels=list(range(10)))
classes = [str(i) for i in range(10)]

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)

fig, ax = plt.subplots(figsize=(6, 6))
disp.plot(ax=ax, cmap='Blues', values_format='d', colorbar=False)
plt.title('Confusion Matrix')
plt.tight_layout()
plt.show()