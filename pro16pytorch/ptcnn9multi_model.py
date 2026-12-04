# Fashion MNIST dataset으로 세 가지 유형의 모델 작성 후 성능 비교
# 1) Conv + Dense
# 2) (Conv + Pooling) + Dense
# 3) 기존 우수 모델 중 VGGNET 일부 구조 응용

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import numpy as np
# GPU 사용 가능하면 GPU 사용, 아니면 CPU 사용
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("사용 장치:", device)

torch.manual_seed(42)
if torch.cuda.is_available():  torch.cuda.manual_seed_all(42)

# Fashion MNIST 데이터셋 불러오기
transform = transforms.ToTensor()
train_full_dataset = datasets.FashionMNIST(
    root="./data", train=True, download=True, transform=transform
)
test_dataset = datasets.FashionMNIST(
    root="./data", train=False, download=True, transform=transform
)
print("전체 학습 데이터 수:", len(train_full_dataset))
print("테스트 데이터 수:", len(test_dataset))

# 학습 데이터 / 검증 데이터 분리 : 전체 60,000개 중 75%는 학습, 25%는 검증
train_size = int(len(train_full_dataset) * 0.75)
val_size = len(train_full_dataset) - train_size
train_dataset, val_dataset = random_split(
    train_full_dataset, [train_size, val_size],
    generator=torch.Generator().manual_seed(42)
)
print("학습 데이터 수:", len(train_dataset))
print("검증 데이터 수:", len(val_dataset))

# DataLoader 생성
batch_size = 128

train_loader = DataLoader(
    train_dataset, batch_size=batch_size, shuffle=True
)
val_loader = DataLoader(
    val_dataset, batch_size=batch_size, shuffle=False
)
test_loader = DataLoader(
    test_dataset, batch_size=batch_size, shuffle=False
)

# 데이터 확인 시각화
class_names = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]

images, labels = next(iter(train_loader))

plt.figure(figsize=(5, 5))
for i in range(16):
    plt.subplot(4, 4, i + 1)

    # PyTorch 이미지 shape: (채널, 높이, 너비), matplotlib에서 보기 위해 (28, 28)로 변환
    plt.imshow(images[i].squeeze(), cmap="gray")
    plt.title(class_names[labels[i]])
    plt.axis("off")

plt.tight_layout()
plt.show()
print("라벨:", labels[:16].numpy())

# 모델 1 : Conv + Dense
class ConvDenseModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(64 * 22 * 22, 64),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(32, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x

# 모델 2 : (Conv + Pooling) + Dense
class ConvPoolingDenseModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(64 * 1 * 1, 64),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(p=0.2),

            nn.Linear(32, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x

# 모델 3 : VGGNet 구조 일부 사용 - Conv 필터를 여러번 사용, Dense 층을 깊게 구성
class VGGStyleModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.5),

            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3, padding=0),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.5),

            # ...
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(256 * 6 * 6, 512),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(p=0.5),

            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.classifier(x)
        return x

# 모델 파라미터 수 확인
def count_params(model):
    total = sum(p.numel() for p in model.parameters())   # numel: NUMber of ELement - 텐서에 포함된 전체 원소 갯수 반환
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(model)
    print(f'전체 파라미터 수 : {total:,}')
    print(f'학습 가능 파라미터 수 : {trainable:,}')

"""
model1 = ConvDenseModel()
count_params(model1)    # 2,008,234
print()
model2 = ConvPoolingDenseModel()
count_params(model2)    # 29,866
print()
model3 = VGGStyleModel()
count_params(model3)    # 5,240,842
"""

# 학습 함수 정의
def train_model(model, train_loader, val_loader, epochs=10):
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters())

    history = {
        'loss':[],
        'accuracy':[],
        'val_loss':[],
        'val_accuracy':[],
    }

    for epoch in range(epochs):
        model.train()

        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(x_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * x_batch.size(0)
            # 예측 클래스(label) 계산
            _, predicted = torch.max(outputs, dim=1)   # 반환값 : values(최대값), indices(predicted, 최대값 인덱스)

            train_total += y_batch.size(0)
            train_correct += (predicted == y_batch).sum().item()

        train_loss = train_loss / train_total
        train_acc = train_correct / train_total

        # 검증 모드
        model.eval()

        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)

                outputs = model(x_batch)
                loss = criterion(outputs, y_batch)

                val_loss += loss.item() * x_batch.size(0)
                _, predicted = torch.max(outputs, dim=1)

                val_total += y_batch.size(0)
                val_correct += (predicted == y_batch).sum().item()

        val_loss = val_loss / val_total
        val_acc = val_correct / val_total

        history['loss'].append(train_loss)
        history['accuracy'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)

        print(f'Epoch [{epoch + 1:02d} / {epochs}] '
              f'loss:{train_loss:.4f}, acc:{train_acc:.4f}] '
              f'val_loss:{val_loss:.4f}, val_acc:{val_acc:.4f}] '
        )

    return history

def evaluate_model(model, test_loader):
    model = model.to(device)
    model.eval()
    criterion = nn.CrossEntropyLoss()

    test_loss = 0.0
    test_correct = 0
    test_total = 0

    with torch.no_grad():
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        outputs = model(x_batch)
        loss = criterion(outputs, y_batch)

        test_loss += loss.item() * x_batch.size(0)
        _, predicted = torch.max(outputs, dim=1)

        test_total += y_batch.size(0)
        test_correct += (predicted == y_batch).sum().item()

    test_loss = test_loss / test_total
    test_acc = test_correct / test_total
    return test_loss, test_acc

# 성능 시각화 함수
def plot_history(history, title):
    # Accuracy 시각화
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(history['accuracy'], 'b-', label='acc')
    plt.plot(history['val_accuracy'], 'r--', label='val acc')
    plt.xlabel('epoch')
    plt.title(title + ' - Accuracy')
    plt.legend()
    # Loss 시각화
    plt.subplot(1, 2, 2)
    plt.plot(history['loss'], 'b-', label='loss')
    plt.plot(history['val_loss'], 'r--', label='val loss')
    plt.xlabel('epoch')
    plt.title('Loss')
    plt.legend()

    plt.show()

print('\nConvDenseModel -----')
model1 = ConvDenseModel()
count_params(model1)    # 2,008,234
history1 = train_model(model1, train_loader, val_loader, epochs=10)
loss1, acc1 = evaluate_model(model1, test_loader)
print(f'[ConvDenseModel] test loss:{loss1:.4f}, test acc:{acc1:.4f}' )

print('\nConvPoolingDenseModel -----')
model2 = ConvPoolingDenseModel()
count_params(model2)    # 29,866
history2 = train_model(model2, train_loader, val_loader, epochs=10)
loss2, acc2 = evaluate_model(model2, test_loader)
print(f'[ConvPoolingDenseModel] test loss:{loss2:.4f}, test acc:{acc2:.4f}' )

print('\nVGGStyleModel -----')
model3 = VGGStyleModel()
count_params(model3)    # 5,240,842
history3 = train_model(model3, train_loader, val_loader, epochs=10)
loss3, acc3 = evaluate_model(model3, test_loader)
print(f'[ConvPoolingDenseModel] test loss:{loss3:.4f}, test acc:{acc3:.4f}' )

print('최종 성능 비교 ~~~~')
results = {
    ['Conv + Dense', loss1, acc1],
    ['Conv + Dense + Pooling', loss2, acc2],
    ['VGG Style', loss3, acc3]
}

for name, loss, acc in results:
    print(f'{name:25s} | loss:{loss:.4f} | acc:{acc:.4f}')