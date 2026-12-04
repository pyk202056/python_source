# CNN : 개/고양이 고해상도 이미지 분류
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
from sklearn.model_selection import train_test_split
import random
import tensorflow_datasets as tfds
import tensorflow as tf

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

# %pip install importlib_resources    # 모듈 추가 설치

seed = 0
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 1. 데이터 다운로드
(dataset, info) = tfds.load(
    'cats_vs_dogs', with_info=True, as_supervised=True
)

print(dataset)

label_names = info.features['label'].names
total_count = info.splits['train'].num_examples

print('클래스 이름 : ', label_names)   # ['cat', 'dog']
print('dataset key : ', dataset.keys())
print('전체 데이터 수 : ', total_count)   # 23262


# 2. 이미지 확인 및 시각화
for image, label in dataset['train'].take(1):
    print('image shape : ', image.shape)
    print('image dtype : ', image.dtype)
    print('label : ', label.numpy())

    plt.figure(figsize=(3, 3))
    plt.imshow(image)
    plt.title(label_names[label.numpy()])
    plt.axis('off')
    plt.show()

# 3. 이미지 저장 디렉토리 생성
base_dir = "./cats_and_dogs_filtered"

train_dir = os.path.join(base_dir, 'train')
validation_dir = os.path.join(base_dir, 'validation')

train_cats_dir = os.path.join(train_dir, 'cats')
train_dogs_dir = os.path.join(train_dir, 'dogs')

val_cats_dir = os.path.join(validation_dir, 'cats')
val_dogs_dir = os.path.join(validation_dir, 'dogs')

for d in [train_cats_dir, train_dogs_dir, val_cats_dir, val_dogs_dir]:
    os.makedirs(d, exist_ok=True)


# 4. 이미 저장된 데이터가 폴더에 있는지 확인
def count_images_in_folder(folder):
    if not os.path.exists(folder):
        return 0

    valid_exts = ('.jpg', '.jpeg', '.png')

    return len([
        f for f in os.listdir(folder)
        if f.lower().endswith(valid_exts)
    ])

existing_count = (
    count_images_in_folder(train_cats_dir) +
    count_images_in_folder(train_dogs_dir) +
    count_images_in_folder(val_cats_dir) +
    count_images_in_folder(val_dogs_dir)
)
print('저장 작업 전 이미지 수 : ', existing_count)

# 5. 이미지 저장
if existing_count < total_count:
    print('이미지 저장 시작')
    # 실행할 때마다 동일한 train / validation 분리
    split_random = random.Random(seed)

    for idx, (image, label) in enumerate(tfds.as_numpy(dataset['train'])):
        # train / validation (약 8:2)
        if split_random.random() < 0.8:
            save_dir = train_cats_dir if label == 0 else train_dogs_dir
        else:
            save_dir = val_cats_dir if label == 0 else val_dogs_dir

        # 저장 파일 경로
        filename = f'{label_names[label]}_{idx:05d}.jpg'
        save_path = os.path.join(save_dir, filename)

        # 같은 이미지가 다른 분할 폴더에 저장되어 있는지도 확인
        train_class_dir = train_cats_dir if label == 0 else train_dogs_dir
        val_class_dir = val_cats_dir if label == 0 else val_dogs_dir

        # 이미 저장된 이미지는 건너뛰기
        if (os.path.exists(os.path.join(train_class_dir, filename)) or
                os.path.exists(os.path.join(val_class_dir, filename))):
            continue

        # RGB -> BGR 변환
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # 이미지 저장
        if not cv2.imwrite(save_path, image):
            raise IOError(f'이미지 저장 실패 : {save_path}')

        # 저장 진행 상황 확인
        if (idx + 1) % 1000 == 0:
            print(f'{idx + 1} / {total_count} 처리')

    print('이미지 저장 완료')

else:
    print('이미 저장된 파일이 있어요')


# 6. 이미지 저장 결과 확인
train_cat_count = count_images_in_folder(train_cats_dir)
train_dog_count = count_images_in_folder(train_dogs_dir)

val_cat_count = count_images_in_folder(val_cats_dir)
val_dog_count = count_images_in_folder(val_dogs_dir)

train_count = train_cat_count + train_dog_count
val_count = val_cat_count + val_dog_count

existing_count = train_count + val_count

print('\n 이미지 저장 결과 =====')
print('Train Cats : ', train_cat_count)
print('Train Dogs : ', train_dog_count)
print('Validation Cats : ', val_cat_count)
print('Validation Dogs : ', val_dog_count)

print('학습 이미지 수 : ', train_count)
print('검증 이미지 수 : ', val_count)
print('전체 저장 이미지 수 : ', existing_count)

print('원본 데이터 수 : ', total_count)
print('전체 저장 완료 여부 : ', existing_count == total_count)

# 실제 이미지 저장 경로 확인
print('이미지 저장 경로 : ', os.path.abspath(base_dir))

# transforms.Compose 정의 : 데이터 증강 - 데이터는 유지하고, 이미지를 변경
IMG_HEIGHT, IMG_WIDTH = 150, 150
BATCH_SIZE = 128
EPOCHS = 20

train_transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.RandomRotation(degrees=15),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # 최대 10% 평행이동
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ToTensor()
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_HEIGHT, IMG_WIDTH)),
    transforms.ToTensor()
])

# ImageFolder로 dataset 생성 : 폴더명을 기준으로 class label을 자동 생성. 'cats':0, 'dogs':1
train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
val_dataset = datasets.ImageFolder(root=validation_dir, transform=val_transform)
print('class_to_idx : ', train_dataset.class_to_idx)   #  {'cats': 0, 'dogs': 1}

idx_to_name = {v:k for k, v in train_dataset.class_to_idx.items()}
print('idx_to_name : ', idx_to_name)

# DataLoader 생성
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
# num_workers=2  작업프로세스의 갯수를 2로 설정 : 이미지 I/O, 크기 조정, 데이터 증강, 모델학습 등의 속도 증진
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

# DataLoader에서 1개의 batch를 꺼내 증강 이미지 확인
imgs, labels = next(iter(train_loader))
n_show = min(12, imgs.shape[0])   # 출력 샘플 수 (최대 12개)
cols = 6
rows = int(np.ceil(n_show / cols))
plt.figure(figsize = (10, 2 * rows))

for i in range(n_show):
    ax = plt.subplot(rows, cols, i + 1)
    img_np = imgs[i].permute(1, 2, 0).numpy()
    ax.imshow(img_np)
    ax.set_title(idx_to_name[int(labels[i])])
    ax.axis('off')

plt.suptitle('Sample preview train', fontsize=10)
plt.tight_layout()
plt.show()

# CNN 모델 정의
class CatDogCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            # 입력 : (batch, 3, 150, 150)
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),

            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 18 * 18, 512),   # nn.LazyLinear(512)
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(512, 1)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        x = x.squeeze(1)   # (batch, 1) -> (batch)
        return x

model = CatDogCNN().to(device)
print(model)

criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr = 0.001)

# 학습 함수
def train_one_epoch(model, train_loader, criterion, optimizer, device):
    model.train()   # 학습모드 : Dropout이 활성화

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.float().to(device)   # 실수형으로 변환

        optimizer.zero_grad()
        outputs = model(images)  # 순전파
        loss = criterion(outputs, labels)
        loss.backward()   # 역전파
        optimizer.step()

        total_loss += loss.item() * images.size(0)   # batch loss 누적
        probs = torch.sigmoid(outputs)
        preds = (probs >= 0.5).float()
        correct += (preds == labels).sum().item()    # batch 정확도 누적
        total += labels.size(0)

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc

# 평가 함수
def evaluate(model, data_loader, criterion, device):
    model.eval()    # 검증모드 : Dropout이 비활성화

    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.float().to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)   # batch loss 누적
            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).float()
            correct += (preds == labels).sum().item()  # batch 정확도 누적
            total += labels.size(0)

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc

# Checkpoint, EarlyStopping
os.makedirs('checkpoint', exist_ok=True)
best_model_path = "checkpoint/catdog_best.pth"

best_val_acc = 0.0
patience = 5
patience_counter = 0

train_acc_history = []
val_acc_history = []
train_loss_history = []
val_loss_history = []

# 모델 학습 실행
for epoch in range(EPOCHS):
    train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
    val_loss, val_acc = evaluate(model, val_loader, criterion, device)

    train_loss_history.append(train_loss)
    train_acc_history.append(train_acc)
    val_loss_history.append(val_loss)
    val_acc_history.append(val_acc)
    print(f'Epoch [{epoch + 1:03d}/{EPOCHS}] '
        f'train_loss : {train_loss:.4f} '
        f'train_acc : {train_acc:.4f} '
        f'val_loss : {val_loss:.4f} '
        f'val_acc : {val_acc:.4f}'
    )

    # val_accuracy 기준 최고 모델 저장
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        patience_counter = 0
        torch.save(model.state_dict(), best_model_path)
        print(f' -> best 모델 저장 : {best_model_path}')
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print('조기 종료됨 ~~~')
            break

# best model 불러오기
model.load_state_dict(torch.load(best_model_path, map_location=device))
model.to(device)

# test 정확도 확인
val_loss, val_acc = evaluate(model, val_loader, criterion, device)
print(f'test acc : {val_acc:.4f}')     # 0.9040
print(f'test loss : {val_loss:.4f}')   # 0.2641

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

# 검증 이미지 예측 미리보기
preview_loader = DataLoader(val_dataset, batch_size=32, shuffle=True, num_workers=2)

n_each = 6  # cat / dog 각 6개 씩 수집
cats_images = []
dogs_images = []
cats_labels = []
dogs_labels = []

for images, labels in preview_loader:
    for im, lb in zip(images, label):
        if int(lb) == 0 and len(cats_images) < n_each:    # 현재 라벨이 0이고 아직 6장을 다 확보하지 못한 경우
            cats_images.append(im)
            cats_labels.append(lb)
        elif int(lb) == 1 and len(dogs_images) < n_each:
            dogs_images.append(im)
            dogs_labels.append(lb)

        if len(cats_images) >= n_each and len(dogs_images) >= n_each:
            break

    if len(cats_images) >= n_each and len(dogs_images) >= n_each:
            break

model.eval()   # 수집한 이미지 예측

def predict_images(model, image_list, device):
    pass

cats_probs = predict_images(model, cats_images, device)
dogs_probs = predict_images(model, dogs_images, device)

# 예측 모델 시각화
rows, cols = 2, n_each
plt.figure(figsize=(2.5 * cols, 5))
for i in range(n_each):
    # 고양이 행
    ax = plt.subplot(rows, cols, i + 1)
    img_np = cats_images[i].permute(1, 2, 0).numpy()
    ax.imshow(img_np)
    p = cats_probs[i]
    pred_name = "dogs" if p >= 0.5 else "cats"
    ax.set_title(f'True:cats | Pred:{pred_name}\n(p_dog={p:.2f})', fontsize=9)

    # 개 행
    ax = plt.subplot(rows, cols, cols + i + 1)
    img_np = dogs_images[i].permute(1, 2, 0).numpy()
    ax.imshow(img_np)
    p = dogs_probs[i]
    pred_name = "dogs" if p >= 0.5 else "cats"
    ax.set_title(f'True:dogs | Pred:{pred_name}\n(p_dog={p:.2f})', fontsize=9)

plt.suptitle('validation preview cats & dogs',fontsize=10)
plt.tight_layout()
plt.show()