# Commented out IPython magic to ensure Python compatibility.
# tf_flowers는 TensorFlow Datasets에서 제공하는 이미지 분류용 꽃 사진 데이터셋으로,
# 총 3,670장의 이미지와 5개 클래스로 구성되어 있다.
# 주요 사양 ---------
# - 클래스(5종): daisy,dandelion,roses, sunflowers, tulips
# - 데이터 분할: 기본 train 스플릿에 3,670개 샘플 포함(별도 test/val 스플릿이 없으므로 직접 나누어 사용)
# - 이미지 형태: uint8 타입의 가변 크기 컬러 이미지(shape=(None, None, 3)), 레이블은 int64 (num_classes=5)

# Backbone : MobileNetV2로 전이학습, 미세조정

# %pip install importlib_resources

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

import matplotlib.pyplot as plt
import random
import numpy as np
import tensorflow_datasets as tfds
from PIL import Image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("사용 장치:", device)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# flowers dataset 로딩
import tensorflow_datasets as tfds

(train_tfds, val_tfds), ds_info = tfds.load(
    'tf_flowers',
    split=['train[:80%]', 'train[80%:]'],
    shuffle_files=True,
    as_supervised=True,
    with_info=True
)

#  샘플로 데이터 확인
for image, label in train_tfds.take(1):
    print('원본 이미지 타입 : ', type(image))
    print('원본 label 타입 : ', type(label), ' ', label.numpy())
    print('원본 이미지 shape : ', type(image.shape))

# 클래스 정보 확인
class_names = ds_info.features['label'].names
num_classes = ds_info.features['label'].num_classes
print('클래스 이름 : ', class_names)  # ['dandelion', 'daisy', 'tulips', 'sunflowers', 'roses']
print('클래스 갯수 : ', num_classes)  # 5

print('train 갯수 : ', ds_info.splits['train'].num_examples)    # 3670
print('실제 train split 80% : ', int(ds_info.splits['train'].num_examples * 0.8))  # 2936
print('실제 val split 80% : ', int(ds_info.splits['train'].num_examples * 0.2))    # 734

# Dataset 파생클래스 클래스 정의
class FlowersTfdsDataset(Dataset):
    def __init__(self, tf_dataset, transform=None):
        super().__init__()

        self.samples = list(tfds.as_numpy(tf_dataset))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image, label = self.samples[idx]   # idx 번째 이미지와 라벨 읽기

        image = Image.fromarray(image)
        if self.transform is not None:
            image = self.transform(image)

        label = torch.tensor(label, dtype=torch.long)  # CrossEntropyLoss는 label이 long tensor type
        return image, label

# 이미지 전처리 정의
IMG_SIZE = 160
BATCH_SIZE = 32

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# DataSet 생성
train_dataset = FlowersTfdsDataset(train_tfds, transform=train_transform)
val_dataset = FlowersTfdsDataset(val_tfds, transform=train_transform)
print('train_dataset 갯수:', len(train_dataset))   # 2936
print('val_dataset 갯수:', len(val_dataset))       # 734

# 전처리 결과 확인
sample_img, sample_label = train_dataset[0]
print('전처리 후 이미지 dtype : ', sample_img.dtype)
print('전처리 후 이미지 shape : ', sample_img.shape)   # torch.Size([3, 160, 160])
print('전처리 후 이미지 min/max : ', float(sample_img.min()), float(sample_img.max()))  # -1.9809060 2.4657080
print('전처리 후 label : ', sample_label.item(), ' ', class_names[sample_label.item()]) # 1  daisy

# DataLoader 생성
train_loader = DataLoader(
    dataset=train_dataset, batch_size=BATCH_SIZE, shuffle=True
)

val_loader = DataLoader(
    dataset=val_dataset, batch_size=BATCH_SIZE, shuffle=False
)

images_batch, labels_batch = next(iter(train_loader))
print('입력 배치 shape : ', images_batch.shape)   # torch.Size([32, 3, 160, 160])
print('라벨 배치 shape : ', labels_batch.shape)   # torch.Size([32])

# Basemodel : MobileNetV2 객체 생성
weights = MobileNet_V2_Weights.DEFAULT
model = mobilenet_v2(weights=weights)
print('생성된 기존 classifier : ', model.classifier)  # (1): Linear(in_features=1280, out_features=1000, bias=True)

# MobileNetV2의 마지막 classifier 교체
model.classifier[1] = nn.Linear(model.last_channel, num_classes)
print('변경된 classifier : ', model.classifier)   # (1): Linear(in_features=1280, out_features=5, bias=True)

model = model.to(device)

# 특징맵 shape 확인
model.eval()

with torch.no_grad():
    sample_batch = images_batch.to(device)
    feature_batch = model.features(sample_batch)

print('입력 배치 shape : ', sample_batch.shape)     # torch.Size([32, 3, 160, 160])
print('특징맵 배치 shape : ', feature_batch.shape)  # torch.Size([32, 1280, 5, 5])

# 전이학습 : backbone은 동결(model.features), 변경된 model.classifier는 학습
for param in model.features.parameters():
    param.requires_grad = False

for param in model.classifier.parameters():
    param.requires_grad = True

# 전체 parameters / 학습 가능 parameters 확인
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('전체 parameters : ', total_params)           # 2,230,277
print('학습 가능 parameters : ', trainable_params)  # 6,405

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(filter(lambda p:p.requires_grad, model.classifier.parameters()), lr=1e-3)  # 0.001

# 학습 함수
def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    running_correct = 0
    total = 0

    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        running_loss += loss.item() * batch_size

        preds = torch.argmax(logits, dim=1)
        running_correct += (preds == labels).sum().item()
        total += batch_size

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    return epoch_loss, epoch_acc

def evaluate(model, dataloader, criterion, device):
    model.eval()

    running_loss = 0.0
    running_correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size

            preds = torch.argmax(logits, dim=1)
            running_correct += (preds == labels).sum().item()
            total += batch_size

    epoch_loss = running_loss / total
    epoch_acc = running_correct / total
    return epoch_loss, epoch_acc

# fit 함수 정의
def fit(model, train_loader, val_loader, criterion, optimizer, device, epochs, initial_epoch=0, scheduler=None):
    history = {
        'loss':[], 'accuracy':[],'val_loss':[], 'val_accuracy':[]
    }

    for epoch in range(initial_epoch, initial_epoch + epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        history['loss'].append(train_loss)
        history['accuracy'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_accuracy'].append(val_acc)

        if scheduler is not None:
            scheduler.step(val_loss)    # loss를 기반으로 학습률 감소

        print(
            f'Epoch [{epoch + 1}] '
            f'loss:{train_loss:.4f}, acc:{train_acc:.4f}, val_loss:{val_loss:.4f}, val_acc:{val_acc:.4f}'
        )

    return history

print('\n전이학습 실행 -----------')
EPOCHS_TRANSFER = 5

history = fit(
    model, train_loader, val_loader, criterion, optimizer, device, epochs=EPOCHS_TRANSFER
)

# 전이학습 후 검증 평가
loss, acc = evaluate(model, val_loader, criterion, device)
print(f'전이학습 후 validation loss:{loss:.4f}, acc:{acc:.4f}')

print('\n미세조정 --------------')
print('MobileNetV2 feature block 수 : ', len(model.features))   # 19

# 먼저 features 전체를 학습 가능하도록 열어 둠
for param in model.features.parameters():
    param.requires_grad = True

fine_tune_at = 14   # 앞쪽(0 ~ 13) 블럭은 동결, 14번 이후 블럭은 학습에 참여
for param in model.features[:fine_tune_at].parameters():
    param.requires_grad = False   # 동결

# classifier 는 학습에 모두 참여
for param in model.classifier.parameters():
    param.requires_grad = True

# 미세조정에서 학습 가능 parameters 확인
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('전체 parameters : ', total_params)           # 2,230,277
print('학습 가능 parameters : ', trainable_params)  # 1687749

optimizer_ft = optim.Adam(filter(lambda p:p.requires_grad, model.classifier.parameters()), lr=1e-6)  # 0.000001
scheduler_ft = optim.lr_scheduler.ReduceLROnPlateau(  # 모델의 성능이 일정시간 개선되지 않으면 학습률을 자동으로 감소
    optimizer_ft,   # 학습률 조정 옵티마이저
    mode='min',     # 관찰값이 작아질수록 개선된 것으로 판단
    factor=0.5,     # 기존 학습률에 0.5를 곱합(50% 감소)
    patience=2      # 성능이 개선되지 않는 에포크를 2회까지 허용
)

# 미세 조정 실행
EPOCH_FINETUNE = 5

history_ft = fit(
    model, train_loader, val_loader, criterion, optimizer_ft,
    device, epochs=EPOCH_FINETUNE, scheduler=scheduler_ft
)

# 미세조정 후 검증 평가
loss, acc = evaluate(model, val_loader, criterion, device)
print(f'미세조정 후 validation loss:{loss:.4f}, acc:{acc:.4f}')

# 검증 데이터에서 이미지 batch 1개 추출 후 예측
model.eval()

sample_images, sample_labels = next(iter(val_loader))
sample_images_device = sample_images.to(device)

with torch.no_grad():
    logits = model(sample_images_device)
    pred_probs = torch.softmax(logits, dim=1)
    pred_classes = torch.argmax(pred_probs, dim=1)

print('예측 확률 : ', pred_probs[:5])
print('예측 클래스 : ', pred_classes[:5])
print('클래스 이름 : ', class_names)

# 예측값과 실제값 출력
pred_classes_cpu = pred_classes.cpu()
sample_labels_cpu = sample_labels.cpu()

for i in range(len(sample_images)):
    predict_index = int(pred_classes_cpu[i])
    actual_index = int(sample_labels_cpu[i])
    predict_name = class_names[predict_index]
    actual_name = class_names[actual_index]
    print(
        f'[{i:02}] pred:{predict_index}({predict_name} | actual:{actual_index}({actual_name})'
    )

# 시각화
# UnNormalize를 통해 원래 색상 범위에 가깝게 복원 (3, H, W) -> (H, W, 3)
def unNormalizeFunc(img_tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    img = img_tensor.cpu() * std + mean   # 역정규화
    img = torch.clamp(img, 0, 1)    # 텐서값을 지정된 최소값과 최대값 사이로 제한하는 함수. 원래의 0~1 범위로 복원
    img = img.permute(1, 2, 0).numpy()   # (C, H, W) -> (H, W, C)
    return img

plt.figure(figsize=(12, 6))
for i in range(10):
    plt.subplot(1, 10, i + 1)
    img = unNormalizeFunc(sample_images[i])
    plt.imshow(img)

    predicted_label = class_names[int(pred_classes_cpu[i])]
    actual_label = class_names[int(sample_labels_cpu[i])]
    color = 'black' if predicted_label == actual_label else 'red'
    plt.title(
        f'pred:{predicted_label}\nactual:{actual_label}', color=color, fontsize=10
    )
    plt.axis('off')

plt.tight_layout()
plt.show()

# 학습 결과 시각화
def concat_hist(h1, h2):
    out = {}
    for key in h1.keys():
        out[key] = h1[key] + h1[key]
    return out

hist_all = concat_hist(history, history_ft)

acc = hist_all['accuracy']
val_acc = hist_all['val_accuracy']
loss = hist_all['loss']
val_loss = hist_all['val_loss']

epochs = range(1, len(acc) + 1)
split_epoch = EPOCHS_TRANSFER

# 시각화 : Transfer Learning -> Fine Tuning
plt.figure(figsize=(12, 5))

# Accuracy 그래프
plt.subplot(1, 2, 1)
plt.plot(epochs, acc, marker='o', label='train accuracy')
plt.plot(epochs, val_acc, marker='s', label='val accuracy')
plt.axvline(split_epoch, linestyle='--', label='fine_tune_start')
plt.title('Transfer Learning -> Fine Tuning Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend(loc='lower right')
# Loss 그래프
plt.subplot(1, 2, 2)
plt.plot(epochs, loss, marker='o', label='train loss')
plt.plot(epochs, val_loss, marker='s', label='val loss')
plt.axvline(split_epoch, linestyle='--', label='fine_tune_start')
plt.title('Transfer Learning -> Fine Tuning Loss')
plt.xlabel('Epoch')
plt.ylabel('loss')
plt.legend(loc='upper right')

plt.tight_layout()
plt.show()

# 모델 저장
torch.save(model.state_dict(), 'flower_best_model.pth')
print('모델 저장 완료')