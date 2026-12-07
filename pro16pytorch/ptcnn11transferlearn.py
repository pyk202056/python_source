# 전이학습(Transfer Learning)은 대규모 데이터로 미리 학습된 모델의 지식(가중치·특징)을 가져와,
# 데이터가 적거나 다른 관련 작업에 재활용해 성능을 높이고 학습 시간을 줄이는 머신러닝·딥러닝 기법
# 데이터 부족 해결, 시간과 비용 절감, 과적합 완화 ...

# BaseModel(Backbone)
# : MobileNetV2의 표준사전학습(ImageNet) 입력은 (224,224,3) 크기의 RGB이미지이며,
# 출력(정답) 레이블은 1,000개의 ImageNet 클래스(0~999번 인덱스)

# 학습 대상 데이터 :
# EuroSAT은 위성 영상을 기반으로 구축된 토지 피복 및 토지 이용(LULC) 분류용 데이터셋.
# 총 27,000개의 레이블링·지오레퍼런싱된 64×64 픽셀 패치로 구성되어 있으며, 10개 클래스.

# Feature Extraction : MobileNetV2는 특징 추출기(Conv+Pooling)로만 사용. 학습에 참여 안함.
#                    : 분류기는(FCLayer) EuroSAT dataset으로 학습에 참여함.
# 실습 순서 : 전이학습 -> 미세조정

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

import matplotlib.pyplot as plt
import random
import numpy as np


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("사용 장치:", device)

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)

# 이미지 전처리 : 데이터 증강
IMG_SIZE = 160

# train에서는 랜덤 증강 O
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    # ImageNet에서 사용한 평균 / 표준편차로 RGB 채널별 정규화
])

# validation / test에서는 랜덤 증강 X
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

train_full_dataset = datasets.EuroSAT(root='./data', download=True, transform=train_transform)
eval_full_dataset = datasets.EuroSAT(root='./data', download=False, transform=eval_transform)

class_names = train_full_dataset.classes
num_classes = len(class_names)
print('\n전체 이미지 수 : ', len(train_full_dataset))  # 27000
print('클래스 수 : ', num_classes)   # 10
print('클래스 이름 : ')    # 0 : AnnualCrop ...
for i, name in enumerate(class_names):
    print(i, ':', name)

# 이미지 한 장 시각화
img, label = eval_full_dataset[0]
# 역정규화 :  x * std + mean
mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
img = img * std + mean
img = img.clamp(0, 1)  # 픽셀값을 0 ~ 1 사이로 범위 제한
print('image shape : ', img.shape)         # torch.Size([3, 160, 160])
print('label : ', label)                   # 0
print('class name : ', class_names[label]) # AnnualCrop

plt.figure(figsize=(3, 3))
plt.imshow(img.permute(1, 2, 0))   # CHW -> HWC
plt.title(class_names[label])
plt.axis('off')
plt.show()

# Train / Validation / Test로 분리  (7 : 1.5 : 1.5)
total_size = len(train_full_dataset)
train_size = int(total_size * 0.70)
val_size = int(total_size * 0.15)
test_size = (total_size - train_size - val_size)
generator = torch.Generator().manual_seed(42)

indices = torch.randperm(total_size, generator=generator).tolist()
train_indices = indices[:train_size]   # train index
val_indices = indices[train_size:train_size + val_size]   # validation index
test_indices = indices[train_size + val_size:]   # validation index

# train에는 증강 적용
train_dataset = Subset(train_full_dataset, train_indices)   # dataset의 특정 부분 집합으로 지정
# validation / test에는 증강 적용 X
val_dataset = Subset(eval_full_dataset, val_indices)
test_dataset = Subset(eval_full_dataset, test_indices)
print('train 데이터 수 : ', len(train_dataset))     # 18900
print('validation 데이터 수 : ', len(val_dataset))  # 4050
print('test 데이터 수 : ', len(test_dataset))       # 4050

# DataLoader 생성
BATCH_SIZE = 32
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# batch shape 확인
images, labels = next(iter(train_loader))
print('image batch shape : ', images.shape)   # torch.Size([32, 3, 160, 160]
print('label batch shape : ', labels.shape)   # torch.Size([32])

# 이미 학습된 성능 좋은 Basemodel(MobileNetV2 - ImageNet 1000개 클래스로 학습됨) 불러오기
weights = MobileNet_V2_Weights.DEFAULT   # 미리 학습된 가중치를 사용해 전이학습에 사용할 예정
model = mobilenet_v2(weights=weights)
# print('\n기존 MobileNetV2 : ', model)
print('\n기존 MobileNetV2 : ', model.classifier)  # Linear(in_features=1280, out_features=1000...

# 전이학습을 위해 출력층 변경
# ImageNet Linear(in_features=1280, out_features=1000) ==> EuroSAT Linear(1280, out_features=10)
model.classifier[1] = nn.Linear(model.last_channel, num_classes)
model = model.to(device)
print('\변경된 MobileNetV2 : ', model.classifier)  # Linear(in_features=1280, out_features=10...

# 모델 특징 벡터 크기 확인
model.eval()
with torch.no_grad():
    sample = images.to(device)
    features = model.features(sample)  # classifire에 들어가기 전 feature-map
    print('\nfeatures shape : ', features.shape)  # torch.Size([32, 1280, 5, 5])

    # GAP (Global Average Pooling)
    gap = nn.AdaptiveAvgPool2d((1, 1))
    # Flatten하기 전  각 특성맵의 평균을 추출해 벡터화. 예)공간축(5 * 5)을 평균내어 채널 축만 남긴다.
    # (5 * 5, 1280) -> (1280) : 25개 셀에 있는 값들을 평균내어서 1280 벡터 하나로 요약.
    # 이렇게 하면 '이미지 당 고정길이벡터(1280)를 얻을 수 있어 분류기에 넣기가 쉽다.
    # 입력:(32, 160, 160, 3) => MobileNetV2:(32, 5, 5, 1280) => GAP:(32, 1280)
    features = gap(features)
    features = torch.flatten(features, start_dim=1)
    print('GAP 이후 shapoe : ', features.shape)   # torch.Size([32, 1280])

# 손실 함수
criterion = nn.CrossEntropyLoss()

# 학습 함수
def train_one_epoch(model, loader, optimizer):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim = 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    avg_acc = correct / total
    return avg_loss, avg_acc

# 평가 함수
def evaluate(model, loader):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim = 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    avg_loss = total_loss / total
    avg_acc = correct / total
    return avg_loss, avg_acc

# Transfer Learning
# BaseModel의 기존 특징 추출기는 그대로 사용하고, 분류기만 학습한다.

# features 전체 동결
for param in model.features.parameters():
    param.requires_grad = False

# classifier는 학습
for param in model.classifier.parameters():
    param.requires_grad = True

# 전체 parameters / 학습 가능 parameters 확인
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('전체 parameters : ', total_params)           # 2,236,682
print('학습 가능 parameters : ', trainable_params)  # 12,810

optimizer = optim.Adam(model.classifier.parameters(), lr=0.001)

# Transfer Learning 학습 설정 변수
EPOCHS_TRANSFER = 10

transfer_history = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}
best_val_acc = 0.0

# checkpoint 저장 폴더 생성
os.makedirs('./checkpoint', exist_ok=True)
TRANSFER_PATH = os.path.join('./checkpoint/', 'euro_best.pth')

# 전이학습 시작 ~~~~~~~~~~~~~~~~~~~
for epoch in range(EPOCHS_TRANSFER):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer)
    val_loss, val_acc = evaluate(model, val_loader)

    transfer_history['train_loss'].append(train_loss)
    transfer_history['train_acc'].append(train_acc)
    transfer_history['val_loss'].append(val_loss)
    transfer_history['val_acc'].append(val_acc)
    print(f'Epoch [{epoch + 1} / {EPOCHS_TRANSFER}] '
            f'train loss:{train_loss:.4f}, '
            f'train acc:{train_acc:.4f}, '
            f'val loss:{val_loss:.4f}, '
            f'val acc:{val_acc:.4f}'
    )

    # 가장 좋은 모델 저장
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), TRANSFER_PATH)
        print('  -> Transfer best model 저장')

# 가장 좋았던 Transfer Learning 모델 불러오기
model.load_state_dict(torch.load(TRANSFER_PATH, map_location=device))
print('가장 좋은 모델 읽기 성공')
print(f'Best validation accuracy : {best_val_acc:.4f}')

# 미세조정(Fine Tuning) - 이미지 특징 추출 영역(Backbone의 뒤쪽)의 일부를 다시 학습함
# 이미 대규모 데이터로 학습된 사전학습모델의 가중치 일부 또는 전체를 새로운 작업과 데이터에 맞게 추가학습해 성능을 올리는 전이학습 기법
# 앞쪽 레이어 : 선, 모서리, 색 등의 일반적인 특징이 학습됨
# 뒤쪽 레이어 : 좀 더 복잡하고 구체적인 이미지 특징이 학습됨 <- EuroSAT 데이터에 맞게 조금 수정
print('MobileNetV2의  feature block 수 : ', len(model.features))    # 19

# 현재 features는 전체 동결 : 마지막 3개의 block만 학습 가능하게 변경
for block in model.features[-3:]:
    for param in block.parameters():
        param.requires_grad = True

# classifire는 계속 학습이 가능하도록 동결 해제
for param in model.classifier.parameters():
    param.requires_grad = True

# 미세조정 학습 파라미터 확인
trainable_params_ft = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('미세조정 학습 파라미터 수 확인 : ', trainable_params_ft)

# Fine Tuning optimizer : 이미 학습된 weight를 너무 크게 변경하지 않도록 학습률을 매우 적게 준다.
optimizer_ft = optim.Adam(filter(lambda p:p.requires_grad, model.parameters()), lr=0.00001)

# File Tuning 학습 설정 변수
EPOCHS_FINETUNE = 10

finetune_history = {'train_loss':[], 'train_acc':[], 'val_loss':[], 'val_acc':[]}
best_val_acc_ft = 0.0

# checkpoint 저장 폴더 생성
FINETUNE_PATH = os.path.join('./checkpoint/', 'euro_finetune_best.pth')

for epoch in range(EPOCHS_FINETUNE):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer_ft)
    val_loss, val_acc = evaluate(model, val_loader)

    finetune_history['train_loss'].append(train_loss)
    finetune_history['train_acc'].append(train_acc)
    finetune_history['val_loss'].append(val_loss)
    finetune_history['val_acc'].append(val_acc)
    print(f'Epoch [{epoch + 1} / {EPOCHS_FINETUNE}] '
            f'train loss:{train_loss:.4f}, '
            f'train acc:{train_acc:.4f}, '
            f'val loss:{val_loss:.4f}, '
            f'val acc:{val_acc:.4f}'
    )

    # 가장 좋은 모델 저장
    if val_acc > best_val_acc_ft:
        best_val_acc_ft = val_acc
        torch.save(model.state_dict(), FINETUNE_PATH)
        print('  -> Fine Tuning best model 저장')

# 가장 좋았던 Fine Tuning 모델 불러오기
model.load_state_dict(torch.load(FINETUNE_PATH, map_location=device))
print('가장 좋은 모델 읽기 성공')
print(f'Best validation accuracy : {best_val_acc_ft:.4f}')

# Test 데이터로 최종 평가
# Train ->모델 학습, Validation -> 모델 선택, Test -> 최종 평가
test_loss, test_acc = evaluate(model, test_loader)
print('최종 Test 결과')
print(f'Test loss : {test_loss:.4f}')
print(f'Test acc : {test_acc:.4f}')
print(f'Test acc % : {test_acc * 100:.2f}%')

# 전이학습 + 미세조정 결과 연결
train_acc = (transfer_history['train_acc'] + finetune_history['train_acc'])
val_acc = (transfer_history['val_acc'] + finetune_history['val_acc'])
train_loss = (transfer_history['train_loss'] + finetune_history['train_loss'])
val_loss = (transfer_history['val_loss'] + finetune_history['val_loss'])
epochs = range(1, len(train_acc) + 1)

fine_tune_start = (EPOCHS_TRANSFER + 0.5)

# 시각화 : Transfer Learning -> Fine Tuning
plt.figure(figsize=(12, 5))
# Accuracy 그래프
plt.subplot(1, 2, 1)
plt.plot(epochs, train_acc, marker='o', label='train accuracy')
plt.plot(epochs, val_acc, marker='s', label='val accuracy')
plt.axvline(x=fine_tune_start, linestyle='--', label='fine_tune_start')
plt.title('Transfer Learning -> Fine Tuning Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

# Loss 그래프
plt.subplot(1, 2, 2)
plt.plot(epochs, train_loss, marker='o', label='train loss')
plt.plot(epochs, val_loss, marker='s', label='val loss')
plt.axvline(x=fine_tune_start, linestyle='--', label='fine_tune_start')
plt.title('Transfer Learning -> Fine Tuning Loss')
plt.xlabel('Epoch')
plt.ylabel('loss')
plt.legend()

plt.show()

# Test 이미지 예측 결과 확인
model.eval()

mean = np.array([0.485, 0.456, 0.406])
std = np.array([0.229, 0.224, 0.225])

plt.figure(figsize=(15, 7))
for i in range(10):
    img_tensor, true_label = test_dataset[i]
    input_tensor = (img_tensor.unsqueeze(0).to(device))   # (3, 160, 160) -> (1,3,160, 160)
    with torch.no_grad():
        outputs = model(input_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = (probs.argmax(dim=1).item())
        pred_prob = (probs[0, pred_class].item())

    # 화면 출력을 위한 이미지 복원
    img_np = (img_tensor.permute(1, 2, 0).numpy())
    # 정규화 역변환
    img_np = (img_np * std + mean)
    img_np = np.clip(img_np, 0, 1)
    true_name = class_names[true_label]
    pred_name = class_names[pred_class]

    # 예측이 맞으면 검정, 틀리면 빨강
    title_color = ('black' if pred_class == true_label else 'red')
    plt.subplot(2, 5, i + 1)
    plt.imshow(img_np)
    plt.title(
        f'pred:{pred_name}\n'
        f'actual:{true_name}\n'
        f'prob:{pred_prob * 100:.1f}\n', color=title_color, fontsize=8
    )
    plt.axis('off')

plt.tight_layout()
plt.show()

# 최종 모델 저장
FINAL_MODEL_PATH = 'euro_tl_ft_model.pth'
torch.save(model.state_dict(), FINAL_MODEL_PATH)