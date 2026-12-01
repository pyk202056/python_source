# 데이터 증강을 "Online Augmentation(실시간 데이터 증강)"과
# "Offline Augmentation(실제 데이터 증가)"으로 구분하여 실습해 보겠다.
# 임의의 이미지 3개를 읽어 동일한 데이터 증강 기법을 적용하되,
# 두 방식에서 데이터 개수가 어떻게 달라지는지 비교하는 예제.

# 별도의 이미지 파일을 준비하지 않도록 CIFAR-10 데이터셋에서 임의의 이미지 3개를 선택하겠다.
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'   # OpenMP 런타임 중복 우회

import random
import tempfile
import torch
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import datasets, transforms
from torch.utils.data import Dataset, DataLoader

random.seed(42)
torch.manual_seed(42)

# 이미지 저장 경로
IMAGE_DIR = "./images"

# 이미지 파일명과 클래스 이름
IMAGE_FILES = ["a.png", "b.png", "c.png"]
CLASSES = ["dog", "cat", "car"]

images = []
labels = []

# 이미지 크기를 동일하게 변경하기 위한 전처리
resize_transform = transforms.Resize((224, 224))

# 이미지 파일 읽기
for label, file_name in enumerate(IMAGE_FILES):
    file_path = os.path.join(IMAGE_DIR, file_name)

    # PIL Image 형태로 읽기 및 RGB 이미지로 변환
    with Image.open(file_path) as img:
        image = img.convert("RGB")

    # 모든 이미지 크기를 동일하게 변경
    image = resize_transform(image)

    images.append(image)
    labels.append(label)

print("원본 이미지 개수:", len(images))
print("정답 레이블:", labels)
print("클래스 이름:", [CLASSES[label] for label in labels])

# 원본 이미지 시각화
fig, axes = plt.subplots(1, 3, figsize=(9, 3))

for i in range(3):
    axes[i].imshow(images[i])
    axes[i].set_title(CLASSES[labels[i]])
    axes[i].axis("off")

fig.suptitle("Original Images", fontsize=15)
plt.tight_layout()
plt.show()


# 실습 1. Online Augmentation
# 원본 데이터 개수는 유지하면서 이미지를 읽을 때마다 변형하는 방식이다.
print("\n실습 1. Online Augmentation ==========")
# 개별 데이터 증강 기법 확인 : 먼저 회전, 이동, 반전, 크기, 밝기 조절을 각각 적용해 보겠다.

augmentation_list = [
    ("Original", transforms.Lambda(lambda x: x)),

    # 회전 : -30도 ~ +30도
    ("Rotation", transforms.RandomRotation(degrees=30)),

    # 이동 : 가로, 세로 최대 20%
    ("Translation", transforms.RandomAffine(degrees=0, translate=(0.2, 0.2))),

    # 좌우 반전 : 100% 확률
    ("Flip", transforms.RandomHorizontalFlip(p=1.0)),

    # 확대 및 축소 : 0.7배 ~ 1.3배
    ("Scale", transforms.RandomAffine(degrees=0, scale=(0.7, 1.3))),

    # 밝기 변경 : 0.5배 ~ 1.5배
    ("Brightness", transforms.ColorJitter(brightness=0.5))
]

fig, axes = plt.subplots(3, 6, figsize=(15, 8))

for i in range(3):
    for j, (name, transform) in enumerate(augmentation_list):
        # 원본 이미지에 각각의 변환 적용
        augmented_image = transform(images[i])

        ax = axes[i, j]
        ax.imshow(augmented_image)
        ax.set_title(name)
        ax.axis("off")

        # 이미지 아래에 정답 레이블 표시
        ax.text(
            0.5, -0.15, CLASSES[labels[i]], 
            fontsize=10, ha="center",transform=ax.transAxes
        )

fig.suptitle("Individual Augmentation Techniques", fontsize=15)
fig.subplots_adjust(hspace=0.4, wspace=0.2)
plt.show()

print("원본 이미지 개수:", len(images))  # 3

# ------------------------------------------------------------
# 여러 데이터 증강 기법을 Compose()로 묶어서 적용
# Online과 Offline Augmentation에서 공통으로 사용할 전처리 객체
# PIL Image 형태를 유지하기 위해 ToTensor()는 포함하지 않는다.
augmentation_transform = transforms.Compose([
    transforms.RandomRotation(degrees=30),

    transforms.RandomAffine(
        degrees=0, translate=(0.2, 0.2), scale=(0.7, 1.3)
    ),

    transforms.RandomHorizontalFlip(p=0.5),
    transforms.ColorJitter(brightness=0.5)
])

# Online Augmentation에서는 모델 입력을 위해 Tensor로 변환
online_transform = transforms.Compose([
    augmentation_transform, transforms.ToTensor()
])

# 사용자 정의 Dataset 클래스 : 데이터를 읽을 때마다 데이터 증강을 적용한다.
class CustomImageDataset(Dataset):
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        # 원본 데이터는 변경하지 않고 읽을 때마다 변형
        if self.transform is not None:
            image = self.transform(image)

        # 이미지의 형태는 변하지만 정답 레이블은 그대로 유지
        return image, label


# Online Augmentation Dataset 생성
online_dataset = CustomImageDataset(
    images=images, labels=labels, transform=online_transform
)

online_loader = DataLoader(
    online_dataset, batch_size=3, shuffle=False
)
print("증강 전 데이터 개수:", len(images))          # 3
print("Online 증강 후 데이터 개수:", len(online_dataset))  # 3

# 같은 데이터를 반복해서 읽을 때마다 변형되는지 확인
# 첫 번째 열에는 원본 이미지, 나머지 열에는 증강 이미지 표시
AUGMENT_COUNT = 5

fig, axes = plt.subplots(3, AUGMENT_COUNT + 1, figsize=(15, 8))

for i in range(len(images)):
    # 첫 번째 열 : 원본 이미지
    axes[i, 0].imshow(images[i])
    axes[i, 0].set_title("Original")
    axes[i, 0].axis("off")

    # 동일한 인덱스의 이미지를 5번 반복해서 읽기
    for j in range(1, AUGMENT_COUNT + 1):
        # __getitem__()이 호출될 때마다 데이터 증강 적용
        image, label = online_dataset[i]

        ax = axes[i, j]
        ax.imshow(image.permute(1, 2, 0))
        ax.set_title(f"Read {j}")
        ax.axis("off")

        ax.text(
            0.5, -0.15, CLASSES[label],
            fontsize=10, ha="center", transform=ax.transAxes
        )

fig.suptitle("Online Augmentation : 3 Images", fontsize=15)
fig.subplots_adjust(hspace=0.4, wspace=0.2)
plt.show()

# 화면에는 원본과 여러 변형 이미지가 출력되지만
# 실제 Dataset의 데이터 개수는 여전히 3개이다.
print("Online Dataset 개수:", len(online_dataset))  # 3


# 실습 2. Offline Augmentation
# 원본 이미지에서 새로운 이미지를 생성하여 실제 데이터 개수를 증가시키는 방식이다.
# 원본 이미지 3개에 각각 5개의 증강 이미지를 생성하겠다.
print("\n 실습 2. Offline Augmentation ==========")

# 증강 이미지 저장 경로
BASE_DIR = "./augmented_data"
os.makedirs(BASE_DIR, exist_ok=True)

# 반복 실행 시 이전에 생성한 이미지가 포함되지 않도록
# 실행할 때마다 새로운 저장 폴더 생성
SAVE_DIR = tempfile.mkdtemp(prefix="run_", dir=BASE_DIR)
print("증강 이미지 저장 경로:", SAVE_DIR)

# 파일 저장을 위해 PIL Image 형태 유지
# Online Augmentation과 동일한 데이터 증강 기법 사용
offline_transform = augmentation_transform

# 원본 이미지 1개당 생성할 증강 이미지 개수
AUGMENT_COUNT = 5

for i in range(len(images)):
    image = images[i]
    label = labels[i]
    class_name = CLASSES[label]

    # 클래스별 폴더 생성
    class_dir = os.path.join(SAVE_DIR, class_name)
    os.makedirs(class_dir, exist_ok=True)

    # 원본 이미지 저장
    image.save(
        os.path.join(class_dir, f"image_{i}_original.png")
    )

    # 증강 이미지 5개 생성 및 저장
    for j in range(AUGMENT_COUNT):
        # 매번 원본 이미지로부터 새로운 증강 이미지 생성
        augmented_image = offline_transform(image)

        file_name = f"image_{i}_aug_{j + 1}.png"
        file_path = os.path.join(class_dir, file_name)

        augmented_image.save(file_path)
        print("저장 완료:", file_path)

print("이미지 증강 및 저장 완료")


# 저장된 원본 이미지 및 증강 이미지 읽기
# ImageFolder는 폴더 이름을 기준으로 정답 레이블을 자동 부여한다.
offline_dataset = datasets.ImageFolder(
    root=SAVE_DIR, transform=transforms.ToTensor()
)
print("전체 데이터 개수:", len(offline_dataset))  # 18
print("클래스 이름:", offline_dataset.classes)
print("클래스 인덱스:", offline_dataset.class_to_idx)
print("정답 레이블:", offline_dataset.targets)

offline_loader = DataLoader(offline_dataset, batch_size=3,shuffle=True)

# 저장된 전체 이미지 시각화 : 데이터 개수가 변경되어도 시각화할 수 있도록 행과 열 계산
cols = AUGMENT_COUNT + 1
rows = (len(offline_dataset) + cols - 1) // cols

fig, axes = plt.subplots(
    rows, cols, figsize=(15, rows * 2.5), squeeze=False
)

for i in range(len(offline_dataset)):
    image, label = offline_dataset[i]
    ax = axes[i // cols, i % cols]
    ax.imshow(image.permute(1, 2, 0))
    ax.set_title(offline_dataset.classes[label])
    ax.axis("off")

# 사용하지 않는 subplot 숨기기
for i in range(len(offline_dataset), rows * cols):
    axes[i // cols, i % cols].axis("off")

fig.suptitle(
    f"Offline Augmentation : {len(offline_dataset)} Images", fontsize=15
)

plt.tight_layout()
plt.show()
print("증강 전 데이터 개수:", len(images))           # 3
print("증강 후 데이터 개수:", len(offline_dataset))  # 18

# Online Augmentation과 Offline Augmentation 결과 비교
print("\n데이터 증강 결과 비교 ==========")
print("원본 데이터 개수:", len(images))
print("Online Augmentation 데이터 개수:", len(online_dataset))
print("Offline Augmentation 데이터 개수:", len(offline_dataset))

print("Offline에서 추가 생성된 데이터 개수:",len(offline_dataset) - len(images))
print("Offline 데이터 증가 배수:",len(offline_dataset) / len(images))