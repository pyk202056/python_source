# 성인 남녀 얼굴 이미지 분류 : 이항분류
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import cv2
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from google.colab import drive

drive.mount("/content/drive")

image_dir = '/content/drive/MyDrive/person_img/'

image_paths = []
labels = []

# 남여 구분 라벨 구하기
for file in os.listdir(image_dir):
    try:
        # print(file)   # 31_1_1_20170116170844389.jpg
        gender = int(file.split('_')[1])   # 0:male 1:female
        if gender not in [0, 1]:
            continue

        img_path = os.path.join(image_dir, file)
        img = cv2.imread(img_path)
        if img is None:
            continue

        image_paths.append(img_path)
        labels.append(gender)
    except:
        continue

print('전체 이미지 수 : ', len(image_paths))
print('전체 라벨 수 : ', len(labels))
print('첫번째 이미지 경로 : ', image_paths[0])
print('첫번째 라벨 : ', labels[0])

# 첫번째 이미지 시각화
img = cv2.imread(image_paths[0])
img = cv2.resize(img, (128, 128))
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)    # OpenCV:BGR, matplotlib:RGB
plt.figure(figsize=(3, 3))
plt.imshow(img_rgb)
label_name = 'male' if labels[0] == 0 else 'female'
plt.title(f'label:{labels[0]} {label_name}')
plt.axis('off')
plt.show()

# train / test split
train_paths, test_paths, y_train, y_test = train_test_split(
    image_paths, labels, test_size=0.2, random_state=42, stratify=labels
)
print('train 이미지 수 : ', len(train_paths))
print('test 이미지 수 : ', len(test_paths))

# Dataset : 사용자 정의 dataset 작성시. 입출력 데이터를 체계적으로 관리할 때 사용
class FaceGeneratorDataset(Dataset):
    def __init__(self, image_paths, labels):   # dataset 초기화, 데이터 저장
        self.image_paths = image_paths
        self.labels = labels

    def __len__(self, image_paths, labels):    # 전체 데이터 수 반환
        return len(self.image_paths)

    def __getitem__(self, index):      # 특정 인덱스의 데이터를 반환
        img_path = self.image_paths[index]
        label = self.labels[index]
        img = cv2.imread(img_path)
        img = cv2.resize(img, (64, 64))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(int.float32) / 255.0    # 정규화 0 ~ 255 => 0 ~ 1

        img = np.transpose(img, (2, 0, 1))  # (64, 64, 3) => (3, 64, 64)  왜: Conv2D 입력형식이 (채널,높이,너비)
        img_tensor = torch.tensor(img, dtype=torch.float32)
        label_tensor = torch.tensor(label, dtype=torch.float32)

        return img_tensor, label_tensor