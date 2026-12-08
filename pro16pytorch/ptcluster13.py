"""
Iris 데이터셋을 이용한 PyTorch 딥러닝 군집분석 실습
이해하기 쉬운 Autoencoder + K-Means 방식으로 진행. 
기존에 학습했던 nn.Linear(), nn.ReLU(), DataLoader, MSELoss() 등을 활용하므로 쉽게 접근할 수 있다.

1. 실습 전체 구조 : Iris Dataset 150개 데이터 * 4개 특징 (150, 4)
  -> StandardScaler(데이터 표준화)
  -> Autoencoder 학습  Encoder : 4 → 8 → 2  Decoder : 2 → 8 → 4  손실함수 : MSELoss
  -> Encoder를 이용한 특징 추출  (150, 4) → (150, 2)  Latent Space (잠재 공간)
  -> K-Means Clustering    n_clusters = 3
  -> 군집분석 결과 시각화 및 평가 (실제 품종과 군집 결과 비교)

Iris에는 3가지 품종이 있지만, Autoencoder 학습과 K-Means 군집분석 과정에서는 정답 레이블을 사용 X 
레이블은 마지막 결과 비교에만 사용.

2. Autoencoder 모델 구조 : 4개의 입력 특징을 2개의 잠재 특징으로 압축한 후 다시 4개로 복원.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("사용 장치:", device)

iris = load_iris()
x = iris.data
y = iris.target
print("입력 데이터 shape:", x.shape)  # (150, 4)
print("레이블 shape:", y.shape)       # (150,)
print("특징 이름:", iris.feature_names)
print("클래스 이름:", iris.target_names)

print(x[:5])
print(y[:5])
# 주의: y는 Autoencoder 학습과 K-Means 군집분석에 사용하지 않는다. 마지막에 군집분석 결과와 실제 클래스를 비교할 때만 사용한다.

# 데이터 표준화 : StandardScaler  평균0, 표준편차 1로 변환. 특징별 측정 범위의 차이가 학습에 영향을 주지 않도록 처리
scaler = StandardScaler()
x_scaled = scaler.fit_transform(x)
print("표준화 후 데이터:")
print(x_scaled[:5])

x_tensor = torch.tensor(x_scaled, dtype=torch.float32)

dataset = TensorDataset(x_tensor)  # 비지도 학습이므로 정답 레이블을 전달하지 않는다.

BATCH_SIZE = 16

train_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
print("전체 데이터 수:", len(dataset))
print("전체 배치 수:", len(train_loader))

# 5. Autoencoder 모델 정의
# Encoder : 입력 데이터를 저차원으로 압축  4 -> 8 -> 2
# Decoder : 압축된 데이터를 원본 형태로 복원   2 -> 8 -> 4
# Latent Space : 2차원 잠재 공간

class Autoencoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(  # Encoder : 특징 추출 및 차원 축소
            nn.Linear(4, 8),
            nn.ReLU(),
            nn.Linear(8, 2)
        )

        # Decoder : 압축된 특징을 원본 데이터로 복원
        self.decoder = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 4)
        )

    def forward(self, x):
        z = self.encoder(x)       # (B, 4) -> (B, 2)
        out = self.decoder(z)     # (B, 2) -> (B, 4)
        return out

model = Autoencoder().to(device)
print(model)

# 6. 손실함수 및 optimizer 설정
# Autoencoder는 입력 데이터와 복원 데이터의 차이를 최소화한다.
# 분류 모델 : criterion(outputs, labels)
# Autoencoder : criterion(outputs, inputs) 따라서 CrossEntropyLoss가 아닌 MSELoss를 사용.

criterion = nn.MSELoss()
optimizer = optim.Adam( model.parameters(), lr=0.001)

# 7. Autoencoder 학습
EPOCHS = 200
history = { "loss": [] }

for epoch in range(EPOCHS):
    model.train()

    running_loss = 0.0
    total = 0

    # TensorDataset에 x_tensor만 전달했으므로 batch_x, 형태로 데이터를 받는다.
    for batch_x, in train_loader:
        batch_x = batch_x.to(device)

        optimizer.zero_grad()
        outputs = model(batch_x)  # 순전파 : 입력 데이터 압축 및 복원

        loss = criterion(outputs, batch_x)  # 원본 데이터와 복원 데이터 비교
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * batch_x.size(0)
        total += batch_x.size(0)

    epoch_loss = running_loss / total
    history["loss"].append(epoch_loss)

    # 20 epoch마다 학습 결과 출력
    if (epoch + 1) % 20 == 0:
        print(f"Epoch [{epoch + 1:03d}/{EPOCHS}] loss: {epoch_loss:.6f}" )

# Autoencoder 학습 결과 시각화
plt.figure(figsize=(8, 4))
plt.plot( range(1, len(history["loss"]) + 1),  history["loss"], label="Reconstruction Loss" )
plt.title("Autoencoder Training Loss")
plt.xlabel("Epoch")
plt.ylabel("MSE Loss")
plt.legend()
plt.grid(alpha=0.3)
plt.show()

# 학습된 Autoencoder의 복원 결과 확인
model.eval()

with torch.no_grad():
    sample = x_tensor[:5].to(device)
    reconstructed = model(sample)

print("\n원본 데이터:", print(sample.cpu().numpy().round(3)))
print("\n복원 데이터:", print(reconstructed.cpu().numpy().round(3)))

# Encoder를 이용한 특징 추출
# Autoencoder 학습은 끝. 이제 Decoder는 사용 안하고 Encoder만 사용. (150, 4) -> (150, 2)
model.eval()

with torch.no_grad():
    latent_features = model.encoder( x_tensor.to(device) )
    latent_features = latent_features.cpu().numpy()

print("원본 데이터 shape:", x_tensor.shape)
print("압축된 특징 shape:", latent_features.shape)
print("압축된 특징 데이터:", latent_features[:5])

# K-Means 군집분석 --------------------------------------------
# Autoencoder가 추출한 2차원 특징을 이용하여 군집분석
# Iris는 3개 품종으로 구성되어 있으므로 군집 수도 3개로 지정
# 주의 : 실제 정답 레이블 y는 사용하지 않는다.

kmeans = KMeans( n_clusters=3, random_state=42, n_init=10 )
clusters = kmeans.fit_predict(latent_features)
print("군집 결과 shape:", clusters.shape)
print("군집 결과:", clusters)

centers = kmeans.cluster_centers_   # 각 군집의 중심점
print("군집 중심점:", centers)

# 실제 클래스와 군집분석 결과 비교
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# 실제 Iris 클래스
for i, name in enumerate(iris.target_names):
    mask = (y == i)
    axes[0].scatter(latent_features[mask, 0], latent_features[mask, 1], label=name, alpha=0.8 )

axes[0].set_title("Actual Iris Classes")
axes[0].set_xlabel("Latent Feature 1")
axes[0].set_ylabel("Latent Feature 2")
axes[0].legend()
axes[0].grid(alpha=0.3)

# K-Means 군집분석 결과
for i in range(3):
    mask = (clusters == i)

    axes[1].scatter(latent_features[mask, 0], latent_features[mask, 1], label=f"Cluster {i}", alpha=0.8 )

# 군집 중심점 표시
axes[1].scatter( centers[:, 0], centers[:, 1], c="black", marker="X", s=180, label="Centroid")

axes[1].set_title("Autoencoder + K-Means")
axes[1].set_xlabel("Latent Feature 1")
axes[1].set_ylabel("Latent Feature 2")
axes[1].legend()
axes[1].grid(alpha=0.3)
fig.subplots_adjust(wspace=0.3)
plt.show()

# 실제 클래스와 군집 결과 교차표
# 군집 번호와 실제 클래스 번호는 서로 다를 수 있다. 실제 클래스 0이 반드시 Cluster 0에 대응하지는 않는다.
df = pd.DataFrame({ "actual": iris.target_names[y], "cluster": clusters })
print("\n실제 클래스와 군집 결과:")
print(pd.crosstab(df["actual"], df["cluster"]))

# 군집분석 평가
# Silhouette Score : 군집의 응집도와 분리도 평가.  실제 레이블이 필요하지 않다.
silhouette = silhouette_score( latent_features,  clusters )

# Adjusted Rand Index : 실제 클래스와 군집 결과 비교. 실제 레이블이 필요하다.
ari = adjusted_rand_score(y, clusters)
print("\n군집분석 평가")
print(f"Silhouette Score : {silhouette:.4f}, Adjusted Rand Index : {ari:.4f}")

# 일반 K-Means와 Autoencoder + K-Means 비교
# 일반 K-Means : 표준화된 원본 4차원 데이터 사용
# 딥러닝 방식 : Autoencoder가 추출한 2차원 특징 사용
normal_kmeans = KMeans( n_clusters=3, random_state=42, n_init=10 )

normal_clusters = normal_kmeans.fit_predict(x_scaled)

normal_silhouette = silhouette_score( x_scaled, normal_clusters)
normal_ari = adjusted_rand_score( y, normal_clusters)
result = pd.DataFrame({
    "Method": [ "K-Means", "Autoencoder + K-Means" ],
    "Features": [4, 2],
    "Silhouette": [normal_silhouette, silhouette],
    "ARI": [normal_ari, ari]
})
print("\n일반 군집분석과 딥러닝 기반 군집분석 비교")
print(result.round(4))
