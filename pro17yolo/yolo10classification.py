# YOLO로 이미지 분류 모델 작성
# 꽃 이미지 데이터(flower dataset)를 다운로드 해서 학습/검증/테스트로 나눈 뒤 YOLO11 모델을 학습시키고, 정확도와 혼동행렬로 성능을 확인한 다음 새로운 꽃 이미지를 분류하는 실습용 AI 프로젝트 코드

import random  
import shutil             # 폴더/파일 복사 및 삭제
from pathlib import Path  # 경로를 객체처럼 다루기

import tensorflow as tf    
from ultralytics import YOLO  # YOLO11 모델 (이미지 분류/학습)
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix  
import seaborn as sns  
import matplotlib.pyplot as plt  

# 1. TensorFlow 꽃 데이터 다운로드
dataset_path = tf.keras.utils.get_file(
    fname="flower_photos",  # 저장 폴더 이름
    origin="https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz",  # 데이터 URL 
    untar=True  # 압축 자동 해제
)

# 다운로드된 실제 데이터 경로 + 내부 폴더로 접근
SOURCE_DIR = Path(dataset_path) / "flower_photos"
print("\nSOURCE_DIR =", SOURCE_DIR)    # 데이터 위치 출력

# 클래스(꽃 종류) 자동 추출
classes = [p.name for p in SOURCE_DIR.iterdir() if p.is_dir()]
print("\nClasses:", classes)  # 클래스 목록 출력

# 2. YOLO 학습용 데이터셋 폴더 생성 - 데이터셋 루트 폴더
DATASET_DIR = Path("flower_dataset")  

# 기존 데이터가 있으면 삭제 (중복 방지)
if DATASET_DIR.exists():
    shutil.rmtree(DATASET_DIR)

# train / val / test 폴더 생성
TRAIN_DIR = DATASET_DIR / "train"
VAL_DIR = DATASET_DIR / "val"
TEST_DIR = DATASET_DIR / "test"

# 3. train / val / test 데이터 분할
for class_dir in SOURCE_DIR.iterdir():  # 각 꽃 종류 폴더 반복
    if not class_dir.is_dir():    # 폴더가 아니면 스킵
        continue

    class_name = class_dir.name       # 클래스 이름 저장 (예: daisy)
    images = list(class_dir.glob("*.*"))  # 모든 이미지 파일 가져오기

    if len(images) == 0:  # 이미지 없으면 스킵
        continue

    random.shuffle(images)  # 데이터 섞기 (학습 편향 방지)

    total = len(images)        # 전체 이미지 수
    train_end = int(total * 0.7)  # 70% train
    val_end = int(total * 0.9)    # 20% val, 10% test

    # 데이터 분할
    splits = {
        "train": images[:train_end],  "val": images[train_end:val_end], "test": images[val_end:]
    }

    # 분할된 데이터를 각 폴더에 복사
    for split_name, split_images in splits.items():
        target_dir = DATASET_DIR / split_name / class_name  # 저장 경로 생성
        target_dir.mkdir(parents=True, exist_ok=True)    # 폴더 생성

        for img in split_images:
            shutil.copy2(img, target_dir / img.name)  # 이미지 복사

# 4. 데이터셋 확인 (정상 생성 여부 체크)
for split in ["train", "val", "test"]:
    print(f"\n[{split}]")

    for class_dir in (DATASET_DIR / split).iterdir():  # 클래스별 폴더 탐색
        count = len(list(class_dir.glob("*.*")))      # 이미지 개수 계산
        print(f"{class_dir.name}: {count}")

# 5. YOLO11 모델 학습 (train + val 사용)
model = YOLO("yolo11n-cls.pt")  # 사전학습 된 YOLO11 classification 모델 로드
model.train(
    data=str(DATASET_DIR.resolve()),  # 데이터 경로 (절대경로)
    epochs=5, imgsz=224, batch=16, device="cpu"
)
print("\nTRAINING COMPLETE") 

# 6. TEST 데이터 평가 (모델 성능 측정)  - 가장 좋은 모델 로드
best_model = YOLO("runs/classify/train/weights/best.pt") 

y_true = []  # 실제 정답
y_pred = []  # 예측값

test_dir = DATASET_DIR / "test"  # test 데이터 경로

for class_dir in test_dir.iterdir():  # 클래스별 반복
    true_label = class_dir.name  # 실제 클래스

    for img_path in class_dir.glob("*.*"):  # 이미지 반복
        results = best_model.predict(    # 예측 수행
            source=str(img_path), imgsz=224, verbose=False
        )

        r = results[0]  # 결과 1개 추출

        pred_idx = r.probs.top1      # 가장 높은 확률 클래스 index
        pred_label = r.names[pred_idx]  # 클래스 이름 변환

        y_true.append(true_label)  # 정답 저장
        y_pred.append(pred_label)  # 예측 저장

# 7. Accuracy + 성능 리포트
acc = accuracy_score(y_true, y_pred) 
print(f"TEST Accuracy: {acc * 100:.2f}%")  # 정확도 출력

print(classification_report(y_true, y_pred))  # precision/recall/f1 출력

# 8. Confusion Matrix (혼동행렬 시각화)
cm = confusion_matrix(y_true, y_pred, labels=classes)  # 행렬 생성

plt.figure(figsize=(8, 6)) 
sns.heatmap(
    cm, annot=True, fmt="d",
    xticklabels=classes,  # x축 클래스 
    yticklabels=classes,  # y축 클래스
    cmap="Blues"
)

plt.title("Confusion Matrix (Test Set)")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.tight_layout()
plt.savefig("confusion_matrix.png")  # 이미지 저장
plt.show()
print("\nSaved: confusion_matrix.png") 

print("\n===== 새 꽃 이미지 예측 =====")
sample_path = Path("sample.jpg")

if sample_path.exists():  # 파일 존재 여부 확인
    results = best_model.predict(
        source=str(sample_path),
        imgsz=224
    )
    r = results[0]  # 결과 추출
    pred_idx = r.probs.top1         # 가장 높은 클래스 index
    pred_label = r.names[pred_idx]    # 클래스 이름
    confidence = float(r.probs.top1conf)  # 확신도

    print("\nImage:", sample_path) 
    print("Predicted Class:", pred_label) 
    print("Confidence:", round(confidence, 4)) 
else:
    print("\nsample.jpg 파일이 없다.")

