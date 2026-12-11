# 사전 학습된 YOLO11n 모델을 Aquarium 데이터셋으로 파인튜닝(Fine-tuning)

# pip install pyyaml

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# ZIP 파일을 직접 다운로드한 경우
from pathlib import Path
import zipfile

BASE_DIR = Path(__file__).resolve().parent

ZIP_PATH = BASE_DIR / "AquariumDataset.zip"
DATASET_DIR = BASE_DIR / "AquariumData"

with zipfile.ZipFile(ZIP_PATH, "r") as target_file:
    target_file.extractall(DATASET_DIR)

print("압축 해제 완료 :", DATASET_DIR)
#---------------------------

import yaml
from pprint import pprint

original_yaml = DATASET_DIR / 'data.yaml'

with open(original_yaml, 'r', encoding='utf-8') as f:
    original_data = yaml.safe_load(f)

print('원본 YAML 내용 ---')
pprint(original_data)

# 클래스 정보 추출
# class_names = original_data['names']
class_names = [
    'fish',
    'jellyfish',
    'penguin',
    'puffin',
    'shark',
    'starfish',
    'stingray'
]
num_classes = len(class_names)
print('클래스 이름 : ', class_names)
print('클래스 갯수 : ', num_classes)

# 데이터 이미지와 라벨 갯수 확인
for split in ['train','valid','test']:
    image_dir = DATASET_DIR / split/ 'images'
    label_dir = DATASET_DIR / split/ 'labels'
    images = [p for p in image_dir.glob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png')]
    labels = list(label_dir.glob('*.txt'))
    print(f'{split:5s} : 이미지 {len(images)}개, 라벨 {len(labels)}개')

# 사용자 정의 YAML 생성하기 : 정보
data = {
    'path': DATASET_DIR.as_posix(),
    'train': 'train/images',
    'val': 'valid/images',
    'test': 'test/images',
    'nc': num_classes,
    'names':class_names
}

custom_yaml = DATASET_DIR / 'Aquarium_Data.yaml'
with open(custom_yaml, 'w', encoding='utf-8') as f:
    yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)

with open(custom_yaml, 'r', encoding='utf-8') as f:
    print(f.read())

from ultralytics import YOLO
import numpy as np
from glob import glob

model = YOLO('yolo11n.pt')
print('파인튜닝 전 ---')
print(type(model.names), len(model.names))  # <class 'dict'> 80
print(model.names)  # {0: 'person', 1: 'bicycle', 2: 'car',...

model.train(data=str(custom_yaml), epochs=2, patience=10, batch=32, imgsz=416, workers=0)

print('파인튜닝 후 ---')
print(type(model.names), len(model.names))  # <class 'dict'> 7
print(model.names)  # {0: 'fish', 1: 'jellyfish', 2: 'penguin',...

# 테스트 이미지 데이터 생성 및 확인
test_image_list = glob(str(DATASET_DIR / 'test' / 'images' / '*'))
print(len(test_image_list))

test_image_list.sort()
for i in range(len(test_image_list)):
    print('i=', i, test_image_list[i])
    # ... i= 62 C:\works\projects\pro17yolo\AquariumData\test\images\IMG_8599_MOV-3_jpg.rf.f5ed248ad5e1.jpg

# 이미지 내의 객체 검출 - predict 수행
results = model.predict(
    source=str(DATASET_DIR / 'test' / 'images'),
    save = True,
    imgsz=416
)
print(type(results), len(results))

# 클래스 별 검출 결과 집계 및 출력하기
for result in results:
    uniq, cnt = np.unique(result.boxes.cls.int().cpu().numpy(), return_counts=True)
    uniq_cnt_dict = dict(zip(uniq, cnt))
    print('\n{class num:counts}=', uniq_cnt_dict, '\n')

    for c in result.boxes.cls:   # 각 객체 별 클래스 
        print('class num=', int(c), ', class_name=', model.names[int(c)])

predict_dir = Path(results[0].save_dir)
detected_image_list = glob(str(predict_dir / '*'))
detected_image_nums = len(detected_image_list)
print('detected_image_nums : ', detected_image_nums)
print('detected_image_list : ', detected_image_list)


print('\n파인튜닝된 모델로 새로운 이미지(fish1.jpg)에 대한 객체 검출')
from PIL import Image
import matplotlib.pyplot as plt
import koreanize_matplotlib

# 파인튜닝된 모델
# 현재 학습에서 검증 성능이 가장 좋았던 모델의 체크포인트 경로를 가져온다.
best_model_path = model.trainer.best
print('최적 모델 경로 : ',  best_model_path)

model = YOLO(str(best_model_path))
image_path = BASE_DIR / 'fish1.jpg'

results = model.predict(source=str(image_path), save=True, imgsz=416)

result_img_path = Path(results[0].save_dir) / image_path.name
print('결과 이미지 경로 : ', result_img_path)

# 이미지 확인
img = Image.open(result_img_path)
plt.imshow(img)
plt.axis('off')
plt.title('욜로로 물고기 객체 탐지 결과')
plt.show()

# 테스트 데이터셋의 실제 성능 평가
metrics = model.val(
    data=str(custom_yaml), split='test', imgsz=416, workers=0
)
print('Precision : ', metrics.box.mp)   # 0.454221940
print('Recall : ', metrics.box.mr)      # 0.405905661
print('mAP@50 : ', metrics.box.map50)   # 0.402539886
print('mAP@75 : ', metrics.box.map75)   # 0.213114385
print('mAP@50:95 : ', metrics.box.map)  # 0.217272520
