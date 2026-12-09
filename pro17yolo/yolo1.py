# YOLO(You Only Look Once)는 이미지나 영상 속 물체의 위치와 종류를 
# 실시간으로 탐지하는 대표 딥러닝 객체 탐지(Object Detection) 모델.
# 핵심 특징 : 
# 1) 단일 단계 처리 : 신경망에 한 번만 통과시켜 위치(Bounding Box)와 종류(Class)를 동시에 예측
# 2) 빠른 속도
# 3) 기능 확장:  객체 분할, 포즈추정, 이미지 류, 회전객체탐지(OBB) 등 다양한 컴퓨터비전 작업

# 작동 원리
# - 입력 이미지를 격자(Grid) 형태로 나눕니다.
# - 각 격자 셀이 물체의 중심 위치, 경계 상자 좌표, 신뢰도, 클래스 확률을 예측합니다.
# - 겹치는 박스 중 중복을 걸러내는 과정(NMS 등)을 거쳐 최종 탐지 결과를 만듭니다.

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# pip install ultralytics opencv-python

import ultralytics
ultralytics.checks()

from ultralytics import YOLO

model = YOLO('yolo11n.pt')    # nano 버전(가벼움)
print(model.names, len(model.names))  # {0: 'person', 1: 'bicycle', 2: 'car' ... , 79: 'toothbrush'} 80
# 참고 : COCO dataset 사용 - 컴퓨터비전 모델의 학습과 성능평가에 쓰이는 이미지 데이터셋
# 규모: 총 약 33만 장의 이미지로 구성되며, 약 20만 장에 어노테이션이 제공.
# 클래스: 사람, 자동차, 동물 등 일상 속 80개 객체 범주(class)를 다룹니다.
# 지원 작업: Object Detection, Instance Segmentation, Keypoint Detection, Captioning 등에 활용.
# 평가 지표: 평균 정밀도(mAP)와 평균 재현율(AR) 같은 표준 지표를 사용해 모델 성능을 비교하기 좋다

print()
# 이미지 읽기
from PIL import Image
import matplotlib.pyplot as plt
import koreanize_matplotlib
import sys

image_path = './yolo_imgs/dog.jpg'

try:
    image = Image.open(image_path)
    plt.imshow(image)
    plt.axis('off')
    plt.title('이미지 보기')
    plt.show()
except Exception as e:
    print(f'에러:{e}')
    sys.exit()

# 욜로 모델을 이용하여 객체 감지
import cv2
import numpy as np
import torch

try:
    # results = model(image)
    results = model(image, conf=0.25)   # 신뢰도 25% 이상이면 객체 감지
    # print('results : ', results)
    print('results : ', results[0].orig_shape)  # (183, 275)
except Exception as e:
    print(f'에러:{e}')
    sys.exit()

# Pillow 이미지를 numpy 배열로 변환
image = np.array(image)
print('image shape : ', image.shape)              #  (183, 275, 3)
print('image[:5, :5]의 픽셀값 : ', image[:5, :5])  # [[[ 70  61  30] [106  97  66]...
print('image[0, 0]의 픽셀값 : ', image[0, 0])      # [70 61 30]

# 이미지 영역 자르기
cropped = image[:100, :100]
# print('cropped : ', cropped)
# plt.imshow(cropped)
# plt.axis('off')
# plt.show()

print('참고 : 모델 성능 지표 알아보기 ---------')
# IoU 계산 코드 : torchvision.ops.box_iou() 함수를 사용하면 간단하게 계산할 수 있다.
# 실제 정답 Bounding Box (직접 지정해야 함) :  좌표 형식 : x1, y1, x2, y2
from torchvision.ops import box_iou

true_box = torch.tensor([[50, 40, 400, 350]], dtype=torch.float32)
pred_boxes = results[0].boxes.xyxy.cpu()   # 욜로 모델이 예측한 Bounding box
iou = box_iou(true_box, pred_boxes)
print('IoU(Intersection over Union: 교집합영역 / 합집합영역) : ', iou)

# YOLO11 nano 모델의 mAP 확인 : model.val()를 이용해 모델 성능 평가
# coco8.yaml이란? COCO 데이터셋 중 8장의 이미지만 추출한 소규모 데이터셋
metrics = model.val(data='coco8.yaml')  # 검증 데이터세트를 이용한 성능 평가
print('Precision : ', metrics.box.mp)   # Mean Precision      0.570468
print('Recall : ', metrics.box.mr)      # Mean Recall         0.85
print('mAP@50 : ', metrics.box.map50)   # IoU 0.50 기준 mAP    0.8605916
print('mAP@75 : ', metrics.box.map75)   # IoU 0.75 기준 mAP    0.6964977
print('mAP@50:95 : ', metrics.box.map)  # IoU 0.50 ~ 0.95 기준 mAP  0.636638
print('----------------')

# 감지된 이미지에 박스 채우기
image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

dog_detected = False

for result in results:
    try:
        for box in result.boxes:   # 감지된 객체들의 바운딩박스 리스트
            # print(box)
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            print(x1,y1,x2,y2)

            label = result.names[int(box.cls[0])]  # 감지된 객체 클래스명 얻기
            print(label)   # dog
            print('box.conf[0] : ', box.conf[0])  # 0.8854, 0.5285
            confidence = box.conf[0].item()
            print('confidence : ', confidence)

            if label == 'dog' and confidence > 0.4:
                dog_detected = True

            # 박스 그리기
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # 클래스, 신뢰도 텍스트 출력
            cv2.putText(image, f'{label}:{confidence:.2f}', (x1, y1 - 10), \
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    except Exception as e:
        print(f'error processing results : {e}')

plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()

# 감지 결과 이미지 파일로 저장
cv2.imwrite('output.jpg', image)

