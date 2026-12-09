import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# pip install ultralytics opencv-python

import ultralytics
from ultralytics import YOLO
import matplotlib.pyplot as plt
import koreanize_matplotlib
import cv2
import numpy as np

model = YOLO('yolo11n.pt') 

image_path = './yolo_imgs/image1.jpg'
image = cv2.imread(image_path)

if image is None:
    print('작업할 이미지 없음')
    exit()

results = model(image)
# print(results)   # 0: 416x640 2 persons, 57.9ms ...

# 박스 처리 안한 원본 복사본
original = image.copy()

person_count = 0

for result in results:
    for box in result.boxes:
        x1,y1,x2,y2 = map(int, box.xyxy[0])    # 박스 좌표
        label = result.names[int(box.cls[0])]  # 클래스 이름
        confidence = box.conf[0].item()        # 신뢰도

        if label.lower() == 'person':
            person_count += 1

        # 박스 그리기
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 255), 2)
        
        # 클래스, 신뢰도 텍스트 출력
        cv2.putText(image, f'{label}:{confidence:.2f}', (x1, y1 - 10), \
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

print(f'감지된 사람 수 : {person_count}명')

# 시각화
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title(f'감지된 원원 수 : {person_count}')
plt.show()

# 이미지 저장
output_path = 'output2.jpg'
cv2.imwrite(output_path, image)
print(f'감지된 결과가 {output_path}로 저장')

# 바운딩 박스 좌표 관련
print('\n감지된 객체들의 위치 : ')
for result in results:
    for box in result.boxes:
        label = result.names[int(box.cls[0])]
        confidence = box.conf[0].item()
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        print(f'{label} : {confidence:.2f}, 좌표:({x1},{y1},{x2},{y2})')

# 신뢰도가 70% 이상만 필터링
print('\n신뢰도가 70% 이상만 ...')
for idx, result in enumerate(results):
    print(f'이미지 {idx}번째 결과 : ')
    found = False

    for box in result.boxes:
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        label = result.names[int(box.cls[0])]
        confidence = box.conf[0].item()
        if confidence >= 0.7:
            print(f' - {label} ({confidence:.2f})')
            found = True

    if not found:
        print('신뢰도 70% 이상인 감지 객체는 없음')

print('-------------')
# 바운딩 박스 내부 객체만 따로 저장 (crop)
for idx, result in enumerate(results):
    for j, box in enumerate(result.boxes):
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        label = result.names[int(box.cls[0])]
        confidence = box.conf[0].item()

        cropped = image[y1:y2, x1:x2]
        # 선택 이미지 저장 (라벨, 인덱스, 신뢰도)
        crop_path = f'crop_{idx}_{j}_{label}_{confidence:.2f}.jpg'
        cv2.imwrite(crop_path, cropped)
        print(f' - 객체 {label}이 저장됨 : {crop_path}')

# 바운딩 박스 내부 객체만 따로 저장 (crop : 박스없는 원본에서 선택된 객체 얻기)
for idx, result in enumerate(results):
    for j, box in enumerate(result.boxes):
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        label = result.names[int(box.cls[0])]
        confidence = box.conf[0].item()

        cropped2 = original[y1:y2, x1:x2]  # 관심영역(ROI, Region Of Interest) 추출
        # 선택 이미지 저장 (라벨, 인덱스, 신뢰도)
        crop_path2 = f'crops_{idx}_{j}_{label}_{confidence:.2f}.jpg'
        cv2.imwrite(crop_path2, cropped2)
        print(f' - 객체 {label}이 저장됨 : {crop_path2}')

print('--------------')
# 감지된 객체 중심 좌표 출력
person_count = 0

for result in results:
    for box in result.boxes:
        label = result.names[int(box.cls[0])]
        confidence = box.conf[0].item()
        x1,y1,x2,y2 = map(int, box.xyxy[0])

        # 중심 좌표 계산
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2

        if label == 'person':
            person_count += 1
            print(f'person ==> {person_count} : 중심좌표=({center_x},{center_y}), \
                신뢰도={confidence:.2f}')

            # 중심점(circle)
            cv2.circle(image, (center_x, center_y), 5, (0,0,255), -1)
            # 좌표 텍스트
            coord_text = f'({center_x, {center_y}})'
            cv2.putText(image, coord_text, (center_x + 10, center_y), \
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0,0,255), 1)

        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image, f'{label}:{confidence:.2f}', (x1, y1 - 10), \
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

plt.figure(figsize=(10, 8))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title(f'감지된 사람 수 : {person_count}명 (중심점 포함)')
plt.show()

print('\n이미지 복수 처리 ----------')
image_paths = ['yolo_imgs\image1.jpg', 'yolo_imgs\image2.jpg']
results = model(image_paths)

# 1행 2열로 시각화
fig, axes = plt.subplots(1, len(image_paths), figsize=(12, 6))

for idx, (result, image_path) in enumerate(zip(results, image_paths)):
    print(f'\n이미지 {idx} ({image_path}) 결과 : ')
    found = False

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    for box in result.boxes:
        label = model.names[int(box.cls[0])]
        confidence = box.conf[0].item()

        if confidence >= 0.5:
            print(f'- {label} ({confidence:.2f})')
            found = True
            cv2.rectangle(image, (x1,y1),(x2,y2), (0,255,0), 2)
            cv2.putText(image, f'{label}:{confidence:.2f}', (x1, y1 - 10), \
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    if not found:
        print('신뢰도 50% 이상 객체 없음')

    axes[idx].imshow(image)
    axes[idx].set_title(f'image {idx}')
    axes[idx].axis('off')

plt.tight_layout()
plt.show()
