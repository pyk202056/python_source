# 위험지역 진입 감지 시스템
# 사람이 출입제한구역에 들어가는 상황을 감지
# 입력 데이터 : 정지된 이미지, 움직이는 동영상, 동영상 + 텍스트 ...

# https://www.ultralytics.com/images/bus.jpg  이미지 다운로드

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import ultralytics
from ultralytics import YOLO
import matplotlib.pyplot as plt
import koreanize_matplotlib
import cv2
import numpy as np
from datetime import datetime

model = YOLO('yolo11n.pt') 

image_path = './yolo_imgs/bus.jpg'
image = cv2.imread(image_path)

if image is None:
    print('작업할 이미지 없음')
    raise SystemExit

height, width = image.shape[:2]
print('이미지 크기 : ', width, height)  # 810 1080

# 위험 구역 설정 : ROI의 꼭지점 좌표를 지정
# 욜로가 감지한 것이 아니라 개발자가 지정. 
danger_zone = np.array([
    [int(width * 0.05), int(height * 0.35)], # 왼쪽 상단
    [int(width * 0.40), int(height * 0.35)], # 오른쪽 상단
    [int(width * 0.45), int(height * 0.95)], # 오른쪽 하단
    [int(width * 0.05), int(height * 0.95)]  # 왼쪽 하단
], dtype=np.int32)

results = model(image, classes=[0], conf=0.5)  # 신뢰도 50% 이상인 사람만 감지
# print(results)   # 4 persons ...

"""
# 위험지역 영역 확인 ---------------
frame = np.full((height, width, 3), 255, dtype=np.uint8)  # 흰색 배경 이미지 생성

# 반투명 위험 영역 표시
overlay = frame.copy()
cv2.fillPoly(overlay, [danger_zone], (0, 0, 255))
frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)

cv2.polylines(frame, [danger_zone], True, (0, 0, 255), 3)   # 위험 영역 테두리

# 꼭짓점과 좌표 표시
for i, (x, y) in enumerate(danger_zone):
    cv2.circle(frame, (x, y), 6, (255, 0, 0), -1)

    cv2.putText(frame, f"P{i+1} ({x}, {y})", (x + 8, y - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2 )

# 위험 영역의 중앙 좌표 계산
cx, cy = np.mean(danger_zone, axis=0).astype(int)

# 위험 영역 중앙에 문자열 표시
text = "DANGER ZONE"
font = cv2.FONT_HERSHEY_SIMPLEX

(tw, th), _ = cv2.getTextSize(text, font, 0.8, 2)
cv2.putText(frame, text, (cx - tw // 2, cy + th // 2), font, 0.8, (0, 0, 255), 2)

# 전체 이미지 크기 표시
cv2.putText(frame, f"Image Size: {width} x {height}", (20, 35), font, 0.7, (0, 0, 0), 2)

# 화면에 맞게 이미지 축소 (종횡비 유지)
max_width, max_height = 900, 700

scale = min(max_width / width, max_height / height, 1.0)

display_frame = cv2.resize(  # 이미지 비율을 유지하면서 축소
    frame, (int(width * scale), int(height * scale)),
    interpolation=cv2.INTER_AREA  # 이미지 크기를 변경할 때 픽셀값을 계산하는 보간법
)

# 화면 출력 : 창 크기 변경 허용(사용자 지정)
cv2.namedWindow("Danger Zone", cv2.WINDOW_NORMAL)  
cv2.imshow("Danger Zone", display_frame)
cv2.resizeWindow(
    "Danger Zone", display_frame.shape[1], display_frame.shape[0]
)
cv2.waitKey(0)
cv2.destroyAllWindows()
# --------------------------------
"""

# 위험구역을 빨간색으로 채운 후 원본 이미지와 합성하여 반투명 효과를 만드는 코드
overlay = image.copy()
cv2.fillPoly(overlay, [danger_zone], (0, 0, 255))   # 위험지역 빨강으로 채우기
image = cv2.addWeighted(overlay, 0.25, image, 0.75, 0)  # 이미지와 합성

# 위험구역 테두리 표시: cv2.polylines(image,[다각형 꼭지점 좌표],isClosed=마지막~처음 점 연결,...
cv2.polylines(image, [danger_zone], isClosed=True, color=(0, 0, 255), thickness=3)

# 카운트 변수
person_count = 0
danger_count = 0

# 감지된 객체 처리
for result in results:
    for box in result.boxes:
        x1,y1,x2,y2 = map(int, box.xyxy[0])
        confidence = box.conf[0].item()
        center_x = (x1 + x2) // 2   # 바운딩박스 중심좌표
        center_y = (y1 + y2) // 2
        person_count += 1

        # 위험구역 내/외부 판단 : 관심 영역 지정
        # 특정 점(x, y)이 윤곽선(Contour 또는 다각형)의 내부·경계·외부 중 어디에 있는지 판별
        position = cv2.pointPolygonTest(danger_zone, (center_x, center_y), False)

        if position >= 0:   # 위험구역 내부 또는 경계선
            danger_count += 1
            color = (0,0,255)
            status = "DANGER"
            print(f'[경고]위험 구역 내 사람 감지! 중심좌표:{center_x}, {center_y}')
            # 위험 구역 감지 로그 저장
            now = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

            with open(file='yolo4_log.txt', mode='a', encoding='utf-8') as f:
                f.write(
                    f'[{now}] 위험 감지 | image={image_path} | center={center_x},{center_y} | '
                    f'confidence={confidence:.2f}\n'
                )
        else:  # 안전 구역
            color = (0, 255, 0)
            status = "SAFE"

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
        cv2.circle(image, (center_x, center_y), 6, color, -1)

        cv2.putText(
            image, f'{status} {confidence:.2f}', 
            (x1, max(20, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6,color, 2
        )

# 화면 상단에 감지 현황 표시
cv2.rectangle(image, (0, 0), (width, 70), (0,0,0), -1)
cv2.putText(
    image, f'Total:{person_count} | Danger:{danger_count}', 
    (15, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2
)

# 감지 결과 출력
print('전체 감지 인원 : ', person_count)
print('안전구역 인원 : ', person_count - danger_count)
print('위험구역 인원 : ', danger_count)

if danger_count > 0:
    print('경고 : 위험 구역내 사람이 있어요')
else:
    print('정상 : 평화로움')

cv2.imwrite('yolo4_result.jpg', image)

# 시각화
plt.figure(figsize=(10, 10))
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.show()