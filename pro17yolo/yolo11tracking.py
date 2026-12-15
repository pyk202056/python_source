# YOLO Tracking이란?
# 동영상이나 실시간 카메라 영상에서 객체를 탐지하고, 각 객체에 
# 고유한 ID(Track ID)를 부여하여 연속된 프레임에서 이동 경로를 
# 추적하는 기술로 단순히 객체의 종류와 위치를 탐지하는 것을 넘어, 
# 이전 프레임과 현재 프레임의 객체가 동일한 객체인지 판단한다.
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
from ultralytics import YOLO

model = YOLO('yolo11n.pt')

video_path = 'road_car.mp4'
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print('동영상 확인불가')
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(
        source = frame,   # 한 장의 이미지(프레임)를 기억
        persist = True,    # 여러 프레임에서 추적 정보를 유지(Tracking ID)
        tracker = 'bytetrack.yaml',   # 객체 추적 알고리즘 중 하나
        verbose = False    # 로그 출력 X
    )

    result = results[0]   # YOLO 결과 리스트에서 첫번째 결과 기억

    # 박스정보(이미지 디텍션)와 추적ID가 있는 경우
    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        ids = result.boxes.id.cpu().numpy().astype(int)

        # 탐지된 객체들의 클래스 번호 얻기
        class_id = result.boxes.cls.cpu().numpy().astype(int)

        # 박스좌표, 추적ID, 클래스 번호를 하나로 묶어 반복 처리
        for box, track_id, class_id in zip(boxes, ids, class_id):
            x1, y1, x2, y2 = map(int, box)
            class_name = result.names[class_id]  # 예) 0 -> 'person'
            print(f'ID:{track_id} class:{class_name} box:{x1}{y1}{x2}{y2}')

    # 욜로가 탐지한 결과 이미지 출력
    annotated_frame = result.plot()

    display_frame = cv2.resize(annotated_frame, (960, 540))
    cv2.imshow('YOLO Tracking', display_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()   # 자원 해제
cv2.destroyAllWindows()
