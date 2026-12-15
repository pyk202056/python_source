# 실습2) 실무형으로 진화 시키면 아래 기능들이 들어간다.
# 차량 클래스 필터링, 이동 방향 계산, 이동 경로 표시, 기준선 통과 카운팅
# 결과 영상 저장, CSV 로그 저장, FPS 표시, 코드 구조화

# 흐름
# 1. YOLO11은 프레임마다 차량을 탐지한다.
# 2. ByteTrack은 프레임 간 같은 차량을 연결해 ID를 부여한다.
# 3. ID별 중심점을 저장하면 이동 경로를 알 수 있다.
# 4. 이전 중심점과 현재 중심점을 비교하면 이동 방향을 알 수 있다.
# 5. 중심점이 기준선을 통과하면 차량 통과 횟수를 카운팅할 수 있다.
# 6. 결과 영상과 CSV 로그를 저장하면 실무 분석 자료로 활용할 수 있다.

# 가장 중요한 실무 포인트
# 이 코드는 단순히 화면에 박스를 그리는 것이 아니라, 추적 결과를 데이터화 함.
#     화면 표시용 AI -> 데이터 분석 가능한 AI  : 이 차이가 중요!

# 차량 카운팅
# 차량의 중심점이 COUNT_LINE_Y 기준선을 위쪽에서 아래쪽으로 확실히 통과하면 차량 1대로 카운트
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

# 1. 기본 설정
MODEL_PATH = "yolo11n.pt"
VIDEO_PATH = "road_car.mp4"    # 분석할 입력 영상 경로
OUTPUT_DIR = Path("outputs")   # 결과 저장 폴더
OUTPUT_DIR.mkdir(exist_ok=True)

# 결과 영상 저장 경로
OUTPUT_VIDEO_PATH = OUTPUT_DIR / "traffic_count_result.mp4"

# COCO 데이터셋 기준 차량 관련 클래스 번호 : car=2, motorcycle=3, bus=5, truck=7
VEHICLE_CLASSES = [2, 3, 5, 7]

# 차량 카운팅 기준선 y좌표 : 화면 위쪽이 y=0, 아래쪽으로 갈수록 y값이 증가함
COUNT_LINE_Y = 300 
# 기준선 주변 흔들림 방지 영역 : 값이 너무 크면 카운트가 잘 안 될 수 있으므로 5 정도 추천
LINE_OFFSET = 5

DISPLAY_WIDTH = 960   # 화면 출력 크기
DISPLAY_HEIGHT = 540
MAX_HISTORY = 30      # 차량별 이동 경로 저장 개수

# 왼쪽 상단 글씨 설정
TEXT_FONT = cv2.FONT_HERSHEY_SIMPLEX
TEXT_SCALE = 1.0
TEXT_THICKNESS = 3
TEXT_COLOR = (0, 255, 0)

LINE_COLOR = (0, 0, 255)      # 기준선 색상
BOX_COLOR = (255, 0, 0)       # 차량 박스 색상
CENTER_COLOR = (0, 255, 255)  # 차량 중심점 색상
TRACK_COLOR = (255, 255, 0)   # 차량 이동 경로 색상

# 2. 전역 상태 변수
track_history = defaultdict(list)  # 차량 ID별 중심점 이동 경로 저장
previous_centers = {} # 차량 ID별 이전 중심점 저장

# 차량 ID별 기준선 위치 상태 저장
# "above"  : 기준선 위쪽, "below"  : 기준선 아래쪽, "neutral": 기준선 근처
track_sides = {}

# 이미 카운트된 차량 ID 저장 : 같은 차량 ID가 여러 번 카운트되지 않도록 방지
counted_ids = set()
vehicle_count = 0   # 전체 차량 카운트

model = YOLO(MODEL_PATH)   # 3. YOLO 모델 로드

cap = cv2.VideoCapture(VIDEO_PATH)  # 4. 입력 영상 열기
if not cap.isOpened():
    print("[오류] 영상을 열 수 없습니다.")
    print(f"영상 경로를 확인 : {VIDEO_PATH}")
    exit()

print(f"[완료] 입력 영상 열기 완료! 입력 영상: {VIDEO_PATH}")
print()

# 5. 입력 영상 정보 확인
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

if fps == 0: fps = 30
print(f"[3단계] 입력 영상정보 확인!  원본 영상크기: {frame_width} x {frame_height}")
print(f"FPS: {fps}")
print()

# 6. 결과 영상 저장 객체 생성
print("[4단계] 결과 영상 저장 객체를 준비하는 중.")
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    str(OUTPUT_VIDEO_PATH),
    fourcc,
    fps,
    (DISPLAY_WIDTH, DISPLAY_HEIGHT)
)
print(f"[완료] 결과영상 저장준비 완료! 저장 경로: {OUTPUT_VIDEO_PATH}")
print()

# 7. 차량 중심점 계산 함수 : bounding box 좌표를 이용해 중심점 계산
def get_center(x1, y1, x2, y2):
    cx = int((x1 + x2) / 2)
    cy = int((y1 + y2) / 2)
    return cx, cy

# 8. 기준선 기준 위치 판단 함수
def get_line_side(cy):
    """
    차량 중심점 cy가 기준선 기준으로 어느 위치에 있는지 판단.
    COUNT_LINE_Y = 300 LINE_OFFSET = 5 라면,
    cy < 295  → above, cy > 305  → below, 295~305   → neutral
    neutral 구간은 기준선 근처 흔들림 구간으로 보고 판단하지 않는다.
    """
    upper_line = COUNT_LINE_Y - LINE_OFFSET
    lower_line = COUNT_LINE_Y + LINE_OFFSET

    if cy < upper_line:
        return "above"
    elif cy > lower_line:
        return "below"
    else:
        return "neutral"

# 9. 차량 카운트 처리 함수
def update_vehicle_count(track_id, cy, frame_index):
    """
    차량 ID별로 기준선 위/아래 상태를 기억했다가, 기준선을 통과한 경우 차량 카운트를 증가.
    현재 코드는 양방향 카운트임.
    above → below : 아래 방향 통과, below → above : 위 방향 통과
    """
    global vehicle_count

    # 현재 차량 중심점이 기준선 기준 어느 영역인지 확인
    current_side = get_line_side(cy)

    # 기준선 근처 neutral 구간이면 상태 판단을 하지 않음
    if current_side == "neutral":
        return

    # 이 차량 ID가 처음 등장한 경우 현재 위치 상태만 저장하고 카운트하지 않음
    if track_id not in track_sides:
        track_sides[track_id] = current_side
        return

    # 이전에 저장된 차량 위치 상태
    previous_side = track_sides[track_id]

    # 이미 카운트된 차량이면 다시 카운트하지 않음
    if track_id in counted_ids:
        track_sides[track_id] = current_side
        return

    # 양방향 기준선 통과 여부 확인
    is_crossed = (
        (previous_side == "above" and current_side == "below") or
        (previous_side == "below" and current_side == "above")
    )

    # 기준선을 통과한 경우
    if is_crossed:
        vehicle_count += 1
        counted_ids.add(track_id)

        print(
            f"[카운트 증가] "
            f"Frame={frame_index}, "
            f"ID={track_id}, "
            f"side={previous_side}->{current_side}, "
            f"cy={cy}, "
            f"total={vehicle_count}"
        )

    # 현재 위치 상태를 저장
    track_sides[track_id] = current_side

# 10. 메인 반복 처리
print("[5단계] 프레임 분석을 시작...")
print("프레임 읽기 → YOLO 차량 탐지 → 중심점 계산 → 기준선 위치 판단 → 카운트 표시")
print()

frame_index = 0
while True:
    ret, frame = cap.read()   # 10-1. 프레임 한 장 읽기

    if not ret:
        print("[완료] 모든 프레임 처리가 끝남.")
        break

    frame_index += 1

    if frame_index % 30 == 1:
        print(f"[프레임 {frame_index}] YOLO 차량 탐지 수행 중...")

    # 10-2. 출력용 크기로 프레임 조정
    frame = cv2.resize(frame, (DISPLAY_WIDTH, DISPLAY_HEIGHT))

    # YOLO tracking 실행
    results = model.track(
        frame,
        persist=True,
        classes=VEHICLE_CLASSES,
        verbose=False
    )

    # 기준선 그리기
    cv2.line(
        frame, (0, COUNT_LINE_Y), (DISPLAY_WIDTH, COUNT_LINE_Y),LINE_COLOR, 3
    )

    cv2.putText(
        frame, "Count Line",(20, COUNT_LINE_Y - 15), TEXT_FONT, 0.8, LINE_COLOR, 2
    )

    # 기준선 흔들림 방지 영역도 얇게 표시
    cv2.line(
        frame, (0, COUNT_LINE_Y - LINE_OFFSET),
        (DISPLAY_WIDTH, COUNT_LINE_Y - LINE_OFFSET), (0, 100, 255), 1
    )

    cv2.line(
        frame, (0, COUNT_LINE_Y + LINE_OFFSET),
        (DISPLAY_WIDTH, COUNT_LINE_Y + LINE_OFFSET), (0, 100, 255), 1
    )

    # 10-5. YOLO 탐지 결과 처리
    if results and results[0].boxes is not None:
        boxes = results[0].boxes

        # 추적 ID가 있어야 차량별 중복 카운트 방지가 가능함
        if boxes.id is not None:
            xyxy_list = boxes.xyxy.cpu().numpy()
            track_ids = boxes.id.cpu().numpy().astype(int)
            class_ids = boxes.cls.cpu().numpy().astype(int)
            confidences = boxes.conf.cpu().numpy()

            for xyxy, track_id, class_id, conf in zip(
                xyxy_list, track_ids, class_ids, confidences ):
                if class_id not in VEHICLE_CLASSES:  # 차량 클래스만 처리
                    continue

                x1, y1, x2, y2 = map(int, xyxy)   # bounding box 좌표
                cx, cy = get_center(x1, y1, x2, y2)  # 차량 중심점 계산
                track_history[track_id].append((cx, cy))  # 차량 이동 경로 저장

                if len(track_history[track_id]) > MAX_HISTORY:
                    track_history[track_id].pop(0)

                update_vehicle_count(track_id, cy, frame_index) # 차량 카운트 판단
                previous_centers[track_id] = (cx, cy)  # 현재 중심점을 이전 중심점으로 저장

                # 차량 박스 그리기
                cv2.rectangle(
                    frame, (x1, y1), (x2, y2), BOX_COLOR, 2
                )
                # 차량 중심점 그리기
                cv2.circle(
                    frame,(cx, cy), 5, CENTER_COLOR, -1
                )

                # 차량 이동 경로 그리기
                points = track_history[track_id]

                for i in range(1, len(points)):
                    cv2.line(
                        frame, points[i - 1], points[i], TRACK_COLOR, 2
                    )

                # 차량 ID, 신뢰도, 현재 위치 상태 표시
                side = get_line_side(cy)
                label = f"ID:{track_id} Conf:{conf:.2f} {side}"

                cv2.putText(
                    frame, label, (x1, y1 - 10), TEXT_FONT, 0.6, BOX_COLOR, 2
                )

    # 10-6. 왼쪽 상단 차량 카운트 표시
    cv2.rectangle(
        frame, (10, 10), (390, 65), (0, 0, 0), -1
    )

    cv2.putText(
        frame, f"Vehicle Count: {vehicle_count}", (20, 50),
        TEXT_FONT, TEXT_SCALE, TEXT_COLOR, TEXT_THICKNESS
    )

    out.write(frame)   # 10-7. 결과 영상 저장
    cv2.imshow("YOLO Vehicle Counting", frame)  # 10-8. 화면 출력

    if cv2.waitKey(1) & 0xFF == ord("q"):
        print("[중단] 사용자가 q 키를 눌러 종료")
        break

print("[6단계] 자원을 정리~~~")
cap.release()
out.release()
cv2.destroyAllWindows()
print("[완료] 프로그램 종료")
print(f"최종 차량 카운트: {vehicle_count}")
print(f"결과 영상 저장 위치: {OUTPUT_VIDEO_PATH}")
