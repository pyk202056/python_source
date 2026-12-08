# AI Personal Trainer : YOLOv8 Pose Estimation
# 스쿼트 운동 횟수 자동 측정 및 운동 분석 시스템
# OLO Pose Estimation 관절 인덱스
# YOLOv8 Pose Estimation은 COCO 형식의 17개 신체 특징점을 사용합니다. keypoints.xy를 통해 픽셀 좌표를 추출할 수 있습니다.
# 신체 부위	    왼쪽 인덱스	    오른쪽 인덱스
# 코 (Nose)	        0	            0
# 눈 (Eye)	        1	            2
# 귀 (Ear)	        3	            4
# 어깨 (Shoulder)	5	            6
# 팔꿈치 (Elbow)	7	            8
# 손목 (Wrist)	    9	            10
# 골반 (Hip)	    11	            12
# 무릎 (Knee)	    13	            14
# 발목 (Ankle)	    15	            16

# 처음에는 한 사람이 운동하는 10~20초 정도의 측면 영상으로 실습하는 것이 좋습니다.
# 실습 시 주의사항: 아래 코드는 한 사람을 대상으로 설계했으며, 여러 사람이 등장하면 분석 대상이 바뀔 수 있습니다. 
# 무릎 각도 90도와 160도는 교육용 기준이므로 영상에 맞게 조정해야 합니다. 
# 음성 안내는 영상 분석 완료 후 제공되며 인터넷 연결이 필요합니다. 
# 실제 운동 영상을 대상으로 전체 코드를 실행 검증하지는 않았습니다.

# 1. 필요한 라이브러리 설치
# !pip install -q ultralytics opencv-python matplotlib pandas gTTS

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import subprocess
import shutil

from ultralytics import YOLO
from gtts import gTTS
# from google.colab import files
from IPython.display import Video, Audio, display


# 2. 실행 환경 및 운동 설정
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
print('사용 장치 : ', device)

UP_ANGLE = 160          # 무릎 각도가 160도 이상이면 일어선 상태
DOWN_ANGLE = 90         # 무릎 각도가 90도 이하이면 앉은 상태
KEYPOINT_CONF = 0.5     # 관절 좌표의 최소 신뢰도
TARGET_COUNT = 10       # 목표 스쿼트 횟수

RESULT_DIR = './fitness_result'
os.makedirs(RESULT_DIR, exist_ok=True)  # 결과 저장 폴더 생성

# 3. 운동 동영상 파일 업로드
print('\n스쿼트 운동 동영상(MP4)을 업로드하세요.')
# uploaded = files.upload()  # 로컬 컴퓨터에서 동영상 파일 선택
# if not uploaded:
#     raise SystemExit('업로드된 동영상이 없습니다.')
# video_path = next(iter(uploaded))  # 업로드한 첫 번째 파일명 추출

# 이미 동영상 파일이 존재하는 경우 아래 코드 사용 가능
video_path = 'squats.mp4'
print('분석할 동영상 : ', video_path)

# 4. YOLOv8 Pose Estimation 모델 불러오기
model = YOLO('yolov8n-pose.pt')  # 사람의 17개 신체 특징점 추출 모델
model.to(device)                # 모델을 GPU 또는 CPU로 이동
print('모델 클래스 : ', model.names)

# 5. 관절 각도 계산 함수
# A, B, C 세 점을 이용하여 중심점 B의 각도 계산
# 무릎 각도   : 골반(A), 무릎(B), 발목(C)
# 팔꿈치 각도 : 어깨(A), 팔꿈치(B), 손목(C)
def calculate_angle(a, b, c):
    a = np.array(a, dtype=np.float64)  # 첫 번째 관절 좌표
    b = np.array(b, dtype=np.float64)  # 중심 관절 좌표
    c = np.array(c, dtype=np.float64)  # 세 번째 관절 좌표

    ba = a - b  # 중심점 B에서 A로 향하는 벡터
    bc = c - b  # 중심점 B에서 C로 향하는 벡터

    dot_product = np.dot(ba, bc)  # 두 벡터의 내적 계산

    norm_ba = np.linalg.norm(ba)  # BA 벡터의 크기
    norm_bc = np.linalg.norm(bc)  # BC 벡터의 크기

    # 벡터의 크기가 0이면 각도 계산 불가
    if norm_ba == 0 or norm_bc == 0:
        return None

    cosine = dot_product / (norm_ba * norm_bc)  # cos(theta) 계산

    cosine = np.clip(cosine, -1.0, 1.0)  # 부동소수점 오차 방지

    angle = np.arccos(cosine)  # 역코사인 함수로 라디안 각도 계산
    angle = np.degrees(angle)  # 라디안을 degree 단위로 변환

    return float(angle)


# 각도 계산 함수 테스트
test_angle = calculate_angle([100, 100], [100, 200], [200, 200])
print('각도 계산 테스트 : ', test_angle)  # 90.0


# 6. 신뢰도가 높은 관절 선택 함수
# 측면 영상에서는 반대쪽 관절이 가려질 수 있으므로
# 좌우 관절 중 신뢰도가 높은 쪽을 선택한다.
def get_best_angle(keypoints, confidences,
        left_indices, right_indices, threshold=0.5):
    # 왼쪽 관절들의 평균 신뢰도
    left_conf = np.mean(confidences[left_indices])

    # 오른쪽 관절들의 평균 신뢰도
    right_conf = np.mean(confidences[right_indices])

    # 각 관절의 신뢰도가 모두 threshold 이상인지 판단
    left_valid = np.all(confidences[left_indices] >= threshold)
    right_valid = np.all(confidences[right_indices] >= threshold)

    if left_valid and (not right_valid or left_conf >= right_conf):
        indices = left_indices  # 왼쪽 관절 선택
        side = 'LEFT'
    elif right_valid:
        indices = right_indices  # 오른쪽 관절 선택
        side = 'RIGHT'
    else:
        return None, None, None  # 관절의 신뢰도가 낮으면 계산하지 않음

    a, b, c = keypoints[indices]  # 세 관절의 x, y 좌표 추출

    if not np.isfinite([a, b, c]).all():
        return None, None, None  # 비정상 좌표 제외

    angle = calculate_angle(a, b, c)  # 관절 각도 계산

    return angle, b, side  # 각도, 중심 관절 위치, 좌우 방향 반환

# 7. 동영상 파일 열기
cap = cv2.VideoCapture(video_path)  # 동영상 파일 읽기 객체 생성

if not cap.isOpened():
    raise RuntimeError('동영상을 불러올 수 없습니다.')

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))    # 영상 가로 크기
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))  # 영상 세로 크기
fps = cap.get(cv2.CAP_PROP_FPS)                  # 초당 프레임 수

if not np.isfinite(fps) or fps <= 0:
    fps = 30.0  # FPS 정보를 확인할 수 없는 경우 기본값 사용

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 전체 프레임 수
print('\n===== 동영상 정보 =====')
print('가로 크기 : ', width)
print('세로 크기 : ', height)
print('FPS : ', fps)
print('전체 프레임 수 : ', total_frames)
print('예상 동영상 길이 : ', round(total_frames / fps, 2), '초')

# 8. 분석 결과 동영상 저장 설정
output_path = os.path.join(RESULT_DIR, 'squat_result.mp4')
fourcc = cv2.VideoWriter_fourcc(*'mp4v')  # MP4 동영상 코덱 지정
out = cv2.VideoWriter(
    output_path,       # 결과 동영상 저장 경로
    fourcc,            # 영상 압축 코덱
    fps,               # 초당 프레임 수
    (width, height)    # 동영상 해상도
)

if not out.isOpened():
    cap.release()
    raise RuntimeError('동영상 저장 설정에 실패했습니다.')

# 9. 운동 분석에 사용할 변수 초기화
frame_count = 0          # 현재까지 처리한 프레임 수
squat_count = 0          # 스쿼트 운동 횟수
stage = None             # 운동 진행 상태 (None / UP / DOWN)

records = []             # 프레임별 관절 각도 및 운동 상태 기록
exercise_events = []     # 스쿼트 1회 완료 시점 기록

previous_rep_time = None  # 이전 스쿼트 완료 시간
print('\nAI 헬스 트레이너 분석 시작!')

# 10. 동영상 프레임 단위 분석 (핵심 코드)
try:
    while cap.isOpened():
        ret, frame = cap.read()  # 동영상에서 프레임 한 장 읽기

        if not ret:
            break  # 더 이상 읽을 프레임이 없으면 반복문 종료

        frame_count += 1
        video_time = (frame_count - 1) / fps  # 현재 영상 재생 시간(초)

        # 10-1. YOLO Pose Estimation 수행
        results = model(
            frame,
            conf=0.5,         # 사람 객체 감지 최소 신뢰도
            imgsz=640,        # 모델 입력 이미지 크기
            device=device,    # GPU 또는 CPU 사용
            verbose=False     # 프레임별 추론 메시지 출력하지 않음
        )

        result = results[0]  # 첫 번째 이미지에 대한 추론 결과

        # Bounding Box, 신체 특징점, 관절 연결선 자동 시각화
        annotated_frame = result.plot()

        knee_angle = None   # 무릎 각도 초기화
        elbow_angle = None  # 팔꿈치 각도 초기화

        knee_side = None
        elbow_side = None

        posture = 'NOT DETECTED'     # 기본 운동 상태
        status_color = (0, 165, 255)  # 주황색(BGR)

        # 10-2. 사람 및 관절이 감지되었는지 확인
        if (
            result.keypoints is not None
            and result.boxes is not None
            and len(result.keypoints.xy) > 0
            and len(result.boxes) > 0
            and result.keypoints.conf is not None
        ):
            # 감지된 사람의 Bounding Box 좌표 추출
            boxes = result.boxes.xyxy.cpu().numpy()

            # 각 Bounding Box의 면적 계산
            box_areas = (
                (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            )

            # 여러 사람이 감지되면 가장 크게 감지된 사람 선택
            person_idx = np.argmax(box_areas)

            # 선택한 사람의 신체 특징점 좌표
            keypoints = (result.keypoints.xy[person_idx].cpu().numpy())  # shape : (17, 2)

            # 선택한 사람의 관절별 신뢰도
            confidences = (result.keypoints.conf[person_idx].cpu().numpy())  # shape : (17,)

            # 10-3. 무릎 각도 계산
            # 왼쪽 : 골반(11), 무릎(13), 발목(15),   오른쪽 : 골반(12), 무릎(14), 발목(16)
            knee_angle, knee_point, knee_side = get_best_angle(
                keypoints,
                confidences,
                left_indices=[11, 13, 15],
                right_indices=[12, 14, 16],
                threshold=KEYPOINT_CONF
            )

            # 10-4. 팔꿈치 각도 계산
            # 왼쪽 : 어깨(5), 팔꿈치(7), 손목(9),  오른쪽 : 어깨(6), 팔꿈치(8), 손목(10)
            elbow_angle, elbow_point, elbow_side = get_best_angle(
                keypoints,
                confidences,
                left_indices=[5, 7, 9],
                right_indices=[6, 8, 10],
                threshold=KEYPOINT_CONF
            )

            # 10-5. 스쿼트 운동 상태 및 횟수 계산
            if knee_angle is not None:
                # ① 일어선 상태 : 무릎 각도 160도 이상
                if knee_angle >= UP_ANGLE:
                    posture = 'UP'
                    status_color = (0, 255, 0)  # 초록색

                    # 이전 상태가 DOWN이면 스쿼트 1회 완료
                    if stage == 'DOWN':
                        squat_count += 1  # 운동 횟수 증가

                        # 이전 운동 완료 시점과의 시간 차이
                        rep_interval = (
                            video_time - previous_rep_time
                            if previous_rep_time is not None else None
                        )

                        # 운동 완료 기록 저장
                        exercise_events.append({
                            'count': squat_count,
                            'video_time': round(video_time, 2),
                            'interval_sec': (
                                round(rep_interval, 2)
                                if rep_interval is not None else None
                            )
                        })

                        previous_rep_time = video_time

                        print(
                            f'[운동 완료] 스쿼트 {squat_count}회 | '
                            f'{video_time:.2f}초'
                        )

                        if squat_count == TARGET_COUNT:
                            print('목표 운동 횟수를 달성했습니다!')

                    stage = 'UP'  # 현재 운동 단계 기록

                # ② 앉은 상태 : 무릎 각도 90도 이하
                elif knee_angle <= DOWN_ANGLE:
                    posture = 'DOWN'
                    status_color = (0, 255, 255)  # 노란색

                    # 먼저 일어선 상태가 확인된 경우에만 인정
                    if stage == 'UP':
                        stage = 'DOWN'

                # ③ 일어선 상태와 앉은 상태 사이
                else:
                    posture = 'MOVING'
                    status_color = (255, 200, 0)

                # 10-6. 무릎 위치 및 각도 표시
                knee_x, knee_y = map(int, knee_point)

                cv2.circle(
                    annotated_frame,
                    (knee_x, knee_y),  # 무릎 관절 위치
                    7,                # 원의 반지름
                    (0, 255, 255),    # 노란색
                    -1                # 원 내부 채우기
                )

                cv2.putText(
                    annotated_frame,
                    f'Knee: {knee_angle:.1f} deg',
                    (knee_x + 10, max(20, knee_y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,              # 글자 크기
                    (0, 255, 255),    # 글자 색상
                    2                 # 글자 두께
                )
            else:
                posture = 'LOW CONFIDENCE'


            # 10-7. 팔꿈치 위치 및 각도 표시
            if elbow_angle is not None:
                elbow_x, elbow_y = map(int, elbow_point)

                cv2.circle(
                    annotated_frame,
                    (elbow_x, elbow_y),
                    7,
                    (255, 255, 0),
                    -1
                )  # 팔꿈치 관절 위치를 원으로 표시

                cv2.putText(
                    annotated_frame,
                    f'Elbow: {elbow_angle:.1f} deg',
                    (elbow_x + 10, max(20, elbow_y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

        # 관절 감지 실패 시 운동 단계 초기화
        # 감지 실패 전후의 자세가 연결되어 잘못 계산되는 것을 방지
        if knee_angle is None:
            stage = None

        # 10-8. 화면 상단에 운동 정보 패널 생성
        overlay = annotated_frame.copy()  # 반투명 효과를 위한 이미지 복사
        cv2.rectangle(
            overlay,
            (0, 0),
            (width - 1, min(165, height - 1)),
            (0, 0, 0),  # 검은색 배경
            -1
        )

        annotated_frame = cv2.addWeighted(
            overlay, 0.65,
            annotated_frame, 0.35,
            0
        )  # 두 이미지를 합성하여 반투명 배경 생성


        # 프로그램 제목
        cv2.putText(
            annotated_frame,'AI PERSONAL TRAINER', (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
        )

        # 스쿼트 횟수 및 목표 횟수 표시
        cv2.putText(
            annotated_frame,
            f'SQUAT COUNT: {squat_count} / {TARGET_COUNT}', (15, 65),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
        )

        # 현재 운동 상태 표시
        cv2.putText(
            annotated_frame, f'STATUS: {posture}', (15, 95),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2
        )

        # 무릎 각도 문자열 생성
        knee_text = (
            f'{knee_angle:.1f} deg' if knee_angle is not None else 'N/A'
        )

        cv2.putText(
            annotated_frame, f'KNEE ANGLE: {knee_text}', (15, 125),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )

        # 목표 운동 횟수 달성 여부 판단
        if squat_count >= TARGET_COUNT:
            message = 'TARGET ACHIEVED!'
            message_color = (0, 255, 0)
        else:
            message = f'VIDEO TIME: {video_time:.1f} sec'
            message_color = (255, 255, 255)

        cv2.putText(
            annotated_frame, message, (15, 150),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, message_color, 2
        )

        # 10-9. 목표 운동 진행률 표시
        progress = min(squat_count / TARGET_COUNT, 1.0)
        bar_width = int(width * 0.6)  # 진행률 막대 전체 너비
        bar_x = 15
        bar_y = height - 30

        # 진행률 막대 배경
        cv2.rectangle(
            annotated_frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + 15),
            (100, 100, 100), -1
        )

        # 현재 운동 진행률만큼 초록색 표시
        if progress > 0:
            cv2.rectangle(
                annotated_frame, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + 15),
                (0, 255, 0), -1
            )

        cv2.putText(
            annotated_frame, f'{progress * 100:.0f}%',
            (bar_x + bar_width + 10, bar_y + 13), cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 1
        )

        # 10-10. 프레임별 운동 분석 결과 기록
        records.append({
            'frame': frame_count,
            'video_time': round(video_time, 3),

            'knee_angle': (
                round(knee_angle, 2) if knee_angle is not None else None
            ),

            'elbow_angle': (
                round(elbow_angle, 2) if elbow_angle is not None else None
            ),

            'knee_side': knee_side,
            'elbow_side': elbow_side,
            'posture': posture,
            'squat_count': squat_count
        })

        # 10-11. 분석 프레임을 동영상 파일에 저장
        out.write(annotated_frame)  # 분석된 프레임 한 장 저장

        # 100 프레임마다 처리 현황 출력
        if frame_count % 100 == 0:
            print(
                f'처리 프레임 : {frame_count}/{total_frames} | '
                f'스쿼트 : {squat_count}회'
            )
finally:
    cap.release()  # 동영상 읽기 객체 자원 해제
    out.release()  # 동영상 저장 객체 자원 해제

if frame_count == 0:
    raise RuntimeError('분석할 수 있는 동영상 프레임이 없습니다.')

print('\n===== AI 운동 분석 완료 =====')
print('전체 처리 프레임 : ', frame_count)
print('총 스쿼트 횟수 : ', squat_count)
print('결과 동영상 : ', output_path)

# 11. 운동 분석 결과 CSV 파일 저장
df = pd.DataFrame(records, columns=[
    'frame', 'video_time', 'knee_angle', 'elbow_angle',
    'knee_side', 'elbow_side', 'posture', 'squat_count'
])  # 프레임별 분석 기록을 DataFrame으로 변환

csv_path = os.path.join(RESULT_DIR, 'exercise_log.csv')

df.to_csv(
    csv_path,
    index=False,           # DataFrame 인덱스 저장하지 않음
    encoding='utf-8-sig'   # 엑셀에서 한글 깨짐 방지
)

# 운동 1회 완료 시점의 기록
event_df = pd.DataFrame(exercise_events, columns=[
    'count', 'video_time', 'interval_sec'
])

event_path = os.path.join(RESULT_DIR, 'exercise_events.csv')
event_df.to_csv(event_path, index=False, encoding='utf-8-sig')
print('\n운동 분석 기록 =====')
display(df.head(10))  # 프레임별 운동 분석 결과
print('\n스쿼트 완료 기록 =====')
display(event_df)     # 스쿼트 횟수가 증가한 시점 확인

# 12. 운동 결과 통계 분석
total_time = frame_count / fps  # 분석한 영상 길이(초)
final_count = squat_count  # 최종 운동 횟수
achievement_rate = final_count / TARGET_COUNT * 100  # 목표 달성률

valid_knee_angles = df['knee_angle'].dropna()  # 결측값 제거
valid_elbow_angles = df['elbow_angle'].dropna()
print('\nAI FITNESS REPORT ==========')
print(f'전체 분석 영상 길이 : {total_time:.2f}초')
print(f'전체 스쿼트 횟수 : {final_count}회')
print(f'목표 운동 횟수 : {TARGET_COUNT}회')
print(f'목표 달성률 : {achievement_rate:.1f}%')

if not valid_knee_angles.empty:
    print('\n[무릎 각도 분석]')
    print(f'평균 각도 : {valid_knee_angles.mean():.2f}도')
    print(f'최소 각도 : {valid_knee_angles.min():.2f}도')
    print(f'최대 각도 : {valid_knee_angles.max():.2f}도')

if not valid_elbow_angles.empty:
    print('\n[팔꿈치 각도 분석]')
    print(f'평균 각도 : {valid_elbow_angles.mean():.2f}도')
    print(f'최소 각도 : {valid_elbow_angles.min():.2f}도')
    print(f'최대 각도 : {valid_elbow_angles.max():.2f}도')

# 운동 완료 시점 사이의 평균 시간
intervals = event_df['interval_sec'].dropna()

if not intervals.empty:
    print(f'\n평균 반복 운동 간격 : {intervals.mean():.2f}초')

if final_count >= TARGET_COUNT:
    print('\n목표 운동 횟수를 달성했습니다!')
else:
    print(f'\n목표 달성까지 {TARGET_COUNT - final_count}회 남았습니다.')

# 13. 운동 각도 변화 그래프 시각화
plt.figure(figsize=(14, 5))
plt.plot(
    df['video_time'], df['knee_angle'], label='Knee Angle', color='royalblue'
)  # 시간에 따른 무릎 각도 변화

plt.plot(
    df['video_time'], df['elbow_angle'], label='Elbow Angle', color='orange', alpha=0.7
)  # 시간에 따른 팔꿈치 각도 변화

plt.axhline(
    y=UP_ANGLE, color='green', linestyle='--', label='UP Threshold'
)  # 일어선 자세 판단 기준선

plt.axhline(
    y=DOWN_ANGLE, color='red', linestyle='--', label='DOWN Threshold'
)  # 앉은 자세 판단 기준선

# 스쿼트 1회 완료 시점마다 세로 점선 표시
for t in event_df['video_time']:
    plt.axvline(x=t, color='gray', linestyle=':', alpha=0.5)

plt.title('Joint Angle Analysis')
plt.xlabel('Video Time (sec)')
plt.ylabel('Angle (degree)')
plt.ylim(0, 190)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(os.path.join(RESULT_DIR, 'joint_angle_graph.png'), dpi=150)  # 그래프 이미지 파일 저장
plt.show()

# 14. 누적 스쿼트 운동 횟수 시각화
plt.figure(figsize=(12, 4))
plt.step(
    df['video_time'],
    df['squat_count'],
    where='post',          # 운동 완료 시점에서 횟수 증가
    color='royalblue',
    linewidth=2,
    label='Squat Count'
)  # 계단형 그래프

plt.axhline(
    y=TARGET_COUNT, color='red', linestyle='--', label='Target Count'
)  # 목표 운동 횟수 표시

plt.title('Squat Count History')
plt.xlabel('Video Time (sec)')
plt.ylabel('Squat Count')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(os.path.join(RESULT_DIR, 'squat_count_graph.png'), dpi=150)
plt.show()

# 15. 운동 상태 TTS 음성 안내
if valid_knee_angles.empty:
    message = (
        '운동 영상을 분석했지만 관절 위치를 정확하게 확인하지 못했습니다. '
        '전신이 잘 보이는 측면 운동 영상으로 다시 시도해 주세요.'
    )
elif final_count >= TARGET_COUNT:
    message = (
        f'수고하셨습니다. '
        f'총 {final_count}회의 스쿼트 운동을 완료했습니다. '
        f'목표 운동 횟수를 달성하셨습니다. '
    )
else:
    message = (
        f'운동 분석이 완료되었습니다. '
        f'총 {final_count}회의 스쿼트 운동이 감지되었습니다. '
        f'목표 달성까지 {TARGET_COUNT - final_count}회 남았습니다. '
        f'무리하지 말고 자신의 운동 속도에 맞춰 진행하세요.'
    )
print('\n===== AI 음성 안내 =====')
print(message)

try:
    tts = gTTS(text=message, lang='ko')  # 한국어 음성 생성 객체
    audio_path = os.path.join(RESULT_DIR, 'fitness_report.mp3')
    tts.save(audio_path)  # MP3 음성 파일 저장
    display(Audio(audio_path, autoplay=True))  # Colab에서 음성 재생
except Exception as e:
    print('음성 안내 생성 실패 : ', e)

# 16. 분석 결과 동영상 H.264 코덱 변환
final_video_path = os.path.join(RESULT_DIR, 'squat_final.mp4')

# OpenCV의 mp4v 코덱은 웹 브라우저에서 재생되지 않을 수 있음
# FFmpeg를 이용하여 브라우저 호환성이 높은 H.264로 변환
command = [
    'ffmpeg',
    '-y',                  # 기존 파일이 있으면 덮어쓰기
    '-i', output_path,     # 입력 동영상 파일
    '-c:v', 'libx264',      # H.264 영상 코덱 사용
    '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',  # 가로, 세로를 짝수로 보정
    '-pix_fmt', 'yuv420p',  # 브라우저 호환 픽셀 형식
    '-movflags', '+faststart',
    final_video_path
]

conversion_success = False
try:
    subprocess.run(command, check=True, capture_output=True)  # FFmpeg 명령어 실행
    conversion_success = True
    print('\n동영상 변환 완료 : ', final_video_path)
except Exception as e:
    print('동영상 변환 실패 : ', e)

# 17. 분석 결과 동영상 재생
print('\nAI 헬스 트레이너 분석 결과 =====')

if conversion_success:
    display(Video(final_video_path, embed=True, width=800)
    )  # Colab에서 분석된 동영상 재생
else:
    print('원본 분석 결과 파일을 다운로드하여 재생하세요.')
    print(output_path)

# 18. 전체 결과 파일 ZIP 압축 및 다운로드
zip_path = shutil.make_archive(
    'fitness_result',    # 압축 파일 이름
    'zip',               # 압축 형식
    RESULT_DIR           # 압축할 폴더
)

print('\n전체 결과 파일 =====')
for filename in sorted(os.listdir(RESULT_DIR)):
    print('-', filename)

print('\n압축 파일 생성 완료 : ', zip_path)

# 결과 파일 다운로드가 필요한 경우 아래 주석 제거
# files.download(zip_path)
print('\nAI Personal Trainer 프로그램 종료!')