import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import cv2, numpy as np
from ultralytics import YOLO
import matplotlib.pyplot as plt

IMG_PATH = "yolo_imgs/image1.jpg"
OUT_DIR  = "seg_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# [ 모델 로드 ]----------------
model = YOLO("yolo11n-seg.pt")    # nano(seg) - 가볍고 빠름

# [ 입력 이미지 ]----------------
im_bgr = cv2.imread(IMG_PATH)
assert im_bgr is not None, f"이미지 못 읽음: {IMG_PATH}"
H, W = im_bgr.shape[:2]

# [ 추론 ]----------------
# model() 또는 model.predict() 모두 가능. 여기선 단순 호출.
res = model(im_bgr, verbose=False)[0]   # 단일 이미지 결과

# 1) 주석 이미지 저장 ----------------
annotated = res.plot()  # 박스/라벨/마스크 자동 그리기
cv2.imwrite(os.path.join(OUT_DIR, "seg_result.jpg"), annotated)

# 텐서 → 넘파이로 변환(후처리 편의) ----------------
has_masks = (res.masks is not None)

if has_masks:
    # (N, Hm, Wm) 마스크, (N,4) xyxy 박스, (N,) conf, (N,) cls
    masks_np   = res.masks.data.cpu().numpy()         # float [0~1]
    boxes_np   = res.boxes.xyxy.cpu().numpy().astype(int)
    confs_np   = res.boxes.conf.cpu().numpy()
    classes_np = res.boxes.cls.cpu().numpy().astype(int)
else:
    masks_np = boxes_np = confs_np = classes_np = None

# 2) 마스크 오버레이 ----------------
overlay = im_bgr.copy()
if has_masks:
    for m in masks_np:
        m_bin = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0.5
        color_mask = np.zeros_like(overlay)
        color_mask[m_bin] = (0, 255, 0)  # 초록
        overlay = cv2.addWeighted(overlay, 1.0, color_mask, 0.4, 0.0)

cv2.imwrite(os.path.join(OUT_DIR, "seg_overlay.jpg"), overlay)

# 3) 객체별 배경제거 PNG (알파 채널) ----------------
crops_dir = os.path.join(OUT_DIR, "seg_crops")
os.makedirs(crops_dir, exist_ok=True)

if has_masks and len(masks_np) > 0:  # 마스크 결과가 존재하고(인스턴스 ≥ 1)일 때만 수행
    masks_full = np.stack(     
# 원본 이미지 크기(H,W)로 리사이즈한 이진 마스크들을 쌓아 (N,H,W) 배열 생성
        [cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST) > 0.5 for m in masks_np],  
# 각 마스크 m을 (W,H)로 최근접 보간 후 임계값 0.5로 True/False 이진화
        axis=0     # 첫 축(인스턴스 축)으로 스택
    )

    # 각 인스턴스의 (마스크, 박스, 클래스ID, 신뢰도) 순회
    for i, (m_full, box, cls_id, conf) in enumerate(zip(masks_full, boxes_np, classes_np, confs_np)):  
        x1, y1, x2, y2 = map(int, box)  # 박스 좌표를 정수형으로 변환
        # 이미지 경계 클램프
        x1, y1 = max(0, x1), max(0, y1)  # 좌상단 좌표가 이미지 밖으로 나가면 0으로 보정
        x2, y2 = min(W, x2), min(H, y2)  # 우하단 좌표가 이미지 밖이면 (W,H) 경계로 보정
        if x2 <= x1 or y2 <= y1:         # 잘못된(면적 0 이하) 박스는 건너뜀
            continue

        crop_bgr  = im_bgr[y1:y2, x1:x2]  # 원본 BGR 이미지에서 박스 영역만 잘라냄
        crop_mask = (m_full[y1:y2, x1:x2] * 255).astype(np.uint8)  # 같은 영역의 마스크를 0/255(불투명도)로 변환하여 알파에 쓸 준비

        crop_bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)  # BGR → BGRA(알파 채널 추가)
        crop_bgra[..., 3] = crop_mask     # 알파 채널(4번째)에 마스크 적용 → 배경 투명, 객체 불투명
        
        # 클래스 이름(또는 ID) 얻기
        name = model.names[int(cls_id)] if hasattr(model, "names") else str(cls_id)  
        cv2.imwrite(os.path.join(crops_dir, f"crop_{i}_{name}_{conf:.2f}.png"), crop_bgra)  
# 투명 PNG로 저장

# 4) 화면 시각화 (선택) ----------------
# OpenCV(BGR) → Matplotlib(RGB)로 색상 순서 변환해 표시
plt.imshow(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)) 
plt.axis("off")
plt.title("YOLOv8 Segmentation (yolov8n-seg.pt)")
plt.show()

# 5) 의미론적 색상 지도(semantic-like) ----------------
sem_canvas = np.zeros((H, W, 3), dtype=np.uint8)  # 최종 색상 지도(3채널) 초기화 (0=검정)
conf_map   = np.zeros((H, W), dtype=np.float32)   # 각 픽셀에 현재 선택된 인스턴스의 confidence를 기록할 맵

def class_color(c: int):  # 클래스 ID로부터 고정 색상 생성하는 간단한 해시 함수
    # 고정 해시 색상
    return ((37*c) % 256, (17*c) % 256, (91*c) % 256)   # (B,G,R) 형태의 색상 튜플 반환

if has_masks and len(masks_np) > 0:  # 마스크가 있을 때만 의미론적 지도 생성
    # 위에서 만든 masks_full 재사용.  각 인스턴스(마스크, 클래스, 신뢰도) 순회
    for m_full, cls_id, conf in zip(masks_full, classes_np, confs_np): 
        color  = class_color(int(cls_id))    # 클래스별 고정 색상 계산
        update = m_full & (conf > conf_map)  # 이번 인스턴스의 conf가 더 큰 픽셀만 업데이트(True) (브로드캐스팅)
        sem_canvas[update] = color    # 색상 지도에서 해당 픽셀을 인스턴스의 클래스 색으로 채움
        conf_map[update]   = conf      # 해당 픽셀의 최고 신뢰도를 현재 인스턴스 conf로 갱신

cv2.imwrite(os.path.join(OUT_DIR, "seg_mask_semantic.png"), sem_canvas)

"""
return ((37*c) % 256, (17*c) % 256, (91*c) % 256) 
여기서 37, 17, 91 같은 숫자는 임의로 고른 서로 다른 소수/정수 계수예요. 목적은 클래스 ID (c)마다 다른 색상을 뽑아내기 위해 간단한 “해시(hash)” 역할을 하도록 곱셈 후 256(픽셀 색상 범위 0~255)으로 나눈 나머지를 사용.  동작 원리: 예를 들어 클래스 ID가 0, 1, 2, 3 …일 때:
B = (37 * c) % 256 , G = (17 * c) % 256 , R = (91 * c) % 256
이렇게 계산하면, 각 클래스마다 다른 (B,G,R) 색상이 나온다.
즉, 클래스 0 → (0, 0, 0) → 검정
  클래스 1 → (37, 17, 91) ,   클래스 2 → (74, 34, 182),   클래스 3 → (111, 51, 17)
  클래스 4 → (148, 68, 108)  이런 식으로 계속 달라져요.
왜 이런 숫자를 골랐을까?
37, 17, 91은 서로 배수 관계가 없기 때문에 색상이 반복되더라도 서로 다른 조합이 많이 나온다. 256으로 나머지를 취하기 때문에 항상 0~255 범위 안에 들어온다. 딥러닝 논문이나 구현에서 자주 쓰는 “간단한 난수 해시 테크닉” 중 하나예요. (고정된 시드처럼 재현성 있는 색상 매핑)
"""
