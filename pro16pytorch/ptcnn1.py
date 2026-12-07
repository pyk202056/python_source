# !nvidia-smi   # NVIDIA GPU 확인

# !uname -r               # Linux 커널 확인
print()
# !cat /etc/os-release    # Linux 운영체제 확인
print()
# !lsb_release -a         # Linux 배포판 상세 정보 확인
print()

import torch
print(torch.__version__)  # PyTorch 버전 확인
print('CUDA 사용 가능 :', torch.cuda.is_available())
print('CUDA 버전 :', torch.version.cuda)
if torch.cuda.is_available():
    print('GPU 이름 :', torch.cuda.get_device_name(0))



# 합성곱(Convolution)의 이해
# - Filter: 이미지의 어떤 특징을 추출할지 결정하는 가중치 행렬
# - Stride: 필터가 이동하는 간격
# - Padding: 이미지 가장자리에 추가하는 영역으로, 출력 크기와 경계 처리에 영향을 줌

import matplotlib.pyplot as plt
import numpy as np
from skimage import io
from skimage.color import rgb2gray
from skimage.transform import resize

# 이미지 불러오기 및 전처리
im = io.imread('images.jpeg')
print('원본 이미지 크기 :', im.shape)

# 컬러 이미지를 흑백 이미지로 변환
if im.ndim == 3: im = rgb2gray(im[:, :, :3])

im = resize(im, (64, 64))
print('변환된 이미지 크기 :', im.shape)

# 합성곱 필터 정의
# 1) 수평 경계선 검출 필터
horizontal_filter = np.array([
    [ 1,  1,  1],
    [ 0,  0,  0],
    [-1, -1, -1]
])

# 2) 수직 경계선 검출 필터
vertical_filter = np.array([
    [ 1,  0, -1],
    [ 1,  0, -1],
    [ 1,  0, -1]
])

# 3) 블러(평균) 필터 : 이미지의 주변 픽셀값을 평균 내어 이미지를 부드럽고 흐릿하게 함
blur_filter = np.ones((3, 3)) / 9

# 합성곱 연산 함수 ----------------------------------
def apply_filter(image, filter_kernel, stride=1, padding=1):
    kernel_size = filter_kernel.shape[0]  # 필터 크기

    # Padding : 이미지 가장자리에 0 추가
    im_pad = np.pad(image, pad_width=padding, mode='constant')
    # print(im_pad)

    # 출력 이미지 크기 계산
    out_h = (image.shape[0] + 2 * padding - kernel_size) // stride + 1
    out_w = (image.shape[1] + 2 * padding - kernel_size) // stride + 1
    # print(out_h, ' ', out_w)   # 64     64

    # 결과를 저장할 배열 생성
    new_image = np.zeros((out_h, out_w))

    # 필터를 이동시키며 연산
    for i in range(out_h):
        for j in range(out_w):
            # Stride를 적용한 시작 위치
            row = i * stride
            col = j * stride

            # 현재 위치의 3×3 영역 추출
            region = im_pad[
                row:row + kernel_size,
                col:col + kernel_size
            ]

            # 이미지 영역과 필터를 원소별로 곱한 후 합산
            new_image[i, j] = np.sum(region * filter_kernel)

    return new_image


# 4. 필터 적용 ---
horizontal_image = apply_filter(im, horizontal_filter, stride=1, padding=1)
# print('horizontal_image : ', horizontal_image)

vertical_image = apply_filter(im, vertical_filter, stride=1, padding=1)
blur_image = apply_filter(im, blur_filter, stride=1, padding=1)

# 5. 원본 이미지와 필터 적용 결과 비교
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(im, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(2, 2, 2)
plt.imshow(horizontal_image, cmap='gray')
plt.title('Horizontal Edge Filter')
plt.axis('off')

plt.subplot(2, 2, 3)
plt.imshow(vertical_image, cmap='gray')
plt.title('Vertical Edge Filter')
plt.axis('off')

plt.subplot(2, 2, 4)
plt.imshow(blur_image, cmap='gray', vmin=0, vmax=1)
plt.title('Blur Filter')
plt.axis('off')

plt.tight_layout()
plt.show()

# 6. Stride에 따른 출력 크기 비교
print('\nStride 비교 =====')
for stride in [1, 2, 3]:
    result = apply_filter(im, horizontal_filter, stride=stride, padding=1)
    print(f'Stride={stride}, 출력 크기={result.shape}')

# 7. Padding에 따른 출력 크기 비교
print('\nPadding 비교 =====')
for padding in [0, 1, 2]:
    result = apply_filter(im, horizontal_filter, stride=1, padding=padding)
    print(f'Padding={padding}, 출력 크기={result.shape}')

# 참고 : 이 실습은 필터를 뒤집지 않는 상호상관(Cross-Correlation) 방식이다.
# CNN에서는 이를 관례적으로 합성곱이라고 부른다.
# 실제 CNN에서는 nn.Conv2d()를 사용하여 필터의 가중치를 역전파로 자동 학습한다