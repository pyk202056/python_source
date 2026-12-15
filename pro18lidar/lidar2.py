# Gymnasium 환경 사용
# :강화학습(RL) 에이전트를 훈련하고 알고리즘을 비교·검증하기 위한 표준 파이썬 라이브러리이자 시뮬레이션 환경 모음
# 이전 소스와 달리 에이전트를 이동하는 실습

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# pip install gymnasium
import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces # 행동공간과 관측공간을 정의
import matplotlib.pyplot as plt

# ---------- 환경/에이전트 설정 ---------- 
WORLD_W, WORLD_H = 20.0, 15.0    # 세계 크기 (가로 20, 세로 15) 
WALL_THICK = 0.5  # 벽 두께

# 원형 장애물 (중심 x, 중심 y, 반지름 r)  
OBSTACLES = [ 
    (6.0, 4.0, 1.0),    # (6,4) 위치 반지름 1.0 장애물 
    (12.0, 10.0, 1.5),  # (12,10) 위치 반지름 1.5 장애물 
    (15.0, 5.0, 1.0),   # (15,5) 위치 반지름 1.0 장애물 
]

NUM_RAYS  = 20 
FOV = np.deg2rad(150)
MAX_RANGE = 8.0      # 라이다 탐지 최대 거리 
STEP = 0.05          # 레이 전진 단위 거리 (세밀할수록 정확 ↑). 레이가 0.05m씩 전진하며 충돌 여부 검사 

def inside_world(x, y):  # (x,y)가 시뮬레이터 경계 안에 있는지 검사 
    # (x, y) 좌표가 0 ≤ x ≤ 20, 0 ≤ y ≤ 15 범위 안에 있으면 벽안쪽  그 밖이면 충돌(벽에 부딪힘)으로 처리. 
    return (0.0 <= x <= WORLD_W) and (0.0 <= y <= WORLD_H) 

def hit_circle(px, py, cx, cy, r): 
    # 점(px,py)이 원(cx,cy,r) 안에 있는지 검사 → 충돌 여부 
    return (px - cx)**2 + (py - cy)**2 <= r**2 

# 에이전트 (x,y,θ)에서 시야각 FOV로 NUM_RAYS개의 광선을 쏴서, 각 레이가 처음 부딪히는 지점까지의 거리를 구함. 
def cast_lidar(x, y, theta, num_rays=NUM_RAYS, fov=FOV, max_range=MAX_RANGE, step=STEP): 
    # (x,y,theta) 위치에서 num_rays개의 레이를 쏘고, 각 레이의 충돌까지 거리를 반환. 
    # 충돌이 없으면 max_range 반환 
    start = theta - fov/2     # 첫 번째 레이 시작 각도 (시야의 왼쪽 끝 각도) 

    # angles는 start → start+fov까지 균등 분배된 절대각. max(num_rays-1,1)로 1개일 때도 안전. 
    # 양 끝 포함 분포(좌/우 끝 모두 레이 존재). 
    angles = start + np.arange(num_rays) * (fov / max(num_rays - 1, 1))  # 균등 분배된 레이 각도 배열 
    dists = np.full(num_rays, max_range, dtype=float)  # 거리 배열 초기화: 전부 max_range 

    for i, ang in enumerate(angles):          # 각 레이에 대해 
        dist = 0.0 
        hit  = False 
        while dist < max_range:             # 최대 거리까지 전진 
            px = x + np.cos(ang) * dist      # 레이 끝점 X 좌표 
            py = y + np.sin(ang) * dist      # 레이 끝점 Y 좌표 
            # 현재 레이 각도 ang로, dist를 step만큼 증가시키며 끝점 (px,py) 이동. 

            if not inside_world(px, py):     # 벽 충돌 체크. 월드 밖 → 벽에 부딪힘 
                hit = True    # 경계 밖이면 벽에 충돌로 처리하고 종료. 
                break 

            for (cx, cy, r) in OBSTACLES:    # 모든 원형 장애물 검사 
                if hit_circle(px, py, cx, cy, r): 
                    hit = True     # 하나라도 원 내부에 들어가면 충돌. 
                    break 

            if hit:        # 충돌이면 종료 
                break 

            dist += step   # 충돌 없으면 한 걸음 전진 

        dists[i] = min(dist, max_range)     # 충돌 거리 기록 (없으면 max_range) 

    return dists, angles   # 레이별 거리와 각도(절대각) 반환. 

# Gymnasium 환경 정의
class SimpleLidarEnv(gym.Env):
    # 관측 : Lidar 거리 벡터, 행동:좌회전:0, 직진:1, 우회전:2
    def __init__(self, render_mode='human'):
        super().__init__()
        self.render_mode = render_mode   # 환경을 화면에 어떻게 보여줄지 저장하는 변수
        self.action_space = spaces.Discrete(3)  # 행동 공간 3가지
        self.observation_space = spaces.Box(    # 관측 공간
            low=0.0, high=MAX_RANGE, shape=(NUM_RAYS,), dtype=np.float32
        )

        self.v = 0.25   # 전진 속도
        self.steer_delta = np.deg2rad(8)   # 회전 단위 각 (8도)
        self.goal = np.array([10.0, 12.0], dtype=np.float32)  # 목표 좌표
        self.goal_radius = 0.6   # 목표 판정 반경 (반지름 0.6 원 안에 가면 목표 도착으로 간주)
        self.max_steps = 400     # 최대 스텝 수(하나의 에피소드에서 허용되는 최대 행동 수)

        self.fig, self.ax = None, None   # 렌더링용
        self._state = None   # [x, y, θ] 
        self._prev_goal_dist = None   # 이전 목표 거리
        self._step = 0       # 스텝 카운터

    def _get_obs(self):   # 현재 환경 상태를 강화학습 모델이 이해할 수 있는 숫자 배열화 후 반환
        x, y, th = self._state    # 환경객체가 가지고 있는 상태 변수
        obs, _ = cast_lidar(x, y, th)
        return obs.astype(np.float32)

    def _get_info(self):  # Gymnasium 제공 info 반환 메소드
        x, y, _ = self._state
        d = np.linalg.norm(np.array([x, y]) - self.goal)   # 목표까지의 거리

        # 목표 도착 여부
        goal_reached = d < self.goal_radius

        return {
            'goal_dist':float(d), 
            'steps':self._step,
            'goal_reached': bool(goal_reached) 
        }  # info를 dict로 반환

    def _collision(self):  # 환경 내에서 에이전트가 벽이나 장애물 충돌 검사
        x, y, _ = self._state
        if not inside_world(x, y):
            return True

        for (cx, cy, r) in OBSTACLES:
            if hit_circle(x, y, cx, cy, r + 0.25):
                return True

        return False
    
    def reset(self, seed=None, options = None):
        super().reset(seed=seed)
        self._state = np.array([2.0, 2.0, np.deg2rad(30.0)], dtype=np.float32)
        self._step = 0
        self._prev_goal_dist = np.linalg.norm(self._state[:2] - self.goal)  # 초기 목표 거리
        obs = self._get_obs()
        info = self._get_info()
        return obs, info

    def step(self, action):
        self._step += 1
        x,y,th = self._state   # 현재의 위치, 방향을 기억

        # 행동 적용
        if action == 0 : th += self.steer_delta     # 각도 증가 (좌회전)
        elif action == 2 : th -= self.steer_delta   # 우회전
        x += math.cos(th) * self.v   # 전진
        y += math.sin(th) * self.v
        self._state = np.array([x, y, th], dtype=np.float32)  # 새위치, 새방향으로 상태 갱신

        goal_dist = np.linalg.norm(self._state[:2] - self.goal)
        progress = self._prev_goal_dist - goal_dist   # 접근 변화량 (얼마나 목표에 근접했는지 계산)
        self._prev_goal_dist = goal_dist   # 다음 스텝을 위해 현재 거리 저장

        reward = 1.0 * progress - 0.01   # 보상 계산 (목표에 가까울 수록 reward 만큼 보상)
        terminated, truncated = False, False  # 성공/실패 여부, 시간초과 변수 초기화

        if goal_dist < self.goal_radius:  # 목표 도달
            reward += 1.0
            terminated = True

        if self._collision():
            reward -= 1.0
            terminated = True

        if self._step >= self.max_steps:
            truncated = True   # 스텝 초과 (시간 제한)

        obs = self._get_obs()
        info = self._get_info()
        return obs, reward, terminated, truncated, info

    # 렌더링
    def render(self):
        if self.fig is None or self.ax is None:
            self.fig, self.ax = plt.subplots(figsize=(7.5, 5.5))

        ax = self.ax
        ax.clear()
        ax.set_xlim(0, WORLD_W)
        ax.set_ylim(0, WORLD_H)
        ax.set_aspect('equal', adjustable='box')  # 가로/세로 비율 1 : 1
        ax.set_title('Lider Test')

        ax.plot([0, WORLD_W, WORLD_W, 0, 0], [0, 0, WORLD_H, WORLD_H, 0], lw=2) 
        
        # 장애물(원형) 
        for (cx, cy, r) in OBSTACLES: 
            circ = plt.Circle((cx, cy), r, edgecolor='tab:red', facecolor='none', lw=2) 
            ax.add_patch(circ)   # 축에 원 패치를 추가 - 라이다 감지 대상 장애물(빨간색 원) 
        
        goal = plt.Circle(tuple(self.goal), self.goal_radius, edgecolor='tab:green', facecolor='none', lw=2)
        ax.add_patch(goal)

        x, y, th = self._state
        L = 0.6    # 삼각형의 길이 스케일(scale) 

        tri = np.array([   # 삼각형 좌표 계산 
            [ x + np.cos(th) * L, y + np.sin(th) * L],  # 앞쪽. 현재 방향(th)을 따라 L 거리 앞쪽 위치 
            [ x + np.cos(th + 2.5) * L / 1.5, y + np.sin(th + 2.5) * L / 1.5],   
            # 왼쪽 뒤. 본체 중심에서 방향을 왼쪽으로 2.5rad (~143°) 돌린 방향 
            [ x + np.cos(th - 2.5) * L / 1.5, y + np.sin(th - 2.5) * L / 1.5],   
            # 오른쪽 뒤. 본체 중심에서 오른쪽으로 2.5rad (~143°) 돌린 방향 
        ]) 
        ax.fill(tri[:, 0], tri[:, 1], alpha=0.8, color='tab:blue', label='agent') 

        obs, angs = cast_lidar(x, y, th)  # 라이다 빔 시각화
        for d, a in zip(obs, angs):
            # 두 점을 연결하는 선으로 표시
            ax.plot([x, x + np.cos(a) * d], [y, y + np.sin(a) * d], lw=1, alpha=0.8)

        ax.legend()

        # 화면에 그래프 표시
        plt.show(block=False)

        # Matplotlib 화면 갱신
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

        plt.pause(0.03)   # matplot 창을 일시적으로 멈추고 화면 갱신

    def close(self):
        if self.fig is not None:
            plt.close(self.fig)
            self.fig, self.ax = None, None  # 자원 해제

if __name__ == '__main__':
    env = SimpleLidarEnv()
    obs, info = env.reset()

    total_reward = 0.0

    for t in range(800):
        # 무작위 행동 선택
        action = env.action_space.sample()

        # 환경에 행동 적용
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # 이동 결과 시각화
        env.render()

        # 10스텝마다 현재 상태 출력
        if (t + 1) % 10 == 0:
            print(f'Step={t+1}, '
                f'목표거리={info["goal_dist"]:.2f}, '
                f'누적보상={total_reward:.2f}')

        # 목표 도착 시 시뮬레이션 완전 종료
        if info['goal_reached']:
            print(f'목표 도착 성공! Step={t+1}, 누적보상={total_reward:.2f}')
            break

        # 목표 도착, 충돌 또는 시간 초과
        if terminated or truncated:
            print(f'에피소드 종료: Step={t+1}')
            obs, info = env.reset()
            total_reward = 0.0

    env.close()
