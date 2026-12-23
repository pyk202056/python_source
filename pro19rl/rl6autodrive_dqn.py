"""
DQN 자율주행 기초 코드
- 장애물 및 벽 충돌 시 -10점 부여 후 계속 진행
- 최대 50 Step으로 무한 반복 방지
- One-Hot Encoding을 통한 상태 표현
- Target Network 주기적 갱신
- 최적 경로 학습 시 조기 종료
- 학습 결과 및 자동차 이동 경로 시각화
"""

import random
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F       # 신경망을 구성하는데 필요한 연산을 함수형태로 제공

# 자율주행 환경 설정 -----
SIZE = 5                              # 격자 환경 크기 (5 × 5)
START = (0, 0)
GOAL = (4, 4)
OBSTACLES = {(1, 1), (2, 3), (3, 1)}
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # 위, 아래, 왼쪽, 오른쪽

MOVE_REWARD = -1              # 정상 이동 보상
CRASH_REWARD = -10            # 벽 또는 장애물 충돌 페널티
GOAL_REWARD = 30              # 목적지 도달 보상

MAX_STEPS = 50
OPTIMAL_STEPS = 8                # 현재 환경의 최소 이동 횟수
OPTIMAL_REWARD = 23           # 현재 환경의 최대 누적 보상

# 설정 --------------
EPISODES = 1000
BATCH_SIZE = 32          # 한 번에 학습할 경험 개수
BUFFER_SIZE = 5000
GAMMA = 0.99
LR = 0.001

EPSILON = 1.0
EPS_MIN = 0.05
EPS_DECAY = 0.995

TARGET_SYNC = 100         # Target Network 갱신 주기
EVAL_EVERY = 10             # 학습 모델 평가 주기

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)

# 자율주행 자동차 환경 ---------
class CarEnv:
    def reset(self):                # 새로운 에피소드 시작
        self.pos = START            # 자동차 위치 초기화
        return self.state()

    def state(self):                  # 자동차 위치를 신경망 입력으로 변환
        row, col = self.pos           # 현재 행과 열 좌표
        state = np.zeros(SIZE * SIZE, dtype=np.float32)
        state[row * SIZE + col] = 1   # 현재 위치만 1로 설정(One-Hot)
        return state

    def step(self, action):
        dr, dc = MOVES[action]         # 행동에 해당하는 이동 방향
        r, c = self.pos
        nr, nc = r + dr, c + dc        # 이동할 다음 위치 계산

        # 벽 충돌 검사
        if not (0 <= nr < SIZE and 0 <= nc < SIZE):
            return self.state(), CRASH_REWARD, False   # 위치 유지, 페널티 부여 후 계속 진행

        # 장애물 충돌 검사
        if (nr, nc) in OBSTACLES:      # 이동할 위치에 장애물이 있는 경우
            return self.state(), CRASH_REWARD, False    # 위치 유지, 페널티 부여 후 계속 진행

        self.pos = (nr, nc)            # 정상 이동 시 자동차 위치 갱신
        done = self.pos == GOAL        # 목적지 도달 여부 확인
        reward = GOAL_REWARD if done else MOVE_REWARD  # 도착 +30, 일반 이동 -1

        return self.state(), reward, done

# DQN 신경망
class DQN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(SIZE * SIZE, 64),
            nn.ReLU(),
            nn.Linear(64, 4)
        )

    def forward(self, x):
        return self.net(x)

# Epsilon-Greedy 행동 선택
@torch.no_grad()      # 행동 선택 시 Gradient 계산 생략용 장식자(데코레이터)
def select_action(state, model, epsilon):    # 탐험 또는 활용을 통한 행동 선택
    if epsilon > 0 and random.random() < epsilon:
        return random.randrange(4)          # 4개 행동 중 무작위 선택

    state = torch.as_tensor(state, dtype=torch.float32)
    return model(state).argmax().item()

# DQN 모델 학습
def train_step(model, target, optimizer, memory):
    batch = random.sample(memory, BATCH_SIZE)    # 과거 경험 무작위 추출
    s, a, r, ns, d = zip(*batch)               # 상태, 행동, 보상, 다음 상태, 종료 여부 분리

    s = torch.tensor(np.array(s), dtype=torch.float32)
    a = torch.tensor(a, dtype=torch.long).unsqueeze(1)
    r = torch.tensor(r, dtype=torch.float32)
    ns = torch.tensor(np.array(ns), dtype=torch.float32)
    d = torch.tensor(d, dtype=torch.float32)

    q = model(s).gather(1, a).squeeze(1)  # 실제 선택한 행동의 현재 Q값 추출

    with torch.no_grad():
        next_q = target(ns).max(1).values    # 다음 상태에서 가장 큰 Q값 추출
        target_q = r + GAMMA * next_q * (1 - d)   # 벨만 방정식을 이용한 목표 Q값 계산

    loss = F.smooth_l1_loss(q, target_q)   # 현재 Q값과 목표 Q값의 오차 계산   nn.SmoothL1Loss() <- 강화학습에서는 nn.MSELoss 대신 얘 추천
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# 학습된 자동차 평가
def evaluate(model):
    env = CarEnv()                   # 평가용 환경 생성
    state = env.reset()               # 자동차 초기 상태
    path = [env.pos]                # 자동차 이동 경로 저장
    total_reward = 0                # 누적 보상 초기화

    for _ in range(MAX_STEPS):      # 최대 행동 횟수만큼 반복
        action = select_action(state, model, 0.0)    # 탐험 없이 최적 행동 선택
        state, reward, done = env.step(action)       # 선택한 행동 실행
        path.append(env.pos)
        total_reward += reward

        if done:       # 목적지에 도달하면
            break

    return env.pos == GOAL, total_reward, path    # 성공여부, 누적보상, 경로  반환

# 강화학습 실행 -----
def train():
    env = CarEnv()
    model = DQN()      # 실제 학습할 Online Network
    target = DQN()       # 목표 Q값 계산용 Target Network
    target.load_state_dict(model.state_dict())    # 초기 가중치 복사
    target.requires_grad_(False)      # Target Network의 Gradient 계산 비활성화

    optimizer = optim.Adam(model.parameters(), lr=LR)
    memory = deque(maxlen=BUFFER_SIZE)  # 과거 경험을 저장하는 Replay Buffer

    epsilon = EPSILON
    rewards = []
    global_step = 0               # 전체 행동 횟수

    for ep in range(1, EPISODES + 1):  # 전체 에피소드 반복
        state = env.reset()
        total_reward = 0

        for _ in range(MAX_STEPS):  # 에피소드 최대 행동 횟수 제한
            action = select_action(state, model, epsilon)  # Epsilon-Greedy 행동 선택
            ns, reward, done = env.step(action)            # 환경에 행동 적용

            memory.append((state, action, reward, ns, done))  # 현재 경험 저장

            state = ns              # 다음 상태를 현재 상태로 갱신
            total_reward += reward  # 보상 누적
            global_step += 1        # 전체 행동 횟수 증가

            if len(memory) >= BATCH_SIZE:  # 경험이 충분히 쌓이면
                train_step(model, target, optimizer, memory)  # 신경망 학습

            if global_step % TARGET_SYNC == 0:  # 지정된 Step마다
                target.load_state_dict(model.state_dict())  # Target Network 가중치 갱신

            if done:  # 목적지에 도달하면
                break

        rewards.append(total_reward)
        epsilon = max(EPS_MIN, epsilon * EPS_DECAY)

        if ep % 50 == 0:
            print(f"Episode {ep:4d} | Reward: {np.mean(rewards[-50:]):6.2f} | Epsilon: {epsilon:.3f}")

        if ep % EVAL_EVERY == 0:    # 일정한 에피소드마다 실제 정책 평가
            success, score, path = evaluate(model)  # 탐험 없는 평가 실행

            if success and len(path) - 1 == OPTIMAL_STEPS and score == OPTIMAL_REWARD:
                print(f"최적 경로 학습 성공! Episode: {ep}, Reward: {score}")
                break

    return model, rewards

# 자동차 이동 경로 및 학습 결과 시각화 -----
def visualize(path, rewards):      # 주행 경로와 학습 결과 출력
    grid = np.zeros((SIZE, SIZE))   # 빈 격자 환경 생성

    for pos in OBSTACLES:         # 장애물 위치 반복
        grid[pos] = 1                  # 장애물 위치를 1로 표시

    fig, ax = plt.subplots(1, 2, figsize=(11, 5))  # 그래프 2개 생성

    # 자동차 이동 경로 시각화
    ax[0].imshow(grid, cmap="Greys", vmin=0, vmax=1)  # 장애물 지도 출력

    rows, cols = zip(*path)         # 이동 경로를 행과 열로 분리
    ax[0].plot(cols, rows, "bo-", label="Car Path")  # 자동차 이동 경로 표시

    ax[0].scatter(START[1], START[0], c="blue", s=150, label="Start")    # 출발점 표시
    ax[0].scatter(GOAL[1], GOAL[0], c="green", s=150, label="Goal")   # 목적지 표시

    ax[0].set_xticks(range(SIZE))
    ax[0].set_yticks(range(SIZE))
    ax[0].set_title("Autonomous Car")
    ax[0].legend()
    ax[0].grid(True)

    # 학습 보상 시각화
    ax[1].plot(rewards, alpha=0.5, label="Reward")  # 에피소드별 누적 보상
    ax[1].axhline(OPTIMAL_REWARD, linestyle="--", color="green", label="Optimal")  # 최적 보상 기준선
    ax[1].set_title("Training Reward")
    ax[1].set_xlabel("Episode")
    ax[1].set_ylabel("Reward")
    ax[1].legend()
    ax[1].grid(True)
    plt.tight_layout()
    plt.show()

# 전체 프로그램 실행
model, rewards = train()            # DQN 강화학습 실행
success, score, path = evaluate(model)  # 학습된 자동차 성능 평가

print("\n최종 학습 결과 ==========")
print("목표 도달 성공:", success)
print("최종 누적 보상:", score)
print("이동 횟수:", len(path) - 1)
print("이동 경로:", path)
print("=====")

visualize(path, rewards)   # 자동차 이동 경로와 학습 결과 출력