# 강화학습으로 CartPole 버티기 : DQN
# 기존 Q-러닝의 Q-테이블을 심층 신경망(DNN)으로 대체해, 게임 화면) 같은 고차원 상태에서도
# 이산 행동의 기대 누적 보상(Q-값)을 예측하는 강화학습 알고리즘
# 연속된 상태를 그대로 사용, 신경망 모델이 Q 값을 예측, 모델학습으로 현재상태 갱신 : argmax(model.predict(state))

# !pip install gymnasium[classic-control]

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display
import random
from collections import deque   # Replay bnuffer로 사용
import torch
import torch.nn as nn
import torch.optim as optim

np.random.seed(42)
random.seed(42)
torch.manual_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('cuda 사용 여부 : ', device)

env = gym.make('CartPole-v1')
print(env.observation_space)  # 카트 위치, 카트 속도, 막대 각도, 막대 각속도
num_actions = int(env.action_space.n)
print(num_actions)     # Action, 2가지

state_dim = int(env.observation_space.shape[0])
print(state_dim)       # 상태공간은 4가지

# DQN 모델 정의 : Q-value  예측용 신경망 모델 정의
class DQN(nn.Module):
    def __init__(self, state_dim, num_actions):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.ReLU(),

            nn.Linear(64, 64),
            nn.ReLU(),

            nn.Linear(64, num_actions)  # 기존분류모델(예:좌30%, 우70%)과 달리 현재 상태에서 최선의 행동별 Q값으로 출력
            # 예) 좌 행동Q값:3.2, 우 행동Q값:5.1 이라면 이중 큰 행동Q값을 가진 행동을 선택한다.
        )

    def forward(self, x):
        return self.net(x)

# Main Q-Network : 매 상태에서 Q(s, a)를 예측하고 optimizer를 이용해 가중치를 갱신
model = DQN(state_dim, num_actions).to(device)
# print(model)

# Target Network : Q-learning의 moving target 문제를 문제를 줄여 학습 안정성 향상이 목적
# moving target : 학습해야 할 Q값이 학습과정에서 지속적으로 변화함.
target_model = DQN(state_dim, num_actions).to(device)  # 미래상태 s'에서의 Q(s', a')를 계산할 때 사용

target_model.load_state_dict(model.state_dict())  # model의 현재 가중치를 복사
target_model.eval()   # target_model은 직접 학습하지 않으므로 평가모드로 둠

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr = 0.0005)  # lr은 작게 주는 것이 일반적(지도학습 보다 학습이 좀 더 불안정하기 때문)

# 하이퍼 파라미터
gammer = 0.99
epsilon = 1.0
epsilon_decay = 0.995
epsilon_min = 0.05

batch_size = 64   # Replay buffer에서 꺼내, 학습에 사용하는 샘플 수

memory = deque(maxlen=5000)  # 경험(state, reward, next_state, done) 리플레이 버퍼. 최대 5000개의 경험만 저장후 경험 재사용(random sampling)
episodes = 100
update_target_every = 5  # target_model(Target Network)의 갱신 주기. (5 ~ 10 에피소드 마다 갱신)
reward_list = []

# 학습
for ep in range(episodes):
    state, _ = env.reset()
    # print(state)   # [ 0.04238069 -0.00805721  0.01789822  0.0003665 ]
    total_reward = 0 # 이번 에피소드 동안 받은 보상의 총합
    done = False     # 에피소드 종료 조건

    while not done:
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)  # state를 신경망 입력형식에 맞게 변형

        if np.random.rand() < epsilon:
            action = np.random.choice(num_actions)   # 무작윈 행동 선택(탐험)
        else:
            with torch.no_grad():
                q_values = model(state_tensor)  # 현재상태에서 .Q값 예측
                action = torch.argmax(q_values, dim=1).item()

        next_state, reward, terminated, truncated, _ = env.step(action)  # action을 취한 후 결과를 반환
        done = terminated or truncated

        if terminated:
            modified_reward = -10
        else:
            modified_reward = reward

        # Replay buffer에 경험(s, a, r, s', done)을 저장
        memory.append((state, action, modified_reward, next_state, done))

        state = next_state
        total_reward += reward

        # Replay buffer에서 mini batch만큼 추출 후 학습
        if len(memory) >= batch_size:
            minibatch = random.sample(memory, batch_size) # 무작위로 경험선택(상관관계가 없는 다양한 학습 가능)

            # minibatch 가공
            states = np.array([sample[0] for sample in minibatch], dtype=np.float32)
            actions = np.array([sample[1] for sample in minibatch], dtype=np.int64)
            rewards = np.array([sample[2] for sample in minibatch], dtype=np.float32)
            next_states = np.array([sample[3] for sample in minibatch], dtype=np.float32)
            dones = np.array([sample[4] for sample in minibatch], dtype=np.float32)

            states_tensor = torch.FloatTensor(states).to(device)
            actions_tensor = torch.LongTensor(actions).unsqueeze(1).to(device)
            rewards_tensor = torch.FloatTensor(rewards).to(device)
            next_states_tensor = torch.FloatTensor(next_states).to(device)
            dones_tensor = torch.FloatTensor(dones).to(device)

            q_values = model(states_tensor)  # Main Q-network로 현재 상태의 Q값 예측

            # 선택한 행동의 Q값만 추출. 예)actions_tensor가 [[0],[1],[0]...]이면 각 샘플에서 해당 action의 Q값만 얻음
            # gather() 출력된 행동별 Q값 중 실제로 수행한 행동에 해당하는 Q값만 추출
            current_q = q_values.gather(1, actions_tensor).squeeze(1)

            # Target Network로 다음상태의 Q갑 예측
            with torch.no_grad():
                next_q_values = target_model(next_states_tensor)
                max_next_q = torch.max(next_q_values, dim=1)[0]
                # Bellman 방정식에 적용
                target_q = rewards_tensor + gammer * max_next_q * (1 - dones_tensor)

            loss = criterion(current_q, target_q)   # 손실 계산

            optimizer.zero_grad()   #  Main Q-network 학습
            loss.backward()
            optimizer.step()

    reward_list.append(total_reward)   # 하나의 에피소드 동안 받은 보상 합계 저장

    # epsilon 감소
    if epsilon > epsilon_min:
        epsilon *= epsilon_decay
        epsilon = max(epsilon, epsilon_min)

    # target model 갱신
    if ep % update_target_every == 0:
        target_model.load_state_dict(model.state_dict())

    # 학습 로그 출력
    if ep % 10 == 0:
        print(f'Episode:{ep}: Reward = {total_reward:.1f}, Epsilon = {epsilon:.3f}')

# 참고 : 이동평균은 데이터의 작은 변화나 잡음을 줄이고 전체적인 변화 추세를 파악하기 위함. 데이터의 급격한 값 완화
"""
data = np.array([1,2,3,4,5])
window_size = 3
avg = np.convolve(data, np.ones(window_size) / window_size, mode='valid')
print(avg)   # [2. 3. 4.]
"""

# 보상 시각화 : 이동 평균을 이용해 학습 보상 그래프를 더 부드럽게 표현
plt.figure(figsize=(10, 4))

def moving_average(data, window_size = 10):
    return np.convolve(data, np.ones(window_size) / window_size, mode='valid')

plt.plot(reward_list, label='Reward per episode')

if len(reward_list) >= 10:
    plt.plot(moving_average(reward_list), label='Moving Avg(10)', color='red')

plt.xlabel('episode')
plt.ylabel('reward')
plt.grid(True)
plt.tight_layout()
plt.legend()
plt.show()

# 모델 저장
torch.save(model.state_dict(), 'cartpole_model.pth')
print('모델 저장 완료')

# 에니메이션 준비 작업
env = gym.make('CartPole-v1')
loaded_model = DQN(state_dim, num_actions).to(device)
loaded_model.load_state_dict(torch.load('cartpole_model.pth', map_location=device))
loaded_model.eval()
print(loaded_model)

state_dim = env.observation_space.shape[0]
num_actions = env.action_space.n

# 궤적 수집, 1회 수행
flat_states = []
episode_labels = []

state, _ = env.reset()
done = False
ep_num =0

while not done:
    flat_states.append(state.copy())
    episode_labels.append(ep_num)

    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)

    with torch.no_grad():
        q_values = loaded_model(state_tensor)
        action = torch.argmax(q_values, dim=1).item()   # Q값이 가장 큰 행동 선택

    next_state, reward, terminated, truncated, _ = env.step(action)
    state = next_state
    done = terminated or truncated

env.close()

frame_count = len(flat_states)  # 총 프레임수
print(frame_count)   # 4075

fig, ax = plt.subplots()
ax.set_xlim(-2.5, 2.5)
ax.set_ylim(-0.5, 1.5)
ax.set_title('CartPole Simulation')
ax.set_xlabel('Cart position')
ax.set_ylabel('Height')

cart_width = 0.4
cart_height = 0.2
cart_y = 0.0
cart_rect = Rectangle((0, 0), cart_width, cart_height, color='black')
ax.add_patch(cart_rect)

# plt.show()

# Pole 그리기
pole_len = 1.0
line_list = ax.plot([], [], 'r-', lw=4)
pole_line = line_list[0]

episode_text = ax.text(0.05, 1.4, '', transform=ax.transData, fontsize=12, color='blue')

def update(frame):
    x = flat_states[frame][0]
    # print('x : ', x)
    theta = flat_states[frame][2]
    ep_num = episode_labels[frame]

    cart_rect.set_xy((x - cart_width / 2, cart_y))

    # 막대 끝 계산
    x_start = x
    y_start = cart_y + cart_height
    x_end = x_start + pole_len * np.sin(theta)
    y_end = y_start + pole_len * np.cos(theta)

    pole_line.set_data([x_start, x_end], [y_start, y_end])

    episode_text.set_text(f'Episode:{ep_num}')
    return cart_rect, pole_line, episode_text

# 에니메이션 실행
ani = FuncAnimation(fig, update, frames=frame_count, interval=50, repeat=False)
plt.close(fig)    # 그림 중복 방지
display(HTML(ani.to_jshtml()))