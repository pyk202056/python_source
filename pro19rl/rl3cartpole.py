"""
CartPole 강화학습은 카트 위에 세워진 막대가 쓰러지지 않도록 좌우로 밀며 최대한 오래 균형을 잡도록
에이전트를 학습시키는 대표적인 입문 문제입니다.
보통 Gymnasium의 CartPole-v1 환경에서 DQN(Deep Q-Network) 같은 알고리즘으로 많이 풉니다.

환경 구조 (CartPole-v1) : MDP 모델 기반 구성요소 5가지 (S, A, R, π, P)
• 상태(Observation, 4개 실수): 카트 위치, 카트 속도, 막대 각도, 막대 각속도
• 행동(Action, 2가지): 0(왼쪽으로 밀기), 1(오른쪽으로 밀기)
• 보상(Reward): 버티는 매 스텝마다 +1.0
• 종료 조건: 막대 각도가 약 ±12°를 넘거나, 카트 위치가 ±2.4를 벗어나거나, 최대 스텝(보통 500)에 도달하면 종료
"""
# 실습 : Q-learning을 이용(Off-policy TD control)해 CartPole 학습 후 보상 그래프 시각화

# !pip install gymnasium[classic-control]    # CartPole, MountainCar, Acrobot 등 지원

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import  FuncAnimation
from IPython.display import HTML

# 환경 생성
env = gym.make('CartPole-v1')
print(env.observation_space)  # 카트 위치, 카트 속도, 막대 각도, 막대 각속도
print(env.action_space.n)     # Action, 2가지

# Q-table 준비 작업 : 경험적 수치로 카트 위치, 카트 속도, 막대 각도, 막대 각속도 조정
obs_space_low = np.array([-2.4, -3.0, -0.5, -2.0])
obs_space_high = np.array([2.4, 3.0, 0.5, 2.0])

# 상태 공간 이산화 수준 결정 : Q-table은 연속값을 직접 다룰 수 없으므로 이산 상태의 구간을 지정 필요
state_bins = [6, 12, 6, 12]

# Q-table 초기화
q_table = np.zeros(state_bins + [env.action_space.n])
# print(q_table, q_table.shape)   #  [[0. 0.][0. 0.]...   (6, 12, 6, 12, 2)

# 참고 : 클리핑
# a = np.array([-2, 0.3, 3, 7, 10])
# print(np.clip(a, 0, 5))  # [0.  0.3 3.  5.  5. ]

# 상태 이산화 : 연속적인 값(실수)을 몇개의 고정된 구간으로 나누기. 정수 인덱스 얻기
def discretize_state(state):
    ratios = (state - obs_space_low) / (obs_space_high - obs_space_low)   # 정규화
    # print(ratios)   # [0.50905701 0.49758907 0.49053716 0.50908365]
    discrete = (ratios * state_bins).astype(int)
    # print(discrete) # [2 6 2 6]

    # 아래의 클리핑을 하는 이유 : 카트폴의 매우 넓은 공간을 적절한 범위의 공간으로 제한
    return tuple(np.clip(discrete, 0, np.array(state_bins) - 1))

print(discretize_state(np.array([1.0, 0.5, 0.1, -1.0])))  # (np.int64(4), np.int64(7), np.int64(3), np.int64(3))
# obs, _ = env.reset()
# discretize_state(obs)

# 하이퍼 파라미터 설정
alpha = 0.1
gammer = 0.99
epsilon = 1.0
epsilon_decay = 0.996
epsilon_min = 0.05

episodes = 1000
reward_list = []
trajectories = []   # 궤적(위치정보) 저장
best_reward = 0

for ep in range(episodes):
    obs, info = env.reset()
    # print(obs)     # [0.50098509 0.49505894 0.47983987 0.49454965]
    state = discretize_state(obs)   # 연속적 -> 이산적 데이터로 변환
    # print(state)   # [3 5 2 5]
    total_reward = 0
    trajectory = []   # 에이전트가 움직이는 동안의 상태(obs)를 매 순간 저장

    for step in range(200):
        # 행동선택 -> 환경에 행동 전달 -> 새로운 상태, 보상, 종료여부 -> Q-table 갱신 -> 상태 갱신

        if np.random.rand() < epsilon:
            action = env.action_space.sample()   # 탐험
        else:
            action = np.argmax(q_table[state])   # 이용

        # print(action)

        next_obs, reward, terminated, truncated, _ = env.step(action)  # 환경에 행동 적용
        #다음상태, 현재보상, 에피소드종료조건, 시간제한초과여부

        done = terminated or truncated
        next_state = discretize_state(next_obs)

        best_next_q = np.max(q_table[next_state])
        q_table[state + (action,)] += alpha * (reward + gammer * best_next_q - q_table[state + (action,)])

        state = next_state
        obs = next_obs   # 원래 상태값도 갱신(시각화용)
        total_reward += reward
        trajectory.append(obs.copy())  # 이 시점의 위치를 기억(에니메이션용)

        if done:
            break

    reward_list.append(total_reward)

    # 향상된 보상 출력
    if total_reward > best_reward:
        best_reward = total_reward
        print(f'Episode {ep} : Reward improved to {total_reward}')

    if ep % 10 == 0:
        trajectories.append(trajectory)

    if epsilon > epsilon_min:
        epsilon *= epsilon_decay   # 무작위 탐험 줄이기

# 보상 그래프 시각화
plt.figure(figsize=(10, 4))
plt.plot(reward_list, label='Episode Reward')
plt.xlabel('episode')
plt.ylabel('reward')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()

# 에니메이션
flat_states = []   # 여러 에피소드의 궤적을 한 줄로 펼쳐서 저장

episode_labels = []  # 각 프레임이 몇본째 에피소드에 속하는 지 표시용
episode_numbers = list(range(0, episodes, 10))
# print(episode_numbers)  # [0, 10, 20, 30, 40, 50...

# 데이터 평탄화, 라벨링
for i, traj in enumerate(trajectories):
    # print(len(traj))    # 각 에피소드에서 에이전트가 몇 스텝 동안 작용했는지 횟수
    # print(traj)  # 각 에피소드에서 관찰된 상태 [array([ 0.00810314, -0.21810727,  0.00814193,  0.341961  ] ...
    flat_states.extend(traj)
    episode_labels.extend([episode_numbers[i]] * len(traj))

# print(episode_labels)  # [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 10, 10, ...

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