# Q_Learning(Q-table) 으로 자율 주행 기본 이해 - 궤적 에니메이션으로 시각화
# 환경은 1차선 직선 도로. 자동차는 좌회전(-1),우회전(+1),직진(0)을 하며 중앙유지를 목표로함

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.animation import FuncAnimation
from IPython.display import HTML, display
import random
import torch

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('cuda 사용 여부 : ', device)

# 상태(state) : 11개의 이산적인 구간으로 나눠서 표현
state_space = torch.linspace(-1, 1.0, 11, device=device)
print(state_space)

# 행동 공간 : 3
action_space = torch.tensor([-1.0, 0.0, 1.0], device=device)

# Q-table
q_table = torch.zeros((len(state_space), len(action_space)), device=device)
print(q_table.shape) # torch.Size([11, 3])

# Hiper parameter
alpha = 0.1
gamma = 0.9
epsilon = 0.9
epsilon_decay = 0.995
epsilon_min = 0.01

episodes = 500

# 현재 위치를 이산화하여 상태 인덱스로 변환
def get_state_index(position):
    return torch.argmin(torch.abs(state_space - position)).item()

print(get_state_index(torch.tensor(-0.2, device=device)))

# 보상함수 : 중앙에 가까울수록(0) 큰보상을 줌
def get_reward(position):
    return -torch.abs(position)   # 중앙이면 reward=0, 중앙에서 멀어질수록 음수 보상

print(get_reward(torch.tensor(0.3, device=device)))

# 환경 동작 정의 함수 : 현재 위치에서 어떤 행동을 했을 때 '새로운 위치와 보상'을 계산
def stepFunc(position, action):
    position = position + action * 0.1

    # 차량 위치 범위는 -1.0 ~ 1.0으로 제한
    position = torch.clamp(position, -1.0, 1.0)   # np.clip()과 유사 -1.0 <=  position <= 1.0

    reward = get_reward(position)
    return position, reward

reward_list = []
trajectories = []

# 학습
for ep in range(episodes):
    # 매 에피소드 마다 에이전트(자동차)는 임의의 위치에서 출발
    position = torch.empty(1, device=device).uniform_(-1.0, 1.0).squeeze()   # np.random.uniform()과 유사
    # print('position : ', position)   # tensor(0.6868)
    total_reward = 0.0
    trajectory = []

    for _ in range(50):   # step 50회
        # 현재 위치를 Q-table에서 사용할 수 있는 인덱스로 변환
        state_idx = get_state_index(position)

        # 행동 선택
        if random.random() < epsilon:
            action_idx = random.choice([0, 1, 2])
        else:
            action_idx = torch.argmax(q_table[state_idx]).item()

        action = action_space[action_idx]
        # print('action : ', action)  # tensor(-1.) ...
        next_position, reward = stepFunc(position, action)  # 한 스텝 실행
        next_state_idx = get_state_index(next_position)  # 다음 위치에 대한 이산상태 인덱스 얻기

        # Q값 갱신
        best_next_q = torch.max(q_table[next_state_idx])
        old_q = q_table[state_idx, action_idx]   # 현재 Q값

        target = reward + gamma * best_next_q
        td_error = target - old_q  # 목표값과 Q값의 차이

        with torch.no_grad():
            q_table[state_idx, action_idx] = old_q + alpha * td_error

        position = next_position
        total_reward += reward.item()
        trajectory.append(position.item())

    reward_list.append(total_reward)

    if ep % 10 == 0:
        trajectories.append(trajectory)

    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    # print('epsilon : ', epsilon)

from matplotlib import transforms
# 시각화
# 궤적 평탄화
flat_positions = [pos for traj in trajectories for pos in traj]
# print('flat_positions : ', flat_positions) # [-0.6492668390274048, -0.5492668151855469, ...
frame_count = len(flat_positions)
# print('frame_count : ', frame_count)  # 2500

fig, ax = plt.subplots(figsize=(8, 4))
ax.set_xlim(-1.1, 1.0)
ax.set_ylim(-0.1, 1.05)
ax.set_title('agent simulation')
ax.set_xlabel('position on load(-1.0 ~ 1.0)')
ax.axvline(0, color='gray', linestyle='--', label='Center')  # 중앙선
point, = ax.plot([],[], 'bo', markersize=8)  # 에이전트는 점으로 표시
ax.legend()
# plt.show()

# 에피소드 번호 표시
episode_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=10)

# 에니메이션 정의 함수
def updateFunc(frame):
    x = flat_positions[frame]  #  현재 프레임의 에이전트 위치
    y = (frame % 50) / 50  # y축은 도로 위치가 아니라, 진행 정도를 보기위한 값. 0.0 ~ 0.1 사이로 정규화
    # print(x, ' ', y)  # -0.5492668151855469   0.02
    point.set_data([x],[y])  # 점(에이전트) 위치 갱신

    episode_num =  frame // 50 + 1   # trajectories는 10 에피소드 마다 저장했으므로 화면에는 저장된 궤적 기준 번호 표시
    episode_text.set_text(f'Saved trajectory : {episode_num}')
    return point, episode_text

# updateFunc(1)

ani = FuncAnimation(fig, updateFunc, frames=frame_count, interval=100, repeat=False)
plt.close(fig)
display(HTML(ani.to_jshtml()))

# 에니메이션 저장 : mp4
ani.save('ani_car.mp4', writer='ffmpeg', fps=10)

# from google.colab import files
# files.download('ani_car.mp4')

# Q-table 출력
print('\n최종 Q_table 내용 출력:상태별 Q값과 최적 행동')
header = f"{'state':>7} | {'-1':>7} {'0':>7} {'1':>7}"
print(header)
print('-' * len(header))

state_space_cpu = state_space.detach().cpu()
q_table_cpu = q_table.detach().cpu()

for i, state_val in enumerate(state_space_cpu):
    q_vals = q_table_cpu[i]
    print(
        f'{state_val.item():7.2f} | '
        f'{q_vals[0].item():7.3f} '
        f'{q_vals[1].item():7.3f} '
        f'{q_vals[2].item():7.3f} '
    )

# 행동 -1이 왼쪽 이동, 0이 정지, 1이 오른쪽 이동을 의미하는 환경이라면 결과 같이 해석할 수 있다.
# 이동 규칙 없이 보상을 기반으로 목표 위치에 도달하기 위한 행동 전략(Policy)을 스스로 학습함.