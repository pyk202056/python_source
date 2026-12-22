# 강화학습 : ...
# Q-learning의 기본 이해 : 완전한 환경 모델 X
# 벨만방정식 기반의 근사학습
# 1차원 선에서 에이전트가 좌우로 이동하며 보상받기 ( 현재 위치에서 좌우 중 어느쪽으로 이동하는 것이 좋을까?)

import numpy as np
import random

# 상태 공간 : 에이전트가 있을 수 있는 위치를 의미
state_space = [0, 1, 2, 3, 4]

# 행동 공간 :  에이전트가 선택할 수 있는 행동. 왼쪽은 -1, 오른쪽은 1
action_space = [-1, 1]

Q = np.zeros((len(state_space), len(action_space)))
print(Q)

# 하이퍼 파라미터 설정
alpha = 0.1     # 새롭게 배운 값을 기존 Q값에 얼머나 반영할 지 결정. 새 정보의 10%만 반영
gammer = 0.9    # 할인률(discount factor) : 미래 보상을 얼마나 중요하게 볼 것인가를 결정하는 값
epsilon = 1.0   # ε-greedy 전략에서 탐험할 확률. 처음에는 100% 랜덤하게 행동함
epsilon_min = 0.1     # epsilon의 최소값. 탐험률이 너무 낮아지더라고 10%는 유지하게 함.
epsilon_decay = 0.99  # epsilon 감소율. episode가 끝날 때 마다 epsilon을 조금씩 줄임
episodes = 500  # 전체 학습 에피소드 수

# 보상함수 : 상태가 4이면 목표지점에 도착했으므로 보상 10, 그 외 상태에서는 보상 0
def get_reward(state):
    return 10 if state == 4 else 0

# 학습 시작 : 각 에피소드 마다 Q-table은 갱신하면서 목표상태(state 4)에 도달하기 위한 최적의 행동 정책을 학습
for episode in range(episodes):
    state = 0

    for step in range(20): # 한 에피소드 안에서 최대 20번 이동 가능
        # 1) 행동 선택
        if random.random() < epsilon:
            action_index = random.randint(0, 1)  # Exploration(탐험) : 랜덤하게 행동
        else:
            # Exploitation(이용) - 현재 Q-table 기준으로 가장 가치가 큰 행동 선택
            action_index = np.argmax(Q[state])

        action = action_space[action_index]   # action_index에 해당하는 실제 행동값으로 변환
        # print('action : ', action)   # action :  1   action :  -1  ...

        # 2) 다음 상태 계산(현재 위칭 + 행동):<state=2, action=1이면 next_state=3>, <state=2, action=-1이면 next_state=1>
        next_state = state + action

        if next_state < 0 or next_state > 4:   # 상태 공간을 벗어난 것이므로 제자리 유지
            next_state = state

        # 3) 보상 받기
        reward = get_reward(next_state)

        # 4) Q값 갱신
        old_q = Q[state][action_index]

        next_max = np.max(Q[next_state])  # 다음 상태에서 가장 좋은 행동을 했을 때 기대되는 가치

        # Q-Learning 업데이트 식 : 수정된 벨만 방정식을 적용
        Q[state][action_index] = old_q + alpha * (reward + gammer  * next_max - old_q)

        # 5) 상태 이동 : 다음 상태를 현재 상태로 변경
        state = next_state

        if reward == 10: # 목표에 도달했다면 에피소드 종료
            break

    # epsilon 감소
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    # print('epsilon : ', epsilon)   # 0.99  0.9801  0.970298999 ... 0.1

print(Q)

for s in range(5):
    print(f'State {s}:왼쪽={Q[s][0]:.2f}, 오른쪽={Q[s][1]:.2f}')