# 임의의 그리드월드(Q-table) 내에서 에이전트가 목표를 향해 시행착오를 겪으며 이동하면서 목표에 도달하기

import numpy as np
import random

np.random.seed(42)
random.seed(42)

# GridWorld 환경
ROWS = 3
COLS = 4

START = (0, 0)
GOAL = (2, 3)
TRAP = (1, 1)   # 함정 위치

# 행동 정의
actions = {
    0:(-1, 0),    # 위로 이동
    1:(1, 0),     # 아래로 이동
    2:(0, -1),    # 왼쪽으로 이동
    3:(0, 1)      # 오른쪽로 이동
}

action_names = {
    0:'위',
    1:'아래',
    2:'왼쪽',
    3:'오른쪽'
}

# 상태 갯수 : 12, 가능한 행동 : 4
num_states = ROWS * COLS
num_actions = len(actions)

Q = np.zeros((num_states, num_actions))   # Q-table 초기화

# hiper parameter
alpha = 0.1
gammer = 0.9
epsilon = 1.0
epsilon_min = 0.1
epsilon_decay = 0.995

episodes = 1000
max_steps = 30    # 하나의 에피소드 내에서 최대 이동 가능 수

# 상태 변환 함수
def pos_to_state(pos):   # 위치 정보를 Q-table에서 사용할 상태번호로 변환
    row, col = pos
    return row * COLS + col  # 2차원 위치를 1차원 상태번호화

# print(pos_to_state((1, 1)))  # 5

def state_to_pos(state):   # 상태번호를 위치정보로 변환
    row = state // COLS
    col = state % COLS
    return (row, col)

# print(state_to_pos(11))   # (2, 3)

# 환경 이동 함수
def step(pos, action):      # 현재 위치에서 행동을 실행하고 결과를 반환하는 함수
    row, col = pos
    dr, dc = actions[action]
    # print(dr, ' ', dc)

    next_row = row + dr   # 이동 후의 행위치
    next_col = col + dc   # 이동 후의 열위치
    # print(next_row, ' ', next_col)

    # 월드 밖으로 나가면 제자리에 위치. 패널티를 줌
    if next_row < 0 or next_row >= ROWS or next_col < 0 or next_col >= COLS:
        next_pos = pos
        reward = -2
        done = False
        return next_pos, reward, done

    next_pos = (next_row, next_col)   # 정상 이동한 경우에는 다음 위치를 저장

    if next_pos == GOAL:   # 목표 지점
        reward = 10
        done = True
    elif next_pos == TRAP:   # 함정 지점
        reward = -10
        done = True
    else:     # 일반 이동
        reward = -1
        done = False

    return next_pos, reward, done

# print(step((0, 0), 3))   # ((0, 1), -1, False)  일반 이동
# print(step((1, 0), 3))   # ((1, 1), -10, True)  함정
# print(step((2, 2), 3))   # ((2, 3), 10, True)   목표 도착

def choose_action(state, epsilon):  # 현재 상태에서 epsilon-greedy 방식으로 행동 선택
    if random.random() < epsilon:    # 탐험
        return random.randint(0, num_actions - 1)
    else:
        return np.argmax(Q[state])  # 이용

# print(choose_action((1,2), 0.11))

# Q-learning 학습
for episode in range(episodes):
    pos = START
    state = pos_to_state(pos)   # 시작 위치를 Q-table에서 사용할 상태번호로 변환

    for step_count in range(max_steps):
        action = choose_action(state=state, epsilon=epsilon)  # 행동 선택
        # print(action)

        next_pos, reward, done = step(pos, action)   # 선택한 행동 실행 - 환경에 적용
        next_state = pos_to_state(next_pos)   # 다음 위치를 상태번호로 변환

        # 벨만 방정식 적용 준비
        old_q = Q[state][action]   # 현재 Q값

        if done:   # 목표 또는 함정에 도착한 경우
            target = reward
        else:
            next_max = np.max(Q[next_state])  # 다음 상태에서 가능한 행동 중 가장 큰 Q값
            target = reward + gammer * next_max  # 이번 경험으로 계산한 목표 Q값

        td_error = target - old_q
        Q[state][action] = old_q + alpha * td_error  # 벨만 방정식 적용해서 Q-table 갱신

        # 상태 이동
        pos = next_pos
        state = next_state

        if done:
            break

    epsilon = max(epsilon_min,  epsilon * epsilon_decay)
    # print('epsilon : ', epsilon)

# 학습 결과 출력
print('학습된 Q-table : \n', np.round(Q, 2))

print('\n각 상태에서 가장 좋은 행동')
for state in range(num_states):   # 모든 상태번호에 대해 반복
    # print(state)  # 0 ... 11
    pos = state_to_pos(state)
    # print(pos)      # (0, 0) (0, 1) ...

    if pos == GOAL:
        print(f'상태 {state} {pos} : 목표 지점')
        continue

    if pos == TRAP:
        print(f'상태 {state} {pos} : 함정')
        continue

    best_action = np.argmax(Q[state])
    print(f'상태 {state} {pos} : {action_names[best_action]}')

print('\n학습된 정책으로 이동 경로 확인 ---')
pos = START
path = [pos]

for i in range(20):
    state = pos_to_state(pos)
    action = np.argmax(Q[state])

    next_pos, reward, done = step(pos, action)
    path.append(next_pos)

    pos = next_pos

    if done:
        break

print('이동 경로 : ', path)

print('\nGrid 형태로 정책(policy) 출력 ---')
arrow = {
    0:'↑',
    1:'↓',
    2:'←',
    3:'→'
}

for r in range(ROWS):
    row_text = ''
    for c in range(COLS):
        pos = (r, c)

        if pos == START:
            row_text += ' S '
        elif pos == GOAL:
            row_text += ' G '
        elif pos == TRAP:
            row_text += ' X '
        else:
            state = pos_to_state(pos)
            best_action = np.argmax(Q[state])
            row_text += f' {arrow[best_action]} '

    print(row_text)