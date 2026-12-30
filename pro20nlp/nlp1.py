# 자연어 처리
# Word Embedding : 단어를 고차원 공간의 밀집된 실수 벡터(dence vector)로 변환하는 기법이다.

# Onehot Encoding : 해당 항목만 1로 표시하고, 나머지는 모두 0으로 표현하는 방법. 희소벡터화
datas = ['python','lan', 'program', 'computer', 'say']
sorted_datas = sorted(datas)
print(sorted_datas)

manual_labels = list(range(len(sorted_datas)))
print(manual_labels)

print('수동 원핫 인코딩')
import numpy as np
onehot_manual = np.eye(len(manual_labels))
print(onehot_manual)

print('\nsklearn의 LabelEncoder 사용')
from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()
encoded_labels = encoder.fit_transform(datas)
print('정렬된 고유 클래스 목록 : ', encoder.classes_)
print('라벨 인코딩 결과 : ', encoded_labels)
print('디코딩 결과 : ', encoder.inverse_transform(encoded_labels))

print('\nsklearn의 OneHotEncoder 사용')
from sklearn.preprocessing import OneHotEncoder
sorted_datas_2d = np.array(sorted_datas).reshape(-1, 1)
onehot_encoder = OneHotEncoder(sparse_output=False)
onehot_encoded = onehot_encoder.fit_transform(sorted_datas_2d)
print('원핫 인코딩 결과 : \n', onehot_encoded)

# 복원
decoded_label = onehot_encoder.inverse_transform(onehot_encoded).ravel()
print('디코딩된 결과 : ', decoded_label)