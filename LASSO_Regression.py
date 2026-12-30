import numpy as np

"""定義符號函數"""
def sign(x):
  """
  輸入：
  x: 浮點數值
  輸出：
  整型數值
  """
  if x > 0:
    return 1
  elif x < 0:
    return -1
  else:
    return 0
# 對符號函數向量化
vec_sign = np.vectorize(sign)

