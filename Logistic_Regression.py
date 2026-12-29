import numpy as np

"""定義 Sigmoid 函數"""
def sigmoid(x):
  """
  輸入：
  x: 陣列
  輸出：
  z: 經過 sigmoid 函數計算後的陣列
  """
  z = 1/(1 + np.exp(-x))
  return z