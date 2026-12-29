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

"""定義參數初始化函數"""
def initialize_params(dims):
  """
  輸入：
  dims: 參數維度
  輸出：
  z:  初始化後的參數向量 w 和參數值 b
  """
  
  # 將權重向量初始化為零向量(列向量)
  W = np.zeros((dims, 1))
  #  將偏置向量初始化為零
  b = 0
  return W, b