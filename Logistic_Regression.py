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

"""定義 邏輯回歸模型 主體"""
def logistic(X, y, W, b):
  """
  輸入：
  X: 輸入特徵矩陣
  y: 輸出標籤向量
  W: 權重係數
  b: 偏置係數
  輸出：
  a: 邏輯回歸模型輸出
  cost: 損失
  dW: 權重梯度
  db: 偏置梯度
  """

  # 訓練樣本量
  num_train = X.shape[0]

  # 訓練特徵數
  num_feature = X.shape[1]

  # 邏輯回歸輸出
  a = sigmoid(np.dot(X, W)+b)

  # 交叉熵損失
  cost = -1/num_train*np.sum(y*np.log(a)+(1-y)*np.log(1-a))

  # 計算權重梯度
  dW = np.dot(X.T, (a-y))/num_train

  # 計算偏置梯度
  db = np.sum(a-y)/num_train

  # 壓縮損失陣列維度
  cost = np.squeeze(cost)

  return a, cost, dW, db

