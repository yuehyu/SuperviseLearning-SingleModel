import numpy as np

def linear_regression(X, y, w, b):
  """
  輸入：
  X: 輸入變數矩陣
  y: 輸出標籤向量
  w: 變數參數權重矩陣
  b: 偏置
  輸出：
  y_hat: 線性回歸模型預測值
  loss: 均方損失
  dw: 權重係數 一階偏導
  db: 偏置 一階偏導
  """
  
  # 訓練樣本量
  num_train = X.shape[0]
  # 訓練特徵量
  num_feature = X.shape[1]

  # 線性回歸模型預測值
  y_hat = np.dot(w,X) + b
  
  # 計算預測值和真實值的均方誤差
  loss = np.sum((y_hat - y)**2)/num_train

  # 對權重一階梯度
  dw = np.dot(X.T, (y_hat - y))/num_train

  # 對偏差一階梯度
  db = np.sum((y_hat-y))/num_train

  return y_hat, loss, dw, db

def initialize_params(dims):
  """
  輸入：
  dims: 訓練資料變數的維度
  輸出：
  W: 初始化權重係數
  b: 初始化偏置係數
  """

  # 初始化權重係數為零向量
  W = np.zeros((dims,1))
  # 初始化偏置係數為零
  b = 0

  return W, b