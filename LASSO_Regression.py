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

"""定義 LASSO 回歸損失函數"""
def L1_loss(X, y, w, b, alpha):
  """
  輸入：
  X: 輸入變數矩陣
  y: 輸入標籤向量
  w: 變數參數權重矩陣
  b: 偏置
  alpha: 正則化係數
  輸出：
  y_hat: 線性模型預測輸出
  loss: 均方損失值
  dw: 權重係數一階偏導
  db: 偏置一階偏導
  """

  # 訓練樣本量
  num_train = X.shape[0]
  # 訓練特徵數
  num_feature = X.shape[1]
  # 回歸模型預測輸出
  y_hat = np.dot(X, w)+b

  # L1損失函數
  loss = np.sum((y_hat-y)**2)/num_train+np.sum(alpha*abs(w))

  # 基於向量化符號函數的參數梯度計算
  dw = np.dot(X.T,(y_hat-y))/num_train+alpha*vec_sign(w)
  db = np.sum((y_hat-y))/num_train
  return loss, dw, db

"""初始化模型參數"""
def initalize_params(dims):
  """
  輸入：
  dims: 訓練資料變數維度
  輸出：
  w: 初始化權重係數值
  b: 初始化偏置參數
  """

  # 初始化權重係數為零向量(行向) 
  w = np.zeros((dims, 1))
  # 初始化偏置參數為零
  b = 0
  return w, b

