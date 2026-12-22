import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.utils import shuffle

# 獲取 diabetes 資料集
diabetes = load_diabetes()

# 獲取輸入和標籤
data, target = diabetes.data, diabetes.target

# 打亂資料集
X, y= shuffle(data, target, random_state=13)

# 劃分資料集 8：2 訓練集和測試集
offset = int(data.shape[0]*0.8)

# 訓練集
X_train, y_train = X[:offset], y[:offset]

# 測試集
X_test, y_test = X[offset:], y[offset:]

# 將訓練集改為列向量
y_train = y_train.reshape(-1, 1)

# 將測試集改為列向量
y_test = y_test.reshape(-1, 1)

# 列印訓練集和測試集的維度
print(f"train data shape: {X_train.shape}, train target shape: {y_train.shape}")
print(f"test data shape: {X_test.shape}, test target shape: {y_test.shape}")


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
  y_hat = np.dot(X, w) + b
  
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

def linear_train(X, y, learning_rate=0.01, epochs=10000):
  """
  輸入：
  X: 輸入變數矩陣
  y: 輸出標籤向量
  learning_rate: 學習率
  epochs: 訓練迭代次數
  輸出：
  loss_history: 每次迭代的均方損失值
  params: 最佳化後的參數字典
  grads: 最佳化後的參數梯度字典
  """

  # 紀錄訓練損失的空列表
  loss_history = []

  # 初始化模型參數
  W, b = initialize_params(X.shape[1])

  # 迭代訓練
  for i in range(1, epochs):
    # 計算目前迭代的預測值、均方損失、梯度
    y_hat, loss, dw, db = linear_regression(X, y, W, b)

    # 基於梯度下降法的參數更新
    W += -learning_rate * dw
    b += -learning_rate * db
    
    # 紀錄目前迭代的損失
    loss_history.append(loss)

    # 每100次迭代列印目前損失訊息
    if i % 100 == 0:
      print(f'Epoch{i}, Loss{loss}')

    # 將目前最佳化後的參數儲存至字典
    params = {
      'W': W,
      'b': b,
    }
    # 將目前迭代的梯度儲存至字典
    grads = {
      'dw': dw,
      'db': db,
    }
  return loss_history, params, grads


# 線性回歸訓練模型
loss_history, params, grads = linear_train(X_train, y_train, learning_rate=0.01, epochs=200000)
# 列印訓練後的模型參數
print(params)