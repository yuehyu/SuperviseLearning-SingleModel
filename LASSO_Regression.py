import numpy as np

# 匯入 Sklearn linear model
from sklearn import linear_model

# 建立 LASSO 實例
SK_LASSO = linear_model.Lasso(alpha=0.1)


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
  return y_hat, loss, dw, db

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

"""定義 LASSO回歸 模型的訓練過程"""
def lasso_train(X, y, learning_rate= 0.001, epochs= 10000):
  """
  輸入：
  X: 輸入變數矩陣
  y: 輸出標籤向量
  learning_rate: 學習率
  epochs: 訓練迭代次數
  輸出：
  loss_history: 每次迭代的L1 loss損失列表
  params: 最佳化後的參數字典
  grades: 最佳化後的參數梯度字典
  """

  # 紀錄訓練損失的空列表
  loss_history = []

  # 初始化模型參數
  w, b = initalize_params(X.shape[1])

  # 迭代訓練
  for i in range(epochs):
    y_hat, loss, dw, db = L1_loss(X, y, w, b, 0.1)
    # 基於梯度下降法更新參數
    w += -learning_rate*dw
    b += -learning_rate*db

    # 紀錄目前迭代的損失
    loss_history.append(loss)

    # 每50次列印目前損失訊息
    if epochs%50 == 0:
      print(f"Epochs: {i}, L1-Loss: {loss}")

    # 將目前最佳化後的參數儲存至字典
    params = {
      "W" : w,
      "b" : b,
    }

    # 將目前參數剃度儲存至字典
    grads = {
      'dw': dw,
      'db': db,
    }
  return loss_history, params, grads

# 讀取文檔資料集
data = np.genfromtxt('example.dat', delimiter=',')
# print(data.shape)

# 選擇特徵和標籤
x = data[:,0:100]
y = data[:,100].reshape(-1,1)
# print(x.shape)
# print(y.shape)

# 加一行
X = np.column_stack((np.ones((x.shape[0], 1)), x))
# print(X.shape)
X_train, y_train = X[:70], y[:70]
X_test, y_test = X[70:], y[70:]


# 訓練
loss_history, params, grads = lasso_train(X_train, y_train, 0.005, 20000)
print(params)
print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
# (70, 101) (70, 1) (31, 101) (31, 1)

# Sklearn 對訓練資料集進行擬合
SK_LASSO.fit(X_train, y_train)
# 列印模型相關係數
print(f'\nsklearn LASSO intercept: {SK_LASSO.intercept_}\n')
print(f'\nsklearn LASSO coefficients: {SK_LASSO.coef_}\n')
print(f'\nsklearn LASSO number of iterations: {SK_LASSO.n_iter_}\n')
