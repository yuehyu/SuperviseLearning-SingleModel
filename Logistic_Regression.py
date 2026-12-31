import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from sklearn.datasets._samples_generator import make_classification
from sklearn.metrics import classification_report

# 匯入邏輯回歸演算法模組
from sklearn.linear_model import LogisticRegression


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
  
  # 將權重向量初始化為零向量(行向量單行)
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

"""定義 邏輯回歸模型訓練過程"""
def logistic_train(X, y, learninig_rate=0.001, epochs=10000):
  """
  輸入：
  X:
  y:
  learning_rate:
  epochs:
  輸出：
  cost_list:
  params:
  grads:
  """

  # 初始化模型參數
  W, b=initialize_params(X.shape[1])

  # 初始化損失列表
  cost_list = []

  # 迭代訓練
  for i in range(epochs):
    # 計算目前迭代的模型輸出和損失, 參數梯度
    a, cost, dW, db = logistic(X, y, W, b)

    # 參數更新
    W = W-learninig_rate*dW
    b = b-learninig_rate*db

    # 紀錄損失
    if i%100==0:
      cost_list.append(cost)
    # 列印訓練過程中的損失
    if i%100==0:
      print(f"Epoch: {epochs}, Cost: {cost}:.2f")
  
  # 儲存參數
  params = {
    'W':W,
    'b':b,
  }
  #  儲存梯度
  grads = {
    'dW':dW,
    'db':db,
  }
  
  return cost_list, params, grads

"""定義預測函數"""
def predict(X, params):
  """
  輸入：
  X: 輸入特徵矩陣
  params: 訓練好的模型參數
  輸出：
  y_pred: 轉換後的模型預測值
  """
  # 模型預測值
  y_pred = sigmoid(np.dot(X, params['W'])+params['b'])
  # 基於分類閥值對機率預測做類別轉換
  for i in range(len(y_pred)):
    if y_pred[i]>0.5:
      y_pred[i] = 1
    else:
      y_pred[i]= 0
  return y_pred


matplotlib.use('TkAgg')
"""
生成 100*2 的模擬二分類資料集
X => X 是形狀為 (100, 2) 的二維陣列，100 筆資料各有 2 個特徵(x 軸與 y 軸座標)

labels =>長度為 100 的一維陣列，記錄每筆資料屬於類別 0 還是 1
"""
X, labels = make_classification(
  n_samples=100,
  n_features=2,
  n_redundant=0,
  n_informative=2,
  random_state=1,
  n_clusters_per_class=2
)
# 設定隨機種子
rng = np.random.RandomState(2)
#  對生成的特徵資料添加一組均勻分佈的噪聲
X += 2*rng.uniform(size=X.shape)
# 標籤類別數
unique_label = set(labels)

# 根據標籤類別數設定顏色
colors = plt.cm.Spectral(np.linspace(0, 1, len(unique_label)))

for k, col in zip(unique_label, colors):
  x_k = X[labels==k]
  plt.plot(x_k[:, 0], x_k[:, 1], 'o', markerfacecolor=col,markeredgecolor='k',markersize=14
)
plt.title("Simulated binary data set")
# plt.show()
plt.savefig("binary_data.png")


"""
X => X 是形狀為 (100, 2) 的二維陣列，100 筆資料各有 2 個特徵(x 軸與 y 軸座標)

labels =>長度為 100 的一維陣列，記錄每筆資料屬於類別 0 還是 1
"""

#  按照 9：1 劃分訓練集和測試集
offset = int(X.shape[0]*0.9)
X_train, y_train = X[:offset], labels[:offset]
X_test, y_test = X[offset:], labels[offset:]
y_train = y_train.reshape((-1, 1))
y_test = y_test.reshape((-1, 1))

print(f"X_train: {X_train.shape}")
print(f"X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}")
print(f"y_test: {y_test.shape}")
"""
X_train: (90, 2)
X_test: (10, 2)
y_train: (90, 1)
y_test: (10, 1)
"""

#  執行邏輯回歸模型訓練
cost_list, params, grads = logistic_train(X_train, y_train, 0.02, 20000)

#  列印訓練好的模型參數
print(params)

# 基於訓練參數對測試資料集進行預測
y_pred = predict(X_test, params)
print(y_pred)

# 測試集分類評估報告
print(classification_report(y_test, y_pred))

# 繪製邏輯回歸分類決策邊界
def plot_decision_boundary(X_train, y_train, params):
  """
  輸入：
  X_train: 訓練集輸入
  y_train: 訓練集標籤
  params: 訓練好的模型參數
  輸出：
  分類決策邊界
  """

  # 訓練集樣本量
  n = X_train.shape[0]

  # 初始化類別座標點列表
  xcord1 = []
  ycord1 = []
  xcord2 = []
  ycord2 = []

  # 獲取兩類座標點並存入列表
  for i in range(n):
    if y_train[i]==1:
      xcord1.append(X_train[i][0])
      ycord1.append(X_train[i][1])
    else:
      xcord2.append(X_train[i][0])
      ycord2.append(X_train[i][1])

  # 建立繪圖
  fig = plt.figure()
  ax = fig.add_subplot(111)

  # 繪製兩類散點(不同顏色)
  ax.scatter(xcord1, ycord1, s=32, c='red')
  ax.scatter(xcord2, ycord2, s=32, c='green')

  # 取值範圍
  x = np.arange(-1.5, 3, 0.1)

  # 分類決策邊界公式
  y = (-params['b']-params['W'][0]*x)/params['W'][1]

  # 繪圖
  ax.plot(x, y)
  plt.xlabel('X1')
  plt.ylabel('X2')
  plt.savefig('decision_binary.png')
  # plt.show()

plot_decision_boundary(X_train, y_train, params)

# 擬合訓練集
clf = LogisticRegression(random_state=0).fit(X_train, y_train)

# 預測測試集
y_pred = clf.predict(X_test)

print(y_pred)
