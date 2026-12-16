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