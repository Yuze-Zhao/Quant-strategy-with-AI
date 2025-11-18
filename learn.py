"""
2014-01-01——2022-01-01  Dual Moving Average Strategy for Ping An Bank (000001)
"""
import pandas as pd
import numpy as np
import datetime
from matplotlib import pyplot as plt
import cv2
from sklearn import model_selection as ms
from sklearn import metrics
# plt.interactive(True)
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
df = pd.DataFrame(pd.read_csv('000001.csv',encoding='gbk'))
df = df.copy()
df = df[~df['volume'].isin([0])]
df = df.reset_index(drop=True)
data = df[['date', 'close', 'change(%)', 'largest', 'lowest', 'amount']]
predata = data.iloc[1219:1948, :]
data = data.iloc[0:1218, :]
data = data.copy()
time = data['date']
time = [datetime.datetime.strptime(i, '%Y/%m/%d') for i in time]
plt.figure()
plt.plot(time, data['close'], linewidth=0.5)
plt.xlabel('Time/Year')
plt.ylabel('Price/￥')
plt.grid(ls='--')
plt.title('收盘价')
plt.show()#dpi=500, bbox_inches='tight'
data['short'] = pd.Series.rolling(data['close'], window=4).mean()
data['long'] = pd.Series.rolling(data['close'], window=40).mean()
plt.figure()
plt.plot(time, data['close'], time, data['short'], time, data['long'], linewidth=0.3)
plt.xlabel('Date/Year')
plt.ylabel('Price/￥')
plt.grid(ls='--')
plt.legend(['close', 'short', 'long'])
# plt.savefig("temp_1.png", dpi=500, bbox_inches='tight')
plt.title('stock price, short-term moving average, long-term moving average')
plt.show()#dpi=500, bbox_inches='tight'
data['s-l'] = data['short'] - data['long']
data['signal'] = np.where(data['s-l'] > 0, 1, 0)
data['signal'] = np.where(data['s-l'] < 0, -1, data['signal'])
data['Market'] = data['close'].pct_change(1)
data['position'] = data['signal'].shift(1)
principal = 1000
rtn = []
money = []
# 无AI特征判断时的收益
for i in range(0, data.shape[0]):
    if data.loc[i, ['position']].values[0] == 1:
        rtn.append(data.loc[i, ['Market']].values[0])
    else:
        rtn.append(0)
for j in range(0, len(rtn)):
    money.append(principal)
    principal = principal + principal * rtn[j]
plt.figure(3)
plt.plot(time, money, linewidth=0.5)
plt.xlabel('Date/Year')
plt.ylabel('Assets/￥')
plt.grid(ls='--')
plt.title('total asset variation')
plt.show()#dpi=500, bbox_inches='tight'
# AI特征判断时的收益
data['la-lo'] = data['largest'] - data['lowest']
data['xla-lo'] = data['la-lo'].shift(1)
data['la-lo'] = (data['la-lo'] - data['xla-lo'])/data['amount']*1e10
GC, DC = [], []
for i in range(1, data.shape[0]):
    if data.loc[i, ['signal']].values[0] == 1:
        GC.append(i)
    elif data.loc[i, ['signal']].values[0] == -1:
        DC.append(i)
data['Market_'] = data['Market'].shift(1)
GC_data, DC_data = data.loc[GC, ['la-lo', 'change(%)', 'Market_']], data.loc[DC, ['la-lo', 'change(%)', 'Market_']]  # 取切片
GC_data['sign'] = np.where(GC_data['Market_'] >= 0, int(1), int(-1))
DC_data['sign'] = np.where(DC_data['Market_'] >= 0, int(1), int(-1))
x_G = GC_data.loc[GC, ['la-lo', 'change(%)']].values
x_G = x_G.astype(np.float32)
y_G = GC_data.loc[GC, 'sign'].values
y_G = y_G.astype(np.int32)
x_D = DC_data.loc[DC, ['la-lo', 'change(%)']].values
x_D = x_D.astype(np.float32)
y_D = DC_data.loc[DC, 'sign'].values
y_D = y_D.astype(np.int32)
def plot_decision_boundary(svm, x_text, y_text):
    x_min, x_max = x_text[:, 0].min()-1, x_text[:, 0].max()+1
    y_min, y_max = x_text[:, 1].min()-1, x_text[:, 1].max()+1
    hx = 0.001
    hy = 0.01
    xx, yy = np.meshgrid(np.arange(x_min, x_max, hx),np.arange(y_min, y_max, hy))
    x_hypo = np.c_[xx.ravel().astype(np.float32),yy.ravel().astype(np.float32)]
    _, zz = svm.predict(x_hypo)
    zz = zz.reshape(xx.shape)
    plt.contourf(xx, yy, zz, cmap=plt.cm.coolwarm, alpha=0.8)
    plt.scatter(x_text[:, 0], x_text[:, 1], c=y_text, s=10)
if __name__ == '__main__':
    kernels = [cv2.ml.SVM_LINEAR, cv2.ml.SVM_INTER, cv2.ml.SVM_SIGMOID, cv2.ml.SVM_RBF]
    xG_train, xG_text, yG_train, yG_text = ms.train_test_split(x_G, y_G, test_size=0.2, random_state=42)
    xD_train, xD_text, yD_train, yD_text = ms.train_test_split(x_D, y_D, test_size=0.2, random_state=42)
    plt.figure(figsize=(10, 10))
    for i, kernel in enumerate(kernels):
        svmG = cv2.ml.SVM_create()
        svmG.setKernel(kernel)
        svmG.train(xG_train, cv2.ml.ROW_SAMPLE, yG_train)
        bG, yG_pred = svmG.predict(xG_text)
        aG = metrics.accuracy_score(yG_text, yG_pred)
        print(aG)
        plt.subplot(2, 2, i + 1)
        plot_decision_boundary(svmG, xG_text, yG_text)
        plt.title('accuracy: %.2f' % aG)
    plt.show()
    plt.figure(figsize=(10, 10))
    for j, kernel in enumerate(kernels):
        svmD = cv2.ml.SVM_create()
        svmD.setKernel(kernel)
        svmD.train(xD_train, cv2.ml.ROW_SAMPLE, yD_train)
        bD, yD_pred = svmD.predict(xD_text)
        aD = metrics.accuracy_score(yD_text, yD_pred)
        print(aD)
        plt.subplot(2, 2, j + 1)
        plot_decision_boundary(svmD, xD_text, yD_text)
        plt.title('accuracy: %.2f' % aD)
    plt.show()
