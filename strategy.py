"""
2014-01-01——2022-01-01  Dual Moving Average Strategy (4-Day, 21-Day) for Ping An Bank (000001)
"""
import pandas as pd
import numpy as np
import datetime
from matplotlib import pyplot as plt
import cv2
from sklearn import model_selection as ms
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
df = pd.DataFrame(pd.read_csv('000001.csv',encoding='gbk'))
df = df.copy()
df = df[~df['volume'].isin([0])]
df = df.reset_index(drop=True)
data = df[['date', 'close', 'change(%)', 'largest', 'lowest', 'amount']]
data = data.copy()
time = data['date']
time = [datetime.datetime.strptime(i, '%Y/%m/%d') for i in time]
data['short'] = pd.Series.rolling(data['close'], window=1).mean()
data['long'] = pd.Series.rolling(data['close'], window=40).mean()
data['s-l'] = data['short'] - data['long']
data['signal'] = np.where(data['s-l'] > 0, 1, 0)
data['signal'] = np.where(data['s-l'] < 0, -1, data['signal'])
data['signal'].value_counts()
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
plt.title('Total Assets Variation')
plt.show()#dpi=500, bbox_inches='tight'
# AI特征判断时的收益
data['la-lo'] = data['largest'] - data['lowest']
data['xla-lo'] = data['la-lo'].shift(1)
data['la-lo'] = (data['la-lo'] - data['xla-lo'])/data['amount']*1e10
data['Market_'] = data['Market'].shift(1)
predata = data.iloc[1219:1948, :]
predata.reset_index(drop=True, inplace=True)
data = data.iloc[0:1218, :]
time_p = time[1219:1948]
GC, DC, GP, DP = [], [], [], []
for i in range(1, data.shape[0]):
    if data.loc[i, ['signal']].values[0] == 1:
        GC.append(i)
    elif data.loc[i, ['signal']].values[0] == -1:
        DC.append(i)
for i in range(0, predata.shape[0]):
    if predata.loc[i, ['signal']].values[0] == 1:
        GP.append(i)
    elif predata.loc[i, ['signal']].values[0] == -1:
        DP.append(i)
GC_data, DC_data = data.loc[GC, ['la-lo', 'change(%)', 'Market_']], \
                   data.loc[DC, ['la-lo', 'change(%)', 'Market_']]  # 取切片
GP_data, DP_data = predata.loc[GP, ['la-lo', 'change(%)', 'Market_']], \
                   predata.loc[DP, ['la-lo', 'change(%)', 'Market_']]  # 取切片
GP_, DP_ = GP_data[['la-lo', 'change(%)']], DP_data[['la-lo', 'change(%)']]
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
if __name__ == '__main__':
    xG_train, xG_text, yG_train, yG_text = ms.train_test_split(x_G, y_G, test_size=0.8, random_state=0)
    xD_train, xD_text, yD_train, yD_text = ms.train_test_split(x_D, y_D, test_size=0.8, random_state=0)
    svmG = cv2.ml.SVM_create()
    svmG.setKernel(cv2.ml.SVM_INTER)
    svmG.train(xG_train, cv2.ml.ROW_SAMPLE, yG_train)
    GP_ = GP_.values
    GP_ = GP_.astype(np.float32)
    bG, yG_pred = svmG.predict(GP_)
    GP_data['new'] = yG_pred
    svmD = cv2.ml.SVM_create()
    svmD.setKernel(cv2.ml.SVM_RBF)
    svmD.train(xD_train, cv2.ml.ROW_SAMPLE, yD_train)
    DP_ = DP_.values
    DP_ = DP_.astype(np.float32)
    bD, yD_pred = svmG.predict(DP_)
    DP_data['new'] = yD_pred
    predata['new'] = 0
    for i in range(0, GP_.shape[0]-1):
        predata.loc[GP[i], 'new'] = GP_data.loc[GP[i], 'new']
    for i in range(0, DP_.shape[0]-1):
        predata.loc[DP[i], 'new'] = DP_data.loc[DP[i], 'new']
    rtn_p, money_p, principal = [], [], 1000
    status = 0
    for i in range(0, predata.shape[0]):
        if status == 0:
            if predata.loc[i, ['new']].values[0] == 1 & predata.loc[i, 'signal'] == 1:
                rtn_p.append(predata.loc[i, ['Market']].values[0])
                status = 1
            else:
                rtn_p.append(0)
        elif status == 1:
            if predata.loc[i, 'signal'] == 1:
                rtn_p.append(predata.loc[i, ['Market']].values[0])
            elif predata.loc[i, ['new']].values[0] == -1 & predata.loc[i, 'signal'] == -1:
                rtn_p.append(predata.loc[i, ['Market']].values[0])
            else:
                rtn_p.append(0)
                status = 0
    for i in range(0, len(rtn_p)):
        money_p.append(principal)
        principal = principal + principal * rtn[i]

    money1 = []
    principal1 = 1000
    rtn1 = rtn[1219:1948]
    for i in range(0, len(rtn1)):
        money1.append(principal1)
        principal1 = principal1 + principal1 * rtn1[i]
    plt.figure(3)
    plt.plot(time_p, money_p, linewidth=0.5)
    plt.plot(time_p, money1, linewidth=0.5)
    plt.xlabel('Date/Year')
    plt.ylabel('Assets/￥')
    plt.grid(ls='--')
    plt.title('Total Assets Variation')
    plt.legend(['AI_CTA', 'CTA'])
    plt.show()#dpi=500, bbox_inches='tight'
