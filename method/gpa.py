# import torch
# import torch.nn as nn

# #丢弃，防止过拟合，p是丢弃的概率
# dropout_layer = nn.Dropout(p=0.5)

# t1=torch.Tensor([1,2,3])
# #张量应用丢弃层
# t2=dropout_layer(t1)
# # 这里Dropout随机丢弃了1，为了保持期望不变，将1和3扩大两倍
# #如果p是0.3的话会扩大另外的倍数
# print(t2)



# import torch
# import torch.nn as nn

# #做一次维度的变换，并保留特征之间的加权组合
# #输入的特征值，输出的特征值，
# layer = nn.Linear(in_features=3, out_features=5, bias=True)
# t1 = torch.Tensor([1, 2, 3])  # shape: (3,)

# t2 = torch.Tensor([[1, 2, 3]])  # shape: (1, 3)
# # 这里应用的w和b是随机的，真实训练里会在optimizer上更新
# output2 = layer(t2)             # shape: (1, 5)
# print(output2)
# #线性变化，就是对应用的张量乘以一个w矩阵+b



# import torch

# #改变张量形状
# t = torch.tensor([[ 1,  2,  3,  4,  5,  6],
#                   [ 7,  8,  9, 10, 11, 12]])
# t_view1 = t.view(3, 4)
# print(t_view1)
# t_view2 = t.view(4, 3)
# print(t_view2)



# import torch

# #进行维度的交换

# t1=torch.Tensor([[1,2,3],[4,5,6]])#（2,3)
# print(t1.shape)
# #交换第一维和第二维
# t1=t1.transpose(0,1)
# print(t1)
# print(t1.shape)

# import torch

# x = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])

# #掩码计算的时候用到的方法
# print(torch.triu(x))
# # 输出：
# # tensor([[1, 2, 3],
# #         [0, 5, 6],
# #         [0, 0, 9]])

# #diagonal=1上移对角线，diagonal=-1下移对角线
# print(torch.triu(x, diagonal=1))
# # 输出：
# # tensor([[0, 2, 3],
# #         [0, 0, 6],
# #         [0, 0, 0]])


import torch


#reshape和view方法有点相似
#先用arrange一个一行六列的矩阵
x = torch.arange(1, 7)  # tensor([1, 2, 3, 4, 5, 6])
y = torch.reshape(x, (2, 3))
print(y)
# 输出：
# tensor([[1, 2, 3],
#         [4, 5, 6]])

# 使用 -1 自动推断
z = torch.reshape(x, (3, -1))
print(z)
# 输出：
# tensor([[1, 2],
#         [3, 4],
#         [5, 6]])
