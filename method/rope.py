import torch


# #类似于三步运算符
# x=torch.tensor([1,2,3,4,5])
# y=torch.tensor([10,20,30,40,50])

# condition=x>3
# #1.torch.where方法：符合条件的会留下来，不符合条件的会被第二个张量填充上去
# result=torch.where(condition,x,y)
# print(result)

# #torch.arange方法：生成一个类似于等差序列的东西
# t1=torch.arange(0,10,2)
# print(t1)
# t2=torch.arange(5,0,-1)
# print(t2)

# #torch.outer方法[4,5,6]都乘1,2,3
# v1=torch.tensor([1,2,3])
# v2=torch.tensor([4,5,6])
# result=torch.outer(v1,v2)
# print(result)

#shape一共有2个行为2列为3的矩阵
t3=torch.tensor([[[1,2,3],[4,5,6]],[[13,14,15],[16,17,18]]])
t4=torch.tensor([[[7,8,9],[10,11,12]],[[19,20,21],[22,23,24]]])
print("t3形状是：",t3.shape)



#cat是拼接两个矩阵
'''
tensor([[[ 1,  2,  3],
         [ 4,  5,  6]],

        [[13, 14, 15],
         [16, 17, 18]],

        [[ 7,  8,  9],
         [10, 11, 12]],

        [[19, 20, 21],
         [22, 23, 24]]])
torch.Size([4, 2, 3])
本来是torch.Size([2, 2, 3])，dim=0从第1个维度上拼接，变成torch.Size([4, 2, 3])
'''
result_cat1=torch.cat((t3,t4),dim=0)#在第0个维度上进行拼接
print(result_cat1)
print("result_cat1形状是：",result_cat1.shape)


'''
tensor([[[ 1,  2,  3],
         [ 4,  5,  6],
         [ 7,  8,  9],
         [10, 11, 12]],

        [[13, 14, 15],
         [16, 17, 18],
         [19, 20, 21],
         [22, 23, 24]]])
torch.Size([2, 4, 3])
'''
result_cat2=torch.cat((t3,t4),dim=1)#在第2个维度上进行拼接
print(result_cat2)
print("result_cat2形状是：",result_cat2.shape)


'''
tensor([[[ 1,  2,  3,  7,  8,  9],
         [ 4,  5,  6, 10, 11, 12]],

        [[13, 14, 15, 19, 20, 21],
         [16, 17, 18, 22, 23, 24]]])
torch.Size([2, 2, 6])
'''
result_cat3=torch.cat((t3,t4),dim=-1)#在最后一个维度上进行拼接
print(result_cat3)
print("result_cat3形状是：",result_cat3.shape)


#unsqueeze：强加一层括号，不改变里面东西的前提下，硬生生套一个外壳，增加一个维度
'''
加括号前 t1：
形状是 [3]，内容长这样：[1, 2, 3]。
(就像一辆车，上面坐了 3 个人)

加括号后 t2：
执行了 t1.unsqueeze(0) 之后，形状变成了 [1, 3]，内容变成了 [[1, 2, 3]]。
'''
t5=torch.Tensor([1,2,3])
t6=t5.unsqueeze(0)
print(t5.shape)
print(t6)
print(t6.shape)

