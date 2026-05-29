import torch
import os
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.nn.functional as F

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

######导入数据
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("CIFAR10_DATA_DIR", PROJECT_DIR / "data"))
PTH_DIR = PROJECT_DIR / "pth"

# 将数据增强
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),#随机水平翻转
    transforms.RandomCrop(size=(32, 32), padding=4),#cifar-10为32*32，随机裁剪
    transforms.ToTensor(),#转换为张量
    transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])#标准化，mean平均数，std标准差
])

# 加载CIFAR-10训练集
trainset = datasets.CIFAR10(root=str(DATA_DIR), train=True, download=False, transform=transform)
#trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True, num_workers=2)

# 加载CIFAR-10测试集
testset = datasets.CIFAR10(root=str(DATA_DIR), train=False, download=False, transform=transform)
#testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False, num_workers=2)

train_data_size=len(trainset)
test_data_size=len(testset)

#print(f"训练集的长度为：{train_data_size}")
#print(f"测试集的长度为：{test_data_size}")

train_dataload=DataLoader(dataset=trainset, batch_size=64, shuffle=True,drop_last=True)#shuffle=True随机打乱数据，drop_last=True丢弃最后一个不完整的批次
test_dataload=DataLoader(dataset=testset, batch_size=64, shuffle=False,drop_last=True)

class net(nn.Module):
    def __init__(self):
        super().__init__()#调用父类的构造函数
        self.main = nn.Sequential(
            #第一层
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3,padding=1),#卷积层 输入通道数为3，输出通道数为32，卷积核大小为3，padding为1保持输入输出尺寸不变
            nn.ReLU(),#激活函数，增加非线性
            nn.MaxPool2d(kernel_size=2, stride=2),# 池化层，kernel_size为2，stride为2，进行下采样，将特征图尺寸减半
            nn.BatchNorm2d(num_features=32),#正则化

            #第二层
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(num_features=64),

            #第三层
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3,padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.BatchNorm2d(num_features=128),
        )

        #分类
        self.fc=nn.Sequential(
            nn.Flatten(),#将多维输入展平为一维

            nn.Linear(128*4*4, 1024),#全连接层，输入特征数为128*4*4，输出特征数为1024
            nn.ReLU(),
            nn.Dropout(0.5),#dropout层，随机丢弃50%的神经元，防止过拟合

            nn.Linear(1024, 256),#全连接层，输入特征数为1024，输出特征数为256
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(256, 10)#全连接层，输入特征数为256，输出特征数为10，对应10个类别
        )

    def forward(self, x):
        return self.fc(self.main(x))#前向传播，先通过卷积层提取特征，再通过全连接层进行分类

my_net=net()
my_net=my_net.to(device)
#print(my_net)

loss_fn=nn.CrossEntropyLoss()#交叉熵损失函数，适用于多分类问题
loss_fn=loss_fn.to(device)

learing_rate = 1e-3
optim = torch.optim.Adam(my_net.parameters(),learing_rate)#Adam优化器，更新网络参数，学习率为1e-3

train_step=0
epochs=50
if __name__=='__main__':
    PTH_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(epochs):
        print(f"----------第{i+1}轮训练开始----------")
        my_net.train()#设置为训练模式，启用dropout和batchnorm等训练特定的层
        for j ,(imgs, targets) in enumerate(train_dataload):
            imgs=imgs.to(device)
            targets=targets.to(device)

            outputs=my_net(imgs)
            loss = loss_fn(outputs, targets)
            optim.zero_grad()#清空梯度
            loss.backward()#反向传播计算梯度
            optim.step()#更新参数

            train_step+=1
            if train_step%100==0:
                print(f"训练次数：{train_step},loss:{loss.item()}")

        my_net.eval()#设置为评估模式
        accuracy=0
        accuracy_total=0
        with torch.no_grad():
            for j,(imgs, targets) in enumerate(test_dataload):
                imgs=imgs.to(device)
                targets=targets.to(device)


                outputs=my_net(imgs)

                accuracy=(outputs.argmax(axis=1)==targets).sum()#计算预测正确的数量
                accuracy_total+=accuracy

            print(f'第{i+1}轮的准确率为：{accuracy_total/test_data_size}')
            torch.save(my_net, PTH_DIR / f'cifar10_acc_{accuracy_total/test_data_size}.pth')#保存模型参数，文件名包含当前轮数
