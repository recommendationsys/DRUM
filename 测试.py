from torch.autograd import Variable
import torch
from keras.src.ops import nn
import matplotlib.pyplot as plt
import numpy as np

class Net(torch.nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(Net,self).__init__()
        self.hidden = torch.nn.Linear(input_size, hidden_size)
        self.predict = torch.nn.Linear(hidden_size, output_size)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.relu(self.hidden(x))
        x = self.predict(x)
        return x


net = Net(1,10,1)
x = torch.unsqueeze(torch.linspace(-1,1,100),dim=1)
y = x + 1
x,y = Variable(x),Variable(y)
plt.ion()
optimizer = torch.optim.Adam(net.parameters(),lr=0.2)
loss_func = torch.nn.MSELoss()

for i in range(200):
    prediction = net.forward(x)
    loss = loss_func(prediction,y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if i % 10 == 0:
        plt.cla()
        plt.scatter(x.data.numpy(),y.data.numpy())
        plt.plot(x.data.numpy(),prediction.data.numpy(),"r-",lw=5)
        plt.pause(0.01)
plt.ioff()
plt.show()