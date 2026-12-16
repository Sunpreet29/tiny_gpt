import torch
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn

x = torch.linspace(-5, 5, 1000).reshape((-1,1))
y = 2*x + 1
batch_size = 64
device = "cpu"
iterations = 100
lr = 1e-2

dataset = TensorDataset(x,y)
train_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

class LinearRegressor(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(1, 1)
        )

    def forward(self, x):
        output = self.network(x)
        return output


model = LinearRegressor().to(device)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=lr)


def train(dataloader, model, loss_fn, optimizer):
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

    return loss

for i in range(iterations):
    loss = train(train_loader, model, loss_fn, optimizer)
    if (i+1)%10 == 0:
        print(f"The loss after {i+1}th iteration: {loss:.9f}")

print("Training done")
print(model.state_dict().items())