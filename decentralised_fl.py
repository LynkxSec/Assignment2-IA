import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset


# -----------------------------
# Model
# -----------------------------
class Net(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------
# Blockchain
# -----------------------------
class Blockchain:
    def __init__(self):
        self.chain = []

    def add_update(self, client_id, model_state):
        self.chain.append(
            {
                "client": client_id,
                "weights": copy.deepcopy(model_state),
            }
        )

    def get_latest_updates(self, num_clients):
        return self.chain[-num_clients:]


# -----------------------------
# Federated Client
# -----------------------------
class FLClient:
    def __init__(self, client_id, dataset):

        self.client_id = client_id
        self.model = Net()

        self.loader = DataLoader(
            dataset,
            batch_size=32,
            shuffle=True,
        )

    def train_local(self):

        criterion = nn.CrossEntropyLoss()

        optimizer = optim.SGD(
            self.model.parameters(),
            lr=0.01,
        )

        self.model.train()

        for images, labels in self.loader:

            optimizer.zero_grad()

            outputs = self.model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

    def get_weights(self):
        return copy.deepcopy(self.model.state_dict())

    def set_weights(self, state):
        self.model.load_state_dict(copy.deepcopy(state))


# -----------------------------
# Aggregation
# -----------------------------
def average_weights(weight_list):

    avg = copy.deepcopy(weight_list[0])

    for key in avg.keys():

        for w in weight_list[1:]:
            avg[key] += w[key]

        avg[key] /= len(weight_list)

    return avg


# -----------------------------
# Evaluation
# -----------------------------
def evaluate(model, test_loader):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in test_loader:

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()

            total += labels.size(0)

    return correct / total


# -----------------------------
# Main
# -----------------------------
NUM_CLIENTS = 5
NUM_ROUNDS = 10

transform = transforms.ToTensor()

trainset = datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform,
)

testset = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform,
)

testloader = DataLoader(testset, batch_size=128)

partition_size = len(trainset) // NUM_CLIENTS

clients = []

for i in range(NUM_CLIENTS):

    start = i * partition_size

    end = start + partition_size

    subset = Subset(
        trainset,
        list(range(start, end)),
    )

    clients.append(
        FLClient(i, subset)
    )

blockchain = Blockchain()

global_model = Net()

for rnd in range(NUM_ROUNDS):

    print(f"\nRound {rnd+1}")

    blockchain.chain = []

    for client in clients:

        client.set_weights(
            global_model.state_dict()
        )

        client.train_local()

        blockchain.add_update(
            client.client_id,
            client.get_weights(),
        )

    updates = blockchain.get_latest_updates(
        NUM_CLIENTS
    )

    weights = [
        u["weights"] for u in updates
    ]

    aggregated = average_weights(weights)

    global_model.load_state_dict(
        aggregated
    )

    acc = evaluate(
        global_model,
        testloader,
    )

    print(
        f"Global Accuracy: {acc:.4f}"
    )

print("\nTraining complete")
