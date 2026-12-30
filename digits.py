from pathlib import Path
import torch
from torch import nn

from torchvision.datasets import MNIST
## Generating the dataset

batch_size = 32

folder = Path(__file__).resolve().parent

train = MNIST(folder / "data", train = True, download=True)
test = MNIST(folder / "data", train = False, download=True)

inputs_train, outputs_train = train.data.flatten(1) / 255, train.targets ## 60000x784
inputs_validation, outputs_vaidation = test.data.flatten(1) / 255, test.targets

model = nn.Sequential(
    nn.Linear(784, 128),
    nn.ReLU(),
    nn.Linear(128, 10)
)

optimizer = torch.optim.AdamW(model.parameters(), lr = 0.001)

for epoch in range(0, 5000):
    for start in range(0, len(inputs_train), batch_size):
        end = start + batch_size
        inputs = inputs_train[start: end] # [[0.1, 0.22], [0.2, 0.33], [0.53, 0.99].....] 32 such examples
        expected_outputs = outputs_train[start: end] # [0, 1, 1, 0]  32 such examples
        actual_output = model(inputs) # [[4, 10, 10, 21, 1, 1, 1, 1], [5, 20], [10, 20]] 32 such examples
        loss = torch.nn.functional.cross_entropy(actual_output, expected_outputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (epoch % 10 == 0):
        outputs = model(inputs_validation) #[[4, 10, 1, 2, 2, 1, 1, 1, 1, 1, 1], [5, 20, 100, 100, 2, 2, 2, 2, 99999], [20, 10]] => [1, 1, 0]
        expected_outputs = outputs_vaidation # [1, 0, 0, 0]
        outputs_ans = outputs.argmax(dim = 1)
        accuracy = (expected_outputs == outputs_ans).long().sum() / len(outputs_ans)
        print(f"Accuracy in epoch {epoch} is {accuracy}")

print(model(torch.ones(1, 2))) ## [1, 1]
print(model(torch.zeros(1, 2))) ## [0, 0]