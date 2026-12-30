import torch
from torch import nn

## Generating the dataset

batch_size = 32
def examples(count):
    inputs = torch.rand((count, 2)) * 3
    inputs_x, inputs_y = inputs[:, 0], inputs[:, 1]

    output = (inputs_x * inputs_y).unsqueeze(1)
    return inputs, output

inputs_train, outputs_train = examples(5000)
inputs_validation, outputs_vaidation = examples(100)

model = nn.Sequential(
    nn.Linear(2, 64),
    nn.ReLU(),
    nn.Linear(64, 1)
)

optimizer = torch.optim.AdamW(model.parameters(), lr = 0.001)

for epoch in range(0, 5000):
    for start in range(0, len(inputs_train), batch_size):
        end = start + batch_size
        inputs = inputs_train[start: end] # [[1, 2], [2, 3], [3, 100].....] 32 such examples
        expected_outputs = outputs_train[start: end] # [[3], [5], [103], ...]  32 such examples
        actual_output = model(inputs) # [[10000], [1010101], [-1000]] 32 such examples

        loss = torch.nn.functional.mse_loss(actual_output, expected_outputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (epoch % 10 == 0):
        outputs = model(inputs_validation)
        expected_outputs = outputs_vaidation
        loss = torch.nn.functional.mse_loss(outputs, expected_outputs)
        print(f"Loss in epoch {epoch} is {loss}")

print(model(torch.ones(1, 2))) ## [1, 1]
print(model(torch.zeros(1, 2))) ## [0, 0]