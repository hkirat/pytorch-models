import torch
from torch import nn

## Generating the dataset

batch_size = 32
def examples(count):
    inputs = torch.rand((count, 2)) * 2 - 1 # [[0.1, 0.2], [0.7, 0.7]] -> [0, 1]
    inputs_x, inputs_y = inputs[:, 0], inputs[:, 1] # [[0.1], [0.7]] , [[0.2], [0.7]]

    output = (inputs_x **2 + inputs_y ** 2 > 0.5 ** 2).long()
    return inputs, output

inputs_train, outputs_train = examples(5000) ## 5000x2
inputs_validation, outputs_vaidation = examples(1000)

model = nn.Sequential(
    nn.Linear(2, 64),
    nn.ReLU(),
    nn.Linear(64, 2)
)

optimizer = torch.optim.AdamW(model.parameters(), lr = 0.001)

for epoch in range(0, 5000):
    for start in range(0, len(inputs_train), batch_size):
        end = start + batch_size
        inputs = inputs_train[start: end] # [[0.1, 0.22], [0.2, 0.33], [0.53, 0.99].....] 32 such examples
        expected_outputs = outputs_train[start: end] # [0, 1, 1, 0]  32 such examples
        actual_output = model(inputs) # [[4, 10], [5, 20], [10, 20]] 32 such examples

        loss = torch.nn.functional.cross_entropy(actual_output, expected_outputs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (epoch % 10 == 0):
        outputs = model(inputs_validation) #[[4, 10], [5, 20], [20, 10]] => [1, 1, 0]
        expected_outputs = outputs_vaidation # [1, 0, 0, 0]
        outputs_ans = (outputs[:, 0] < outputs[:, 1]).long() # [1, 1, 0, 0]
        accuracy = (expected_outputs == outputs_ans).long().sum() / len(outputs_ans)
        print(f"Accuracy in epoch {epoch} is {accuracy}")

print(model(torch.ones(1, 2))) ## [1, 1]
print(model(torch.zeros(1, 2))) ## [0, 0]