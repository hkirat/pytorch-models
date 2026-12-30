"""Train the one-head transformer on one Shakespeare passage at a time."""
import torch
from torch.nn import functional as F
from transformer import GPT, context_size, decode, encode, get_example, train

model = GPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)

for step in range(1, 6001):
    # Each answer is the character one position ahead.
    x, y = get_example(train)       # [64]
    logits = model(x)               # [64, 65]
    loss = F.cross_entropy(logits, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step == 1 or step % 500 == 0:
        print(f"Step {step} | passage loss {loss.item():.3f}")

# Generate text one character at a time, feeding each prediction back in.
ids = torch.tensor(encode("First Citizen:")) # []

model.eval()
with torch.no_grad():
    for _ in range(500):
        logits = model(ids[-context_size:])     # the model sees at most 64 characters
        probs = F.softmax(logits[-1], dim=0)    # [65], guess for the next character
        next_id = torch.multinomial(probs, 1)   # [1], sample from the guess
        ids = torch.cat([ids, next_id])

print(decode(ids.tolist()))


