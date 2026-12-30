from pathlib import Path
import token
from turtle import forward
import torch
from torch import nn
from torchvision.datasets import voc

folder = Path(__file__).resolve().parent
text = (folder / "data/shek.txt").read_text(encoding="utf-8")

chars = sorted(set(text))
vocab_size = len(chars) # 65
width = 128

stoi = {}
for i, char in enumerate(chars):
    stoi[char] = i

# Einstine => [5, 20, 35.....]
def encode(s):
    ans = []
    for char in s:
        ans.append(stoi[char])
    return ans

# [5, 20, 35.....] => Einstine
def decode(ids):
    return "".join(chars[i] for i in ids)

tokens = torch.tensor(encode(text)) ## [1, 2, 2, 1, 1,1 ,1 1, 1, 1, 1,1 ,1 1] 1000000
split = int(0.9 * len(tokens)) ## 90000 [1, 1, 1, 1, 2, 2, 3, 3, 1, 1, 1, 1, 1, 1,1 1, 1, ......]
train = tokens[:split] ## Training dataset
validation_set = tokens[split:] ## Validation dataset

context_size = 64

## [1, 1, 1, 2, 2,2 ,2 1, 1, 1, 1, 1, 1,1 1, 1, 1, 1, 1,1 ,1 1, ] => []
def get_example(data):
    start = torch.randint(len(data) - context_size, ()).item()
    x = data[start : start + context_size] ## my name is harkirat
    y = data[start + 1: start + 1 + context_size] ## y name is harkirats

    return x , y

print(get_example(train))

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.wquery = nn.Linear(width, width, bias= False)
        self.wkey = nn.Linear(width, width, bias= False)
        self.wvalue = nn.Linear(width, width, bias= False)

    def forward(self, x):
        T = len(x) #64
        q = self.wquery(x)
        k = self.wkey(x)
        v = self.wvalue(x)

        mask = torch.tril(torch.ones(T, T)) # 
        
        scores = q @ k.T / (width ** 0.5) # [T, T]
        scores = scores.masked_fill(mask == 0, -torch.inf)
        weights = torch.nn.functional.softmax(scores, dim = 1)

        return weights @ v

class Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(width)
        self.ln2 = nn.LayerNorm(width)
        self.head = Head()
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.ReLU(),
            nn.Linear(width * 4, width),
        )
    
    def forward(self, x):
        x = x + self.head(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.vocab = nn.Embedding(vocab_size, width)
        self.position = nn.Embedding(context_size, width)
        self.block1 = Block()
        self.block2 = Block()
        self.block3 = Block()
        self.norm = nn.LayerNorm(width)
        self.output = nn.Linear(width, vocab_size)

    def forward(self, ids):
        # ids = [64]
        positions = torch.arange(len(ids)) # [0, 1, 2, 3, 4]
        x = self.vocab(ids) + self.position(positions) # [64, 128] 
        x = self.block1(x) # [64, 128]
        x = self.block2(x) # [64, 128]
        x = self.block3(x) # [64, 128]
        x = self.norm(x) # [64, 128]
        return self.output(x) # [64, 65]