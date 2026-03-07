import math
import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import Dataset,DataLoader,Subset
from tqdm import tqdm

def rotate_half(x):
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)

def apply_rope(q, k, sin, cos):
    q = q * cos + rotate_half(q) * sin
    k = k * cos + rotate_half(k) * sin
    return q, k

class RotaryEmbedding(nn.Module):
    def __init__(self, dim, max_len=2048):
        super().__init__()
        inv_freq = 1 / (10000 ** (torch.arange(0.0, dim, 2).float() / dim))
        t = torch.arange(max_len).float()
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("sin", emb.sin()[None, None, :, :])
        self.register_buffer("cos", emb.cos()[None, None, :, :])

    def forward(self, seq_len):
        return self.sin[:,:,:seq_len,:], self.cos[:,:,:seq_len,:]

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out = nn.Linear(d_model, d_model)

        self.rope = RotaryEmbedding(self.d_head)

    def forward(self, x, past_kv=None):
        B, T, D = x.shape
        qkv = self.qkv(x)
        q, k, v = torch.chunk(qkv, chunks=3, dim=-1)

        sin, cos = self.rope(T)
        q, k = apply_rope(q, k, sin, cos)

        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=-2)
            v = torch.cat([past_v, v], dim=-2)

        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn = attn.softmax(dim=-1)

        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(B, T, D)

        return self.out(out), (k, v)

class MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.GELU()

    def forward(self, hidden_state):
        gate = self.act_fn(self.gate_proj(hidden_state))
        up = self.up_proj(hidden_state)
        return self.down_proj(gate * up)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ffn = MLP(hidden_size=d_model, intermediate_size=d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, past_kv=None):
        attn_out, kv = self.attn(self.norm1(x), past_kv)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return x, kv

class ARTimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim, d_model=128, n_heads=4, num_layers=2, d_ff=256, pred_len=24, head_dim=32):
        super().__init__()
        self.pred_len = pred_len

        self.embedding = nn.Linear(input_dim, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(num_layers)])
        self.head = nn.Sequential(
            nn.Linear(d_model, head_dim),
            nn.GELU(),
            nn.Linear(head_dim, input_dim)
        )

    def encode_backbone(self, x, past_kvs=None):
        x = self.embedding(x)

        new_past_kvs = []
        for i, block in enumerate(self.blocks):
            past = None if past_kvs is None else past_kvs[i]
            x, kv = block(x, past)
            new_past_kvs.append(kv)

        return x, new_past_kvs

    def forward(self, x, future=None, teacher_forcing_ratio=0.0):
        B, T, C = x.shape
        preds = []

        hidden, past_kvs = self.encode_backbone(x)
        cur_input = x[:,-1:,:]

        for t in range(self.pred_len):
            hidden, past_kvs = self.encode_backbone(cur_input, past_kvs)

            last_hidden = hidden[:,-1:,:]

            next_pred = self.head(last_hidden)
            preds.append(next_pred)

            if self.training and future is not None:
                if torch.rand(1).item() < teacher_forcing_ratio:
                    next_input = future[:, t:t+1, :]
                else:
                    next_input = next_pred
            else:
                next_input = next_pred

            cur_input = torch.cat((cur_input, next_input), dim=1)

        return torch.cat(preds, dim=1)

#------------------------------------------------------------
class TimeSeriesDataset(Dataset):
    def __init__(self, data, his_len, pred_len):
        self.data = data
        self.his_len = his_len
        self.pred_len = pred_len
        self.T = data.shape[0]

        self.num_samples = self.T - self.his_len - self.pred_len + 1
        assert self.num_samples > 0 , "cannot cut it."

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        x = self.data[idx:idx+self.his_len]
        y = self.data[idx+self.his_len:idx+self.his_len+self.pred_len]
        return x, y

def demo():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    df = pd.read_csv("ETTh1.csv",header=0)
    data = df.values[:,-1:].astype(np.float32)
    print(data.shape)
    mean = np.mean(data)
    std = np.std(data)
    data = (data - mean) / std

    dataset = TimeSeriesDataset(data, his_len=96, pred_len=24)
    total_len = len(dataset)
    train_len = int(total_len * 0.9)
    train_dataset = Subset(dataset, range(0, train_len))
    valid_dataset = Subset(dataset, range(train_len, total_len))
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=32, shuffle=False)

    model = ARTimeSeriesTransformer(input_dim=data.shape[-1], d_model=128, n_heads=4, num_layers=2, d_ff=256, pred_len=24).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.MSELoss()

    epochs = 10
    for epoch in range(epochs):
        model.train()
        loss_train = 0
        loop = tqdm(train_loader,total=len(train_loader), leave=True)
        for X, Y in loop:
            X, Y = X.to(device), Y.to(device)
            teacher_forcing_ratio = max(0.5 * (1 - epoch / epochs), 0.1)
            pred = model(X, future=Y, teacher_forcing_ratio=teacher_forcing_ratio)
            loss = criterion(pred, Y)
            loss_train += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        loss_train /= len(train_loader)
        print(f"epoch: {epoch + 1}, train_loss: {loss_train:.8f}")

        model.eval()
        loss_valid = 0
        with torch.no_grad():
            for X, Y in valid_loader:
                X, Y = X.to(device), Y.to(device)
                pred = model(X, future=None, teacher_forcing_ratio=0.0)
                loss = criterion(pred, Y)
                loss_valid += loss.item()
            loss_valid /= len(valid_loader)
            print(f"epoch: {epoch + 1}, valid_loss: {loss_valid:.8f}")

    torch.save(model.state_dict(), "transformers_univariate.pth")

if __name__ == "__main__":
    demo()


