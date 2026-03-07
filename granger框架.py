import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

# -----------------------------
# 固定随机种子
# -----------------------------
torch.manual_seed(42)


# -----------------------------
# Helper: create lagged dataset
# -----------------------------
def create_lagged_data(x, lag):
    T, d = x.shape
    X, y = [], []
    for t in range(lag, T):
        X.append(x[t - lag:t].reshape(-1))
        y.append(x[t])
    return torch.stack(X), torch.stack(y)


# -----------------------------
# Linear predictor
# -----------------------------
class LinearPredictor(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x):
        return self.linear(x)

# -----------------------------
# Step 1: select optimal lag
# -----------------------------
def select_lag(B, Lmax=24, epochs=500, lr=1e-3, weight_decay=1e-2, device="cuda:0"):
    best_lag = 1
    best_loss = float('inf')

    for lag in range(1, Lmax + 1):
        X, y = create_lagged_data(B, lag)
        model = LinearPredictor(X.shape[1], y.shape[1]).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()

        for _ in range(epochs):
            optimizer.zero_grad()
            loss_fn(model(X), y).backward()
            optimizer.step()

        with torch.no_grad():
            curr_loss = loss_fn(model(X), y).item()
        if curr_loss < best_loss:
            best_loss = curr_loss
            best_lag = lag

    return best_lag


# -----------------------------
# Step 2: compute GC for multiple covariates
# -----------------------------
def granger_causality_multi(A, B, lag, epochs=1000, lr=1e-3, weight_decay=1e-2, n_trials=3, device="cuda:0"):
    """
    A: [T, d_a] covariates
    B: [T, d_b] target
    Returns: GC_list for each covariate
    """
    T, d_a = A.shape
    _, d_b = B.shape

    # 标准化
    B = (B - B.mean(0)) / B.std(0)
    A = (A - A.mean(0)) / A.std(0)

    # Baseline model: B history only
    X_B, y = create_lagged_data(B, lag)
    model_B = LinearPredictor(X_B.shape[1], y.shape[1]).to(device)
    optimizer = optim.Adam(model_B.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.MSELoss()

    for _ in range(epochs):
        optimizer.zero_grad()
        loss_fn(model_B(X_B), y).backward()
        optimizer.step()

    with torch.no_grad():
        e_B = y - model_B(X_B)
        var_B = e_B.var(dim=0)  # [d_b]

    GC_list = []

    # Loop over each covariate
    for i in range(d_a):
        Ai = A[:, i:i + 1]
        GC_i_total = 0.0

        for trial in range(n_trials):
            X_AB, _ = create_lagged_data(torch.cat([B, Ai], dim=1), lag)
            model_AB = LinearPredictor(X_AB.shape[1], y.shape[1]).to(device)
            optimizer = optim.Adam(model_AB.parameters(), lr=lr, weight_decay=weight_decay)

            for _ in range(epochs):
                optimizer.zero_grad()
                loss_fn(model_AB(X_AB), y).backward()
                optimizer.step()

            with torch.no_grad():
                e_AB = y - model_AB(X_AB)
                var_AB = e_AB.var(dim=0)
                GC_i_total += torch.log(var_B / var_AB).mean().item()

        GC_i = GC_i_total / n_trials
        GC_list.append(GC_i)

    return GC_list

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(device)

    df = pd.read_csv("ETTm2.csv")
    data = df.values[:,1:].astype(np.float32)
    B = data[:, -1:]  # shape: [T,1] 目标
    A = data[:, :-1]  # shape: [T, D-1] 协变量
    # 转为 torch.Tensor
    B = torch.from_numpy(B).to(device)  # [T,1]
    A = torch.from_numpy(A).to(device)  # [T, D-1]

    # Step 1: select lag
    Lmax = 24
    l_star = select_lag(B, Lmax)
    print("Selected lag l*:", l_star)

    # Step 2: compute GC
    GC_list = granger_causality_multi(A, B, l_star)
    for i, gc in enumerate(GC_list):
        print(f"GC of A{i + 1} -> B: {gc:.4f}")

