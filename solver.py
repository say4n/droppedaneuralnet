import os
import glob
import torch
import pandas as pd
import numpy as np
from scipy.optimize import linear_sum_assignment

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available() else "cpu"
)


def load_data():
    """Loads historical data for model verification."""
    df = pd.read_csv("historical_data_and_pieces/historical_data.csv")
    inputs = torch.tensor(df.iloc[:, :48].values, dtype=torch.float32).to(device)
    targets = torch.tensor(df["pred"].values, dtype=torch.float32).to(device)
    return inputs, targets


def load_pieces():
    """Loads all 97 model pieces."""
    pieces = {}
    paths = glob.glob("historical_data_and_pieces/pieces/piece_*.pth")
    for path in paths:
        idx = int(os.path.basename(path).split("_")[1].split(".")[0])
        pieces[idx] = torch.load(path, map_location=device, weights_only=True)
    return pieces


def pair_blocks(pieces):
    """
    Pairs (96, 48) and (48, 96) layers using the Dynamic Isometry metric.
    Correct pairs exhibit a high |trace(P)| / frobenius_norm(P) ratio.
    """
    inp_layers = {idx: p for idx, p in pieces.items() if p["weight"].shape == (96, 48)}
    out_layers = {idx: p for idx, p in pieces.items() if p["weight"].shape == (48, 96)}

    inp_keys = sorted(list(inp_layers.keys()))
    out_keys = sorted(list(out_layers.keys()))
    cost_matrix = np.zeros((48, 48))

    for i, i_idx in enumerate(inp_keys):
        w_inp = inp_layers[i_idx]["weight"]
        for j, o_idx in enumerate(out_keys):
            w_out = out_layers[o_idx]["weight"]

            # P = W_out @ W_inp (48x96 @ 96x48 -> 48x48)
            P = torch.matmul(w_out, w_inp)
            score = abs(torch.trace(P).item()) / (torch.norm(P, p="fro").item() + 1e-8)
            cost_matrix[i, j] = -score  # Minimize negative score

    ri, ci = linear_sum_assignment(cost_matrix)
    pairing = {inp_keys[r]: out_keys[c] for r, c in zip(ri, ci)}
    return pairing


def evaluate(blocks, last_layer, inputs, targets):
    """Computes MSE for a given sequence of blocks."""
    x = inputs
    for b in blocks:
        z = torch.matmul(x, b["wi"].t()) + b["bi"]
        z = torch.relu(z)
        x = x + torch.matmul(z, b["wo"].t()) + b["bo"]
    y_hat = torch.matmul(x, last_layer["weight"].t()) + last_layer["bias"]
    return torch.mean((y_hat.squeeze() - targets) ** 2).item()


def solve():
    print("Loading pieces and historical data...")
    pieces = load_pieces()
    inputs, targets = load_data()
    last_idx = 85  # Piece 85 is the 1x48 LastLayer
    last_layer = pieces[last_idx]

    print("Pairing layers using Dynamic Isometry...")
    pairing = pair_blocks(pieces)

    blocks = []
    for i, o in pairing.items():
        blocks.append(
            {
                "ids": (i, o),
                "wi": pieces[i]["weight"],
                "bi": pieces[i]["bias"],
                "wo": pieces[o]["weight"],
                "bo": pieces[o]["bias"],
                "out_w_var": pieces[o]["weight"].var().item(),
            }
        )

    # Initial sequence based on weight variance heuristic
    blocks.sort(key=lambda x: x["out_w_var"])
    current_mse = evaluate(blocks, last_layer, inputs, targets)

    print(f"Initial sequence MSE: {current_mse:.8f}")
    print("Refining sequence via hill climbing...")

    # Adjacent swap optimization (hill climbing)
    improved = True
    while improved:
        improved = False
        for i in range(len(blocks) - 1):
            blocks[i], blocks[i + 1] = blocks[i + 1], blocks[i]
            new_mse = evaluate(blocks, last_layer, inputs, targets)
            if new_mse < current_mse:
                current_mse = new_mse
                improved = True
            else:
                blocks[i], blocks[i + 1] = blocks[i + 1], blocks[i]
        if current_mse < 1e-12:
            break

    print(f"Optimization complete. Final MSE: {current_mse:.12f}")

    if current_mse < 1e-6:
        ans = []
        for b in blocks:
            ans.extend([str(b["ids"][0]), str(b["ids"][1])])
        ans.append(str(last_idx))
        print("\nRECONSTRUCTED INDICES:")
        print(",".join(ans))


if __name__ == "__main__":
    solve()
