import os

import numpy as np
import torch

os.makedirs("processed", exist_ok=True)

for seq in [f"{i:02d}" for i in range(11)]:
    predicted_sequence = np.loadtxt(f"sequences/{seq}_predicted.txt").reshape(-1, 4, 4)
    predicted_rel = np.zeros_like(predicted_sequence)
    for i in range(1, predicted_sequence.shape[0]):
        predicted_rel[i] = np.linalg.inv(predicted_sequence[i - 1]) @ predicted_sequence[i]
    predicted_rel[0] = predicted_sequence[0]

    true_sequence = np.loadtxt(f"sequences/{seq}_truth.txt").reshape(-1, 3, 4)
    true_sequence = np.concat((true_sequence, np.array([[[0, 0, 0, 1]]] * true_sequence.shape[0])), axis=1)
    true_rel = np.zeros((true_sequence.shape[0] - 2, 4, 4), dtype=np.float64)
    for i in range(0, true_sequence.shape[0] - 2):
        true_rel[i] = np.linalg.inv(true_sequence[i]) @ true_sequence[i + 1]

    torch_pr = torch.from_numpy(predicted_rel)
    torch_tr = torch.from_numpy(true_rel)
    corrections = torch_tr @ torch.linalg.inv(torch_pr)

    torch.save(torch_pr, f"processed/{seq}_predicted_rel.pt")
    torch.save(torch_tr, f"processed/{seq}_true_rel.pt")
    torch.save(corrections, f"processed/{seq}_corrections.pt")
