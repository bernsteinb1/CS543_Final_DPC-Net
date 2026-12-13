import os

import numpy as np
import numpy.linalg
import torch

os.makedirs("processed", exist_ok=True)

for seq in [f"{i:02d}" for i in range(11)]:
    predicted_sequence = np.loadtxt(f"sequences/{seq}_predicted.txt").reshape(-1, 4, 4)
    # basically start at the second position and "subtract" the first one, gets the transformation between the two
    predicted_transforms = np.linalg.inv(predicted_sequence[:-1]) @ predicted_sequence[1:]  # we want T_i, i+ delta p. 
    predicted_rel = np.concat((predicted_sequence[0:1], predicted_transforms))  # the first transform is the relative position from (0,0), so we take it in-place

    # ground truth has the identity for the start pose, so we don't need to worry about handling the first transform in a special way.
    true_sequence = np.loadtxt(f"sequences/{seq}_truth.txt").reshape(-1, 3, 4)
    true_sequence = np.concat((true_sequence, np.array([[[0, 0, 0, 1]]] * true_sequence.shape[0])), axis=1)
    true_rel = np.linalg.inv(true_sequence[:-1]) @ true_sequence[1:]

    print(predicted_rel.shape, true_rel.shape)

    torch_pr = torch.from_numpy(predicted_rel)
    torch_tr = torch.from_numpy(true_rel)
    corrections = torch_tr @ torch.linalg.inv(torch_pr)

    torch.save(torch_pr, f"processed/{seq}_predicted_rel.pt")
    torch.save(torch_tr, f"processed/{seq}_true_rel.pt")
    torch.save(corrections, f"processed/{seq}_corrections.pt")
