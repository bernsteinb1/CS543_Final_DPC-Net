import torch
import torch.nn as nn
from equations import equation_3 as g

class SE3Loss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, pred, corr):
        # TODO work on adding covariance term
        return 1 / 2 * g(pred, corr).T @ g(pred, corr)