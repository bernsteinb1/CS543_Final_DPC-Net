import torch
import torch.nn as nn
from equations import pose_correction_error as g

class SE3Loss(nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, xi, target_T, covariance):
        """Forward pass through loss function. Takes xi, which is network output, target transformations, and covariance.

        Args:
            xi (_type_): Nx6 tensor containing network output in Lie Algebra system
            target_T (_type_): Nx4x4 tensor of transformation matrices.
            covariance (_type_): 6x6 tensor representing the covariance of the training set--does not change over execution

        Returns:
            float: loss across the batch, averaged for each xi and transformation
        """
        g_xi = g(xi, target_T)
        
        loss = (1 / 2 * g_xi.reshape(-1, 1, 6) @ torch.linalg.inv(covariance) @ g_xi.reshape(-1, 6, 1))
        
        return torch.mean(loss) # return the average loss across the entire batch.