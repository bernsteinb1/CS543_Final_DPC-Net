import torch
import torch.nn as nn
from equations import pose_correction_error as g
from lie_algebra import se3_log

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
            float: loss across the batch, averaged for each xi and transformation. Positive means we are hurting, negative means we are helping
        """
        g_xi = g(xi, target_T)

        xi_target = se3_log(target_T)  # these are the target transformations in Lie Algebra

        inv_covariance = torch.linalg.inv(covariance)
        
        loss = (1 / 2 * g_xi.reshape(-1, 1, 6) @ inv_covariance @ g_xi.reshape(-1, 6, 1))
        baseline = 1 / 2 * xi_target.reshape(-1, 1, 6) @ inv_covariance @ xi_target.reshape(-1, 6, 1)  # this is what the loss would be if we just always spat out the identity matrix

        res = loss - baseline  # this has positive values if we would be better off performing no corrections at all. Negative values means we are doing something constructive
        
        return torch.mean(res) # return the average loss across the entire batch.