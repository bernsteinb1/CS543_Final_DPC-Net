import torch
from lie_algebra import *

def equation_1(true_motion, estimated_motion):
    """Implementation of equation 1, which computes a correction given a true transformation and a predicted one

    Args:
        true_motion (_type_): Nx4x4 tensor with the actual ground truth transformations
        estimated_motion (_type_): Nx4x4 tensor with the predicted motion from the odometry

    Returns:
        _type_: Nx4x4 tensor with correction transformations in SE(3) matrices
    """
    inv_estimate = torch.linalg.inv(estimated_motion)
    correction = true_motion @ inv_estimate
    return correction

def equation_3(xi, T_star):
    """Implementation of equation 3, which computes a g, which is used by the loss function

    Args:
        xi (_type_): Nx6 tensor with predictions made by the neural network
        T_star (_type_): Nx4x4 tensor with the expected output

    Returns:
        _type_: Nx6 tensor of correction represented in R^6
    """
    exponential_output = se3_exp(xi)  # turns Nx6 into Nx4x4
    inv_transformation = torch.linalg.inv(T_star)
    residual = exponential_output @ inv_transformation    
    return se3_log(residual)

def equation_5(T_star):
    """Computes covariance over the six dimensions in the lie algebra

    Args:
        T_star (_type_): a tensor of corrections based on the training set

    Returns:
        _type_: A 6x6 matrix representing the covariance
    """
    # ChatGPT helped refine initial incorrect implementation
    N = T_star.shape[0]
    xi_tensor = se3_log(T_star)
    xi_mean = xi_tensor.mean(dim = 0)
    difference = xi_tensor - xi_mean
    return (1 / (N-1)) * (difference.T @ difference)


        
        

