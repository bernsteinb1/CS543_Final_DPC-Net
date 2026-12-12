import torch
from lie_algebra import *

def compute_correction(true_motion, estimated_motion):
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

def pose_correction_error(cnn_output, T_star):
    """Implementation of equation 3, which computes a g, which is used by the loss function

    # EQUATION 3
    Args:
        cnn_output (_type_): Nx6 tensor with predictions made by the neural network
        T_star (_type_): Nx4x4 tensor with the expected output

    Returns:
        _type_: Nx6 tensor of correction represented in R^6
    """
    exponential_output = se3_exp(cnn_output)  # turns Nx6 into Nx4x4
    inv_transformation = torch.linalg.inv(T_star)
    residual = exponential_output @ inv_transformation    
    return se3_log(residual) # turns Nx4x4 back into Nx6

def compute_covariance(T_star):
    """Implementation of equation 5. Computes covariance over the six dimensions in the lie algebra

    Args:
        T_star (_type_): a tensor of corrections based on the training set

    Returns:
        _type_: A 6x6 matrix representing the covariance
    """
    # ChatGPT helped refine initial incorrect implementation

    N = T_star.shape[0]
    xi_tensor, xi_mean = lie_algebra_coordinate_finder(T_star)
    difference = xi_tensor - xi_mean
    return (1 / (N-1)) * (difference.T @ difference)


def loss_pose_correction(error, covariance):
    """Implementation of equation 2 from the paper. Calculates a loss for the network output

    Args:
        error (_type_): Nx6 tensor containing error results from pose_correction_error
        covariance (_type_): 6x6 tensor for the covariance across the training dataset.

    Returns:
        _type_: float containing average loss across the training set
    """
    inv_covariance = torch.linalg.inv(covariance)
    loss = 0.5 * ((error @ inv_covariance) * error).sum(dim = 1)
    return loss.mean()


def estimator_correction(cnn_output, estimated_motion):
    """Implementation of equation 4 from the paper. Applies the corrections to the transformations

    Args:
        cnn_output (_type_): Nx6 tensor with CNN outputs
        estimated_motion (_type_): Nx4x4 tensor with transformation matrices

    Returns:
        _type_: Nx4x4 tensor of corrected transformations
    """
    return se3_exp(cnn_output) @ estimated_motion


def lie_algebra_coordinate_finder(T_star):
    """Implementation of equation 6 from the paper

    Args:
        T_star (_type_): Nx4x4 tensor of target transformations using SE3 matrices

    Returns:
        _type_: tuple with (Nx6 tensor, float) for the individual targets and mean
    """
    xi_tensor = se3_log(T_star)
    xi_mean = xi_tensor.mean(dim = 0)
    return xi_tensor, xi_mean



# _______________________________________________________
# I think pytorch autograd may be able to do these for us.

def gradient_of_error(xi_tensor):
    # EQUATION 10
    return se3_l_jacobian_inv(-1 * xi_tensor)


def gradient_of_pose_correction_error(pose_correction_error, xi):
    # EQUATION 14
    return se3_l_jacobian_inv(pose_correction_error) @ se3_l_jacobian(xi)

def loss_pose_correction_so3(error, covariance):
    # EQUATION 17
    inv_covariance = torch.linalg.inv(covariance)
    loss = 0.5 * ((error @ inv_covariance) * error).sum(dim = 1)
    return loss.mean()

def pose_correction_error_so3(cnn_output, T_star):
    # EQUATION 18
    exponential_output = se3_exp(cnn_output)
    inv_transformation = torch.linalg.inv(T_star)
    matrix_product = exponential_output @ inv_transformation
    log_output = se3_log(matrix_product)    
    return log_output

def gradient_of_error(xi_tensor):
    # EQUATION 10
    return se3_l_jacobian_inv(-1 * xi_tensor)
