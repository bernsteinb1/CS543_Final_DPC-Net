import torch
import lie_algebra

def equation_1(true_motion, estimated_motion):
    inv_estimate = torch.linalg.inv(estimated_motion)
    transformation = true_motion @ inv_estimate
    return transformation

def equation_3(cnn_output, T_star):
    exponential_output = lie_algebra.se3_exp(lie_algebra.se3_wedge(cnn_output))
    inv_transformation = torch.linalg.inv(T_star)
    matrix_product = exponential_output @ inv_transformation
    log_output = lie_algebra.se3_log(matrix_product)    
    return lie_algebra.se3_vee(log_output)

def equation_5(T_star):
    # ChatGPT helped refine initial incorrect implementation
    N = T_star.shape[0]
    epsilon_tensor = lie_algebra.se3_vee(lie_algebra.se3_log(T_star))
    epsilon_mean = epsilon_tensor.mean(dim = 0)
    difference = epsilon_tensor - epsilon_mean
    return (1 / (N-1)) * (difference.T @ difference)


        
        

