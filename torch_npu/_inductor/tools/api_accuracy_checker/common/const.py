accumulative_error_eb_threshold = {
    'torch.float16': 2 ** -20,
    'torch.bfloat16': 2 ** -7,
    'torch.float32': 2 ** -14,
    'default': 2 ** -14
}

ulp_err_threshold = {
    'torch.float32': {
        'mean_ulp_error': 64,
        'ulp_err_proportion': 0.05
    },
    'torch.float16': {
        'ulp_err_proportion': 0.001
    }
}
