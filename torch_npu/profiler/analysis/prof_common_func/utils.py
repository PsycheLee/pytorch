import os


def collect_env_vars():
    """
    Collect specified environment variables and return them as a dictionary.

    Returns:
        dict: A dictionary with key 'env_vars' and value as a dictionary of environment variables.
    """
    env_vars = [
        "ASCEND_GLOBAL_LOG_LEVEL",
        "HCCL_RDMA_TC",
        "HCCL_RDMA_SL",
        "ACLNN_CACHE_LIMIT",
        "HOST_CACHE_CAPACITY",
        "ASCEND_ENHANCE_ENABLE",
        "PYTORCH_NPU_ALLOC_CONF"
    ]

    collected_env_vars = {var: os.environ.get(var) for var in env_vars}
    return {"env_vars": collected_env_vars}
