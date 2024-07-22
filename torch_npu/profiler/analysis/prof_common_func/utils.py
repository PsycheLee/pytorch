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

    def convert_value(value):
        # Check for None value first
        if value is None:
            return value
        # Check for boolean values
        if value.lower() == 'true':
            return True
        elif value.lower() == 'false':
            return False
        # Check for integer values
        try:
            return int(value)
        except ValueError:
            return False
        # Return the original value if it's neither boolean nor integer
        return value

    collected_env_vars = {var: convert_value(os.environ.get(var)) for var in env_vars}
    return {"ENV_VARIABLES": collected_env_vars}
