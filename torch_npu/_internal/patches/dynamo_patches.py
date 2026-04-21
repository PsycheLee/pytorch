def apply_dynamo_post_init_patches():
    import torch_npu.dynamo as dynamo
    dynamo.patch_trace_rules()
