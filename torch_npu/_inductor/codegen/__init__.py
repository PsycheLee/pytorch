#!/usr/bin/env python
# -*- coding: utf-8 -*-
#  Copyright (c) Huawei Technologies Co., Ltd. 2024-2024. All rights reserved.


from torch._inductor import sizevars
from torch._inductor.loop_body import CaptureIndexing
from torch_npu._inductor.codegen._sizevars import simplify
from torch_npu._inductor.codegen.ir import (patch_loopbody,
                                            loop_body_block_index_select, simplify_indexing_index_select,
                                            loop_body_block_gather_template,
                                            simplify_indexing_gather_template, loop_body_block_indexput_template,
                                            simplify_indexing_indexput_template,
                                            loop_body_block_scatter_template,
                                            simplify_indexing_scatter_template,
                                            simplify_indexing_cat_store, loop_body_block_cat_store)


def patch_sizevars():
    # util, both support linear and nolinear kernel
    sizevars.SizeVarAllocator.simplify = simplify
    # simt custom template index capture
    setattr(CaptureIndexing, 'index_select', loop_body_block_index_select)
    setattr(sizevars.SimplifyIndexing, 'index_select', simplify_indexing_index_select)
    setattr(CaptureIndexing, 'gather_template', loop_body_block_gather_template)
    setattr(sizevars.SimplifyIndexing, 'gather_template', simplify_indexing_gather_template)
    setattr(CaptureIndexing, 'indexput_template', loop_body_block_indexput_template)
    setattr(sizevars.SimplifyIndexing, 'indexput_template', simplify_indexing_indexput_template)
    setattr(CaptureIndexing, 'scatter_template', loop_body_block_scatter_template)
    setattr(sizevars.SimplifyIndexing, 'scatter_template', simplify_indexing_scatter_template)
    # tail cat index capture
    setattr(CaptureIndexing, 'cat_store', loop_body_block_cat_store)
    setattr(sizevars.SimplifyIndexing, 'cat_store', simplify_indexing_cat_store)

patch_loopbody()
patch_sizevars()