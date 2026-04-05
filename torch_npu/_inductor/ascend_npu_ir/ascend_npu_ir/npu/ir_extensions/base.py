from typing import Optional
import torch
from torch._inductor import ir

class TracedGraphMixin:
    """为IR节点添加traced_graph支持的Mixin基类"""

    def __init__(self, *args, **kwargs):
        self._traced_graph = kwargs.pop('traced_graph', None)
        self._node_name = kwargs.pop('node_name', None)
        super().__init__(*args, **kwargs)

    @property
    def traced_graph(self):
        return self._traced_graph

    @traced_graph.setter
    def traced_graph(self, value):
        self._traced_graph = value

    @property
    def node_name(self):
        return self._node_name

    @node_name.setter
    def node_name(self, value):
        self._node_name = value

    def get_traced_graph(self):
        return self._traced_graph

    def get_name(self):
        return self._node_name or getattr(self, 'name', None)
