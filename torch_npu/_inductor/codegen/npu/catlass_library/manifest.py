from typing import List

from .gemm_operation import GemmOperation


class Manifest:

    #
    def __init__(self, args=None):
        self.operations = {}
        self.args = args
        self.operation_count = 0

    @staticmethod
    def _get_shape_key(shape_desc) -> str:
        if shape_desc is None or not isinstance(shape_desc, tuple):
            shape_desc = "default"
        else:
            shape_desc = "x".join(str(dim) for dim in shape_desc)

    def append(self, operation, shape_desc) -> None:
        """
        Inserts the operation.

        shape_desc -> []
        """
        self.operations.setdefault(self._get_shape_key(shape_desc), []).append(
            operation
        )
        self.operation_count += 1

    def get_ops(self, shape_desc) -> List[GemmOperation]:
        key = self._get_shape_key(shape_desc)
        if key in self.operations:
            return self.operations[key]
        else:
            return None


manifest = Manifest()
