class PrecisionCompareInput:
    def __init__(self, compare_row, dtype, compare_column):
        self.row_npu = compare_row
        self.dtype = dtype
        self.compare_column = compare_column
