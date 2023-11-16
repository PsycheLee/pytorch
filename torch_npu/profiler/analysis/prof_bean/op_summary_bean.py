from decimal import Decimal
from ..prof_common_func.csv_headers import CsvHeaders


class OpSummaryBean:
    headers = []

    def __init__(self, data: list):
        self._data = data

    @property
    def row(self) -> list:
        row = []
        read_headers = OpSummaryBean.headers if OpSummaryBean.headers else self._data.keys()
        for field_name in read_headers:
            row.append(self._data.get(field_name, ""))
        return row

    @property
    def ts(self) -> Decimal:
        task_start_time = self._data.get(CsvHeaders.TASK_START_TIME, 0)
        task_start_time_dcm = Decimal(str(task_start_time))
        return task_start_time_dcm

    @property
    def all_headers(self) -> list:
        return list(self._data.keys())
