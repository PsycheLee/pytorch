class OpSummaryBean:
    SHOW_HEADERS = ["Op Name", "OP Type", "Task Type", "Task Start Time", "Task Duration(us)", "Task Wait Time(us)",
                    "Block Dim", "Input Shapes", "Input Data Types", "Input Formats", "Output Shapes",
                    "Output Data Types", "Output Formats"]
    TASK_START_TIME = "Task Start Time"

    def __init__(self, data: list):
        self._data = data

    @property
    def row(self) -> list:
        row = []
        for field_name in self.SHOW_HEADERS:
            if field_name == self.TASK_START_TIME:
                row.append(float(self._data.get(field_name, 0)) / 1000)
            else:
                row.append(self._data.get(field_name, ""))
        return row

    @property
    def ts(self) -> float:
        return float(self._data.get(self.TASK_START_TIME, 0)) / 1000
