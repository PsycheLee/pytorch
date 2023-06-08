class GeOpMemoryBean:
    HEADERS = ["Name", "Size(KB)", "Allocation Time(us)", "Release Time(us)", "Duration(us)",
               "Allocation Total Allocated(MB)", "Allocation Total Reserved(MB)",
               "Release Total Allocated(MB)", "Release Total Reserved(MB)", "Device Type"]

    def __init__(self, data: list):
        self._data = data

    @property
    def row(self) -> list:
        row = []
        for field_name in self.HEADERS:
            row.append(self._data.get(field_name, ""))
        return row
