class GeMemoryRecordBean:
    HEADERS = ["Component", "Timestamp(us)", "Total Allocated(MB)", "Total Reserved(MB)", "Device Type"]

    def __init__(self, data: list):
        self._data = data

    @property
    def row(self) -> list:
        row = []
        for field_name in self.HEADERS:
            row.append(self._data.get(field_name, ""))
        return row

    @property
    def time_us(self) -> float:
        return float(self._data.get("Timestamp(us)"))

    @property
    def total_allocated(self) -> float:
        return float(self._data.get("Total Allocated(MB)", 0))

    @property
    def total_reserved(self) -> float:
        return float(self._data.get("Total Reserved(MB)", 0))

    @property
    def device_tag(self) -> float:
        return self._data.get("Device Type", "")
