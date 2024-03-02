FILTER_COL_LIST = ["Device_id"]


class CommonBean:
    def __init__(self, data: dict):
        for col in FILTER_COL_LIST:
            if col in data:
                data.pop(col)
        self._data = data
