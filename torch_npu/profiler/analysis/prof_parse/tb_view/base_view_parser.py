from abc import ABCMeta, abstractmethod


class BaseViewParser(metaclass=ABCMeta):
    """
    interface for viewer
    """
    def __init__(self, profiler_path: str, output_path: str):
        self._profiler_path = profiler_path
        self._output_path = output_path

    @abstractmethod
    def generate_view(self: any) -> None:
        """
        summarize data to generate json or csv files
        Returns: None
        """
