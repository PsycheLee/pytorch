class Singleton(object):
    def __init__(self, cls):
        self._cls = cls
        self._instance = {}

    def __call__(self, profiler_path: str):
        if self._cls not in self._instance:
            self._instance[self._cls] = self._cls(profiler_path)
        return self._instance[self._cls]
