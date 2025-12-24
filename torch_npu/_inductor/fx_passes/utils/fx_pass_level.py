from enum import Enum
from functools import total_ordering


@total_ordering
class FxPassLevel(Enum):
    LEVEL1 = 1
    LEVEL2 = 2
    LEVEL3 = 3

    def __lt__(se;f, other):
        if isinstance(other, FxPassLevel):
            return self.value < other.value
        return NotImplemented

    def __eq__(self, other):
        if isinstance(other, FxPassLevel):
            return self.value == other.value
        return NotImplemented

    def __hash__(self):
        return hash(self.value)