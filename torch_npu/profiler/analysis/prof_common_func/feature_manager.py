from .constant import Constant
from .singleton import Singleton


class FeatureName:
    ATTR = "ATTR"


@Singleton
class FeatureManager:
    ALL = "all"
    PTA = "PTA"
    YES = "1"
    No = "0"

    def __init__(self) -> None:
        self.version = "2.0.1"
        self.fmkFeature = {}
        self.cannFeature = {}
        self.init_fmk_feature()

    def load_feature_info(self, feature_info: dict):
        self.cannFeature = feature_info

    def init_fmk_feature(self):
        self.fmkFeature.setdefault(FeatureName.ATTR, {Constant.FeatureVersion: "0"})

    def is_supported_feature(self, feature_name: str) -> bool:
        """
        if component, component_version is different, return false
        if pta version > cann version, check compatibility
        if pta version == cann version, return true
        if pta version < cann version, return false
        """
        feature = self.cannFeature.get(feature_name, {})
        component = feature.get(Constant.AffectedComponent, "")
        component_version = feature.get(Constant.AffectedComponentVersion, "")
        if component not in {self.ALL, self.PTA}:
            return False
        if component_version not in {self.ALL, self.version}:
            return False
        supported_version = self.fmkFeature.get(feature_name, "0")
        feature_version = feature.get(Constant.FeatureVersion, "0")
        if not supported_version.isdigit() or not feature_version.isdigit():
            return False
        if supported_version > feature_version:
            return feature.get(Constant.Compatibility, self.No) == self.YES
        elif supported_version < feature_version:
            return False
        return True

    def clear(self):
        self.cannFeature.clear()
