import os
import re

from torch_npu.profiler.analysis.prof_common_func.binary_decoder import BinaryDecoder
from torch_npu.profiler.analysis.prof_common_func.file_manager import FileManager
from torch_npu.profiler.analysis.prof_common_func.path_manager import PathManager
from torch_npu.profiler.analysis.prof_common_func.tlv_decoder import TLVDecoder
from torch_npu.profiler.analysis.prof_config.fwk_file_parser_config import FwkFileParserConfig


class FwkFileParser:
    def __init__(self, profiler_path: str):
        self._fwk_path = PathManager.get_fwk_path(profiler_path)
        self._file_list = {}
        self._file_dispatch()

    def get_file_data_by_tag(self: any, file_tag: int) -> list:
        file_list = self._file_list.get(file_tag, [])
        if not file_list:
            return []
        all_bytes = b''
        for file_path in file_list:
            all_bytes += FileManager.file_read_all(file_path, "rb")
        file_bean = FwkFileParserConfig.FILE_BEAN_MAP.get(file_tag, {}).get("bean")
        is_tlv = FwkFileParserConfig.FILE_BEAN_MAP.get(file_tag, {}).get("is_tlv")
        struct_size = FwkFileParserConfig.FILE_BEAN_MAP.get(file_tag, {}).get("struct_size")
        if is_tlv:
            return TLVDecoder.decode(all_bytes, file_bean, struct_size)
        else:
            return BinaryDecoder.decode(all_bytes, file_bean, struct_size)

    def _file_dispatch(self: any):
        for file_name in os.listdir(os.path.realpath(self._fwk_path)):
            file_path = os.path.join(self._fwk_path, file_name)
            if not os.path.isfile(file_path):
                continue
            for file_tag, pattern in FwkFileParserConfig.FILE_DISPATCH_MAP.items():
                if re.match(pattern, file_name):
                    self._file_list.setdefault(file_tag, []).append(file_path)
