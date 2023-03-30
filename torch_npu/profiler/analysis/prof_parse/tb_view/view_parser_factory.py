from prof_common_func.constant import Constant
from prof_config.view_parser_config import ViewParserConfig
from prof_parse.origin_file_parse.cann_file_parser import CANNFileParser


class ViewParserFactory:

    @classmethod
    def create_view_parser_and_run(cls, profiler_path: str):
        for parser in ViewParserConfig.CONFIG_DICT.get(Constant.PYTORCH):
            CANNFileParser(profiler_path).export_cann_profiling()
            parser(profiler_path).generate_view()
