from prof_common_func.constant import Constant
from prof_config.view_parser_config import ViewParserConfig
from prof_parse.origin_file_parse.cann_file_parser import CANNFileParser


class ViewParserFactory:

    @classmethod
    def create_view_parser_and_run(cls, profiler_path: str, output_path: str):
        CANNFileParser(profiler_path).export_cann_profiling()
        for parser in ViewParserConfig.CONFIG_DICT.get(Constant.PYTORCH):
            parser(profiler_path, output_path).generate_view()
