from collections.abc import Sequence
from typing import Optional
import pickle


from tools.flight_recorder.components.builder import build_db
from tools.flight_recorder.components.config_manager import JobConfig
from tools.flight_recorder.components.loader import read_dir
from tools.flight_recorder.components.types import types
from tools.flight_recorder.components.utils import extract_hccl_info, analyze_pg_groups


def main(args: Optional[Sequence[str]] = None) -> None:
    config = JobConfig()
    args = config.parse_args(args)
    assert args.trace_dir, "Trace directory trace_dir is required"
    details, version = read_dir(args)

    # Extract HCCL information
    hccl_dict = extract_hccl_info(details)

    # Analyzing HCCL data
    analyze_pg_groups(hccl_dict)

    db = build_db(details, args, version)
    if args.output:
        with open(args.output, "wb") as f:
            pickle.dump((types, db), f)


if __name__ == "__main__":
    main()