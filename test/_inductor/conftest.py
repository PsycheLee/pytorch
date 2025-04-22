import pytest
import os
import torch_npu._inductor
import getpass


def pytest_addoption(parser):
    parser.addoption("--npu_indexing", action='store', default='False',
                     help='whether enable npu indexing or not,default is True', choices=['True', 'False'])


@pytest.fixture(scope="session")
def clear_cache():
    # os.system('rm -rf /tmp/torchinductor_' + getpass.getuser() + '/*')
    # os.system('rm -rf ~/.triton/dump')
    # os.system('rm -rf ~/.triton/cache')
    return


@pytest.fixture(scope="session", autouse=True)
def set_npu_indexing(pytestconfig):
    torch_npu._inductor.config.enable_npu_indexing = eval(pytestconfig.getoption("--npu_indexing"))
