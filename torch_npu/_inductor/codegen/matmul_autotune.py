import math
from torch._inductor.runtime.triton_heuristics import Config


class MatmulAutotune:
    def __init__(self, M, N, K, dtype):
        '''
        :param M: A矩阵的第一维
        :param N: B矩阵的第二维
        :param K: A矩阵的第二维
        :param dtype: torch tensor数据类型
        '''
        self.M = M
        self.N = N
        self.K = K
        self.dtype = dtype
        self.L1Size = 512 * 1024
        self.L0CSize = 128 * 1024


    def get_configs(self, configs):
        def max_power(n):
            if n <= 0:
                return 0
            power = math.floor(math.log2(n))
            return 2 ** power

        if self.M >= 64 and self.N >= 64:
            BLOCK_M_start = min(self.M, 256)
            BLOCK_M_start = max_power(BLOCK_M_start)

            for i in [1, 2, 4]:
                BLOCK_M = BLOCK_M_start // i
                if BLOCK_M < 8:
                    break
                BLOCK_N_start = self.L0CSize // 4 // BLOCK_M_start
                for j in [1, 2, 4]:
                    BLOCK_N = BLOCK_N_start // j
                    if BLOCK_N < 8:
                        break
                    BLOCK_K_start = math.floor(self.L1Size / (BLOCK_M * BLOCK_N * self.dtype.itemsize))
                    BLOCK_K_start = min(BLOCK_K_start, self.K)
                    for k in [1, 2]:
                        BLOCK_K = BLOCK_K_start // k
                        if BLOCK_K < 1:
                            break
                        configs.append(Config({'BLOCK_M':BLOCK_M, 'BLOCK_N': BLOCK_N, 'BLOCK_K': BLOCK_K}))
        else:
            min_mn = min(self.M, self.N)
            max_mn = max(self.M, self.N)

            # 1) 最小轴不切分
            BLOCK_min_mn = min_mn
            BLOCK_max_mn_start = self.L0CSize // 4 // BLOCK_min_mn
            BLOCK_max_mn_start = min(BLOCK_max_mn_start, max_mn)
            BLOCK_max_mn_start = max_power(BLOCK_max_mn_start)
            for i in [1, 2, 4]:
                BLOCK_max_mn = BLOCK_max_mn_start // i
                if BLOCK_max_mn < 8:
                    break

                BLOCK_K_start = math.floor(self.L1Size / (BLOCK_min_mn * BLOCK_max_mn * self.dtype.itemsize))
                BLOCK_K_start = min(BLOCK_K_start, self.K)
                for k in [1, 2]:
                    BLOCK_K = BLOCK_K_start // k
                    if BLOCK_K < 1:
                        break
                    if self.M < self.N:
                        configs.append(Config({'BLOCK_M':BLOCK_min_mn, 'BLOCK_N': BLOCK_max_mn, 'BLOCK_K': BLOCK_K}))
                    else:
                        configs.append(Config({'BLOCK_M':BLOCK_max_mn, 'BLOCK_N': BLOCK_min_mn, 'BLOCK_K': BLOCK_K}))

            # 2) 最小轴切分: 32 16 8
            BLOCK_min_mn_start = max_power(min_mn)
            for i in [1, 2, 4]:
                BLOCK_min_mn = BLOCK_min_mn_start // i
                if BLOCK_min_mn < 8:
                    break
                BLOCK_max_mn_start = self.L0CSize // 4 // BLOCK_min_mn
                for j in [1, 2, 4]:
                    BLOCK_max_mn = BLOCK_max_mn_start // j
                    BLOCK_max_mn = min(BLOCK_max_mn, max_mn)
                    BLOCK_max_mn = max_power(BLOCK_max_mn)
                    if BLOCK_max_mn < 8:
                        break
                    BLOCK_K_start = self.L1Size // (BLOCK_min_mn * BLOCK_max_mn * self.dtype.itemsize)
                    BLOCK_K_start = min(BLOCK_K_start, self.K)
                    for k in [1, 2]:
                        BLOCK_K = BLOCK_K_start // k
                        if BLOCK_K < 1:
                            break
                        if self.M < self.N:
                            configs.append(Config({'BLOCK_M':BLOCK_min_mn, 'BLOCK_N': BLOCK_max_mn, 'BLOCK_K': BLOCK_K}))
                        else:
                            configs.append(Config({'BLOCK_M':BLOCK_max_mn, 'BLOCK_N': BLOCK_min_mn, 'BLOCK_K': BLOCK_K}))
