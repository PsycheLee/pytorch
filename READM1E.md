
需求描述:
1、需求背景：

A5代际硬件上新增了集合通信硬件加速单元ccu，减少HBM带宽占用，消除冗余拷贝。

CCU有两种使用模式：

CCU MS模式：通信时使用CCU片上缓存作为中转，用于节省HBM读写带宽；
CCU调度模式：把CCU作为调度器，向UB引擎调度任务；这种模式下不使用CCU的片上MS，直接在两个Rank间进行HBM到HBM的数据传输。

两个模式均存在资源限制，CCU_MS由于片上缓存较小（4K）为了打满带宽需要占用较多的Loop资源，因此该模式只支持一个通信域；CCU_SCHED模式资源瓶颈在CCU channel数（128）

在默认情况下，使用CCU_SCHED模式，在初始化通信域时可以配置默认的通信域展开模式，如果配置的模式因资源限制无法使用，或者算法不支持ccu，会自动回退，回退路径为：CCU_MS->CCU_SCHED->AICPU

2、需求价值：性能、易用性

3、交付质量目标（商用，受限商用，POC，预埋）：商用

4、需求详细：

支持通过pg_options配置hccl通信域参数hccl_op_expansion_mode。

PT版本：2.6+在研分支

        交付时间：1230

        新增API/环境变量列表：pg_options中已有字段hccl_op_expansion_mode，新增ccu对应的枚举值（0:默认值  1:host(host_ts)  2:aicpu(aicpu_ts)  3:aiv 4:aiv_only 5:ccu_ms 6:ccu_sched 7:aicpu(aicpu_ub/roce)）

硬件型号（Host+Device）:A5

性能目标(可选)：无

精度目标(可选)：不同展开模式精度达标

5、需求验收标准：

hccl plog info日志中看到展开模式配置信息