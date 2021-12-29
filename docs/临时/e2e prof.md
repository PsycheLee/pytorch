E2E prof 资料（初稿）

 

**1. E2E prof****工具介绍**

 在pytorch模型调优中，一般使用pytorch 的profiling工具分析模型性能瓶颈，然后有针对性的进行优化。但是pytorch的profiling工具仅能获取pytorch框架层面的性能数据，

无法获取算子在device（cuda等）上的执行耗时数据，因此pytorch引入了nvtx工具可以同时获取pytorch框架和device硬件上算子性能数据，可以更方便、端到端的分析模型/算子性能瓶颈。

对于NPU设备来讲，每个算子在pytorch框架进行下发后，需要经过ACL/GE/FE等一系列编译流程后才能在device上执行。pytorch的profiling工具仅能获取pytorch框架层面的耗时数据，而前面介绍的

cann prof工具仅能获取CANN（ACL/GE/FE）和device上的耗时数据，无法整体上分析模型的性能瓶颈。因此，E2E Prof是一个端到端的性能分析工具，将pytorch框架和CANN（ACL/FE/GE和device）

数据统一集成，实现端到端的分析模型/算子性能瓶颈。

**2.** **使用教程**

添加with 语句进行使能E2E prof功能，profiler_result_path表示prof结果保存路径，默认为当前路径，use_e2e_profiler表示是否开启E2E  Prof功能，默认为False（则仅开启CANN prof功能）。因NPU算子需要编译才能执行，为了保证数据的准确性，建议模型先运行10个step，在第10个step之后在进行e2e prof操作。

with torch.npu.profile(profiler_result_path="./results", use_e2e_profiler=True):

​     model_train()

**3.** **结果解析**

   E2E prof获得结果是原始数据，需要通过解析才能查看。以上述路径为例，会在profiler_result_path路径下创建文件夹用于保存原始数据。

![img](file:///C:/Users/PWX110~1/AppData/Local/Temp/msohtmlclip1/01/clip_image002.jpg)

  切换到该路径下（如上述的PROF_000001_20211209183006186_APCOHQPPQLPFMNGC，进入该目录）执行脚本，/usr/local/Ascend/ascend-toolkit/latest/toolkit/tools/profiler/bin/msprof --export=on --output=./， 其中output表示

 原始数据的路径。完成后，会在原始数据路径下有timeline目录。

![img](file:///C:/Users/PWX110~1/AppData/Local/Temp/msohtmlclip1/01/clip_image004.jpg)

Timeline路径下则是解析得到的性能数据，可以在chrome://tracing/中打开，示例如下：

![img](file:///C:/Users/PWX110~1/AppData/Local/Temp/msohtmlclip1/01/clip_image006.jpg)

目前分为四个层次（从上到下），第一层为pytorch框架的数据，第二面为ACL层面的数据，第三个层面为device的数据，第四个层面为AICPU的数据。后续还会增加更多层次的数据，如RTS/GE层面的数据。

**4.****高级用法**

目前E2E prof默认配置将所有层面数据全部获取，即上述的四个层面。获取数据本身就会影响性能，如果获取数据过多，可能会导致的性能数据不具有参考价值。因此，提供了可配置选项，用于精细化控制获取哪些层面的数据。

with torch.npu.profile(profiler_result_path="./results", use_e2e_profiler=True，config=torch.npu. profileConfig(ACL_PROF_ACL_API=True, ACL_PROF_TASK_TIME=True, ACL_PROF_AICORE_METRICS=True,ACL_PROF_AICPU=True, ACL_PROF_L2CACHE=True, ACL_PROF_HCCL_TRACE=True, ACL_PROF_TRAINING_TRACE=True, aiCoreMetricsType=0)):

 

·  ACL_PROF_ACL_API：表示采集AscendCL接口的性能数据，默认True

·  ACL_PROF_TASK_TIME：采集AI Core算子的执行时间，默认True

·  ACL_PROF_AICORE_METRICS：表示采集AI Core性能指标数据，aicore_metrics入参处配置的性能指标采集项才有效，默认为True

·  ACL_PROF_AICPU：0x0008，集AI CPU任务的开始、结束轨迹数据，默认为True 

·  ACL_PROF_L2CACHE：表示采集L2 Cache数据，默认True

·  ACL_PROF_HCCL_TRACE：表示采集HCCL数据，默认为True

·  ACL_PROF_TRAINING_TRACE：未知，待解释，默认为True

其中aiCoreMetricsType的取值和定义如下，默认为0：

​    ACL_AICORE_ARITHMETIC_UTILIZATION = 0,  //各种计算类指标占比统计，包括采集项mac_fp16_ratio、mac_int8_ratio、vec_fp32_ratio、vec_fp16_ratio、vec_int32_ratio、vec_misc_ratio

​    ACL_AICORE_PIPE_UTILIZATION = 1,        //计算单元和搬运单元耗时占比，包括采集项vec_ratio、mac_ratio、scalar_ratio、mte1_ratio、mte2_ratio、mte3_ratio、icache_miss_rate

​    ACL_AICORE_MEMORY_BANDWIDTH = 2,        //外部内存读写类指令占比，包括采集项ub_read_bw、ub_write_bw、l1_read_bw、l1_write_bw、l2_read_bw、l2_write_bw、main_mem_read_bw、main_mem_write_bw

​    ACL_AICORE_L0B_AND_WIDTH = 3,           //内部内存读写类指令占比，包括采集项scalar_ld_ratio、scalar_st_ratio、l0a_read_bw、l0a_write_bw、l0b_read_bw、l0b_write_bw、l0c_read_bw、l0c_write_bw

​    ACL_AICORE_RESOURCE_CONFLICT_RATIO = 4, //流水线队列类指令占比，包括采集项vec_bankgroup_cflt_ratio、vec_bank_cflt_ratio、vec_resc_cflt_ratio、mte1_iq_full_ratio、mte2_iq_full_ratio、mte3_iq_full_ratio、cube_iq_full_ratio、vec_iq_full_ratio、iq_full_ratio

​    ACL_AICORE_NONE = 0xFF 不采集