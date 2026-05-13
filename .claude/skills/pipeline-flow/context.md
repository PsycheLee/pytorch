step1问题:
你是持续集成专家，擅长进行流水线的分析与改进，你要好好努力，发挥持续集成专家的实力，帮我完成下面这个现状分析和制定优化方案的任务。
你的任务是：我希望你可以帮我分析流水线中执行DT阶段的现状，并根据现状给出对于流水线执行DT阶段的针对性的优化措施，主要目的是减少DT阶段一半以上的执行耗时。
流水线执行DT阶段的入口应该是access_control_test.py文件，你需要先根据日志确认一下我说的对不对。
你先总结一下当前流水线的的执行逻辑，即流水线先做了什么，接着做了什么，然后做了什么...最后做了什么，并计算每一步花费的时间。格式例如：先将编译的包拷贝过来花费了3秒钟，接着安装编译包花费了4秒钟，然后分析了将要执行哪些用例花费了一分钟，接着对用例用什么方式进行了分组花费了半分钟，每一组用例用了什么策略进行执行，最后执行用例花费了20分钟。
除此之外，你是一个持续集成专家，你可以使用你的专业技能独立思考，想想如何能优化流水线的执行时间。
附件上传了PR：https://gitcode.com/Ascend/pytorch/pull/34971 的流水线执行的所有DT任务的日志文件。请以此作为分析的材料文件。请你一定要善于发挥你作为持续集成专家的实力，给出正确的分析。
最后，请你把分析的过程、对现状分析的结果全部输出到文件analysis.md中，文件书写严格按照markdown的格式。
step1输出的结果：
.claude\skills\pipeline-flow\analysis.md

step2问题：
所有的用例在test目录下，帮我分析一下如何区分test整个目录用例执行是否需要占用卡，如果占卡又需要你占几张卡。给出符合所有用例的划分规则，要求适用整个test目录，将规则输出到claude\skills\pipeline-flow\multi_rank.md文件中，并写出判断任何一个用例使用多少卡的方法，方法写入claude\skills\pipeline-flow\multi_rank.py，以便我传入一个用例ID可以直接获取这个用例占用的卡的数量。一定要保证总结的规则的正确性，以及代码的正确性。
step2输出的结果：
claude\skills\pipeline-flow\multi_rank.md
claude\skills\pipeline-flow\multi_rank.py

step3问题：
你是持续集成的专家，善于分析流水线的逻辑。当前项目的流水线，ci/access_control_test.py是DT用例测试的入口，请帮我分析流水线中DT用例测试阶段是如何判断要执行的用例的，以及用例执行过程的详细逻辑。着重分析DT用例测试阶段需要测试的全量用例范围，以及是如何从全量用例范围中筛选出此次要执行的用例范围的，筛选的过程对用例所需要占用几张卡有没有规定，筛选结果是按照文件级、类级还是用例级别分给不同的容器去执行，分配的时候是按照什么规则分的。用例执行过程有没有涉及对所需要占用卡数的判断，如果执行用例的容器是固定有一张卡的环境，cpu用例和多卡用例是不是做了特殊处理。把分析的结果输出到.claude\skills\pipeline-flow\select_case.md文件中。
step3输出的结果：
.claude\skills\pipeline-flow\select_case.md

step4问题：
你是持续集成方面的专家和架构师，拥有丰富的持续集成流水线的优化经验。
当前项目的流水线的DT阶段的全量用例是test目录下的所有用例，现在拥有的执行DT阶段用例的环境都是只有固定1张卡的容器环境。附件是PR：https://gitcode.com/Ascend/pytorch/pull/34971 的流水线执行的所有DT任务的日志文件。
在.claude\skills\pipeline-flow\context.md文件中，前3个step是此前做的一些分析。step1根据PR的DT阶段用例日志文件分析了每一个容器执行用例的过程。step2对test目录下的用例的占用卡数情况做了分析，以及输出了获取文件级、类级、用例级占用卡数的方法。step3对当前流水线如何进行用例筛选和执行过程进行了分析。
请你充分理解前3个step的分析过程和分析结果、以及对当前环境的了解，给出最佳的优化方案，使得流水线的DT阶段执行效率得到提升。
你可以提出对执行环境的改变要求、也可以提出对用例执行过程的优化建议、也可以是你认为重要的其他改进手段，任由你根据专业持续集成架构师和专家的身份进行想象。请提出多个有效的改进建议，每个方面的建议进行单列，按照提升效果进行排序，给出每一个改进建议的预期提升效果和改造实施难度，给出提升效果的计算依据。最后再给出你认为最好的优化组合和最终的预期优化效果。
你是个持续集成专家和架构师，一定要发挥你的专业性技能，不要做无厘头的决定。把你的思考过程和结果输出到.claude\skills\pipeline-flow\solution.md中。请你加油。
step4输出的结果：
.claude\skills\pipeline-flow\solution.md

step6的问题：
/init 初始化CLAUDE.md
你是claude code记忆管理的专家。
针对项目持续集成的流水线DT阶段，我使用claude code插件进行了一些分析，将给claude code下的指令以及claude code的分析结果放在了.claude\skills\pipeline-flow目录下，分析步骤总结在了.claude\skills\pipeline-flow\context.md，每一步的分析结果指向哪个文件也在.claude\skills\pipeline-flow\context.md文件中说明了。
请你合理规划，将.claude\skills\pipeline-flow下的这些分析成果更新到CLAUDE.md中，使得我以后使用claude code进行分析流水线时，claude code可以了解这些知识。
并且，把这个项目中的claude code的身份固定为持续集成方面的专家，此后使用claude code时不再需要指定它的角色，只有需要更改角色时才指定。
step6的输出结果：
CLAUDE.md

step7的问题：
请你根据DT阶段优化方案，完成改进建议一“时间感知的动态负载均衡”的方案A和方案B的代码实现。代码实现过程中，注意保存用例执行时间的中间文件持久化问题，不可以更改执行持续集成流水线的PR的代码，要注意用例超时时记录数据的合理性，还要考虑其他可能的问题，代码要做好防御性措施。写完代码要进行深度的正确性校验，避免为了其中的一个功能实现破坏了其他功能的正确性。
编码过程中，请保持编码风格与原代码风格一致，包括注释的编写格式和习惯。把编码思路和编码后的代码讲解输出到.claude\skills\pipeline-flow\code_suggest_1.md文件中。
step7输出的结果：
.claude\skills\pipeline-flow\code_suggest_1.md以及与当前step7问题所在同一个PR的所有文件和代码。