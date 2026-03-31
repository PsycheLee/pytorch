# Meta GR
1. Retrieval:利用HSTU生成的item特征embedding，进行KNN召回。
2. Ranking：
    + 输入由两部分组成：用户的交互历史item特征（Promt） + Retrieval的item
    + 多任务学习：预测收藏、点赞、观看等商业指标

## HSTU
+ 不使用普通attention是为了解决词表过大的问题：推荐场景（Billion级别词表），普通大模型场景（100k词表级别）
+ m-falcon：对于Retrieval候选的item，item之间无交互关系，使用用户的交互历史item特征+某一item的特征即可预测该item的相关指标
+ 删除ffn层，通过silu激活减少计算


3个问题
+ 特征杂：只用user feature和item feature
+ 字典大：对user 和 item 做tokenize
+ 计算大：删除ffn、m-falcon
# Meituan GR

# Onerec

# HLLM



+ [MTGR：美团外卖生成式推荐Scaling Law落地实践](https://mp.weixin.qq.com/s/JiDOqD-ThU0Upp6xnNg3Nw)