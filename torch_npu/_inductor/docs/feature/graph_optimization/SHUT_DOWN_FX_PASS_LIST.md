# SHUT_DOWN_FX_PASS_LIST

## 功能描述
SHUT_DOWN_FX_PASS_LIST=xxx,yyy
1. 环境变量默认为""， 即所有pass都生效。
2. 如果设定了xxx,yyy，则表示关闭xxx和yyy pass (只要某个pass生效，日志会打印"[inductor_fx_pass] xxx works"； 通过关闭某几个pass，可以用来精确控制，排查问题)。
3. 如果设定为all，则表示关闭所有pass。

## 配置示例
开启所有pass
```
export SHUT_DOWN_FX_PASS_LIST=""
```
关闭所有pass
```
export SHUT_DOWN_FX_PASS_LIST=all
```
关闭指定pass: dtype_optimal_pass
```
export SHUT_DOWN_FX_PASS_LIST=dtype_optimal_pass
```

## 使用约束
环境变量默认为空(SHUT_DOWN_FX_PASS_LIST="")，图优化特性默认开启，当前仅适用于模型推理过程。

## 支持的型号
-   <term>Atlas A5 系列产品</term>
