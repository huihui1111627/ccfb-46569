# 🍄 MushroomCC — 野生菌识别模型的端侧部署编译器

菌子季里几十个县的采菌人在无信号山里用手机跑野生菌识别。不同手机芯片能力差异巨大：有的带神经网络加速器（NPU），有的只有普通处理器（CPU）；同一张算子计算图，在有的手机上飞快，在有的手机上闪退，还有的结果和服务器对不上。

MushroomCC 把一张**算子计算图**和一份**机型能力描述**编译成可部署的执行方案，并在网页上可视化每个算子放在哪、切成几段、段间搬了多少数据、预计耗时与内存峰值。

## 它解决的七个问题

| # | 问题 | 实现 |
|---|------|------|
| 1 | 每款芯片支持的算子/数据类型不同 | 部署前逐算子查能力表，能上加速器就上，不支持就退回 CPU（`compiler.CheckEligibility`） |
| 2 | 切分要减少来回搬数据 | beam 搜索把跨处理器边界的搬运时间计入成本，连续算子尽量同处执行（`compiler.BeamSearch` + `BuildSegments`） |
| 3 | 加速器能跑但精度不够 | 每个算子带最低精度要求，NPU 只能用满足精度等级的算子类型（`device.NPUCapability`） |
| 4 | 内存上限不同，超限会闪退 | 逐段做 liveness 内存峰值核算，超限自动拆分；单算子放不下就合法改投另一处理器 |
| 5 | 耗时估算要和模拟实测比对 | 按芯片每种算子的耗时表估算，模拟实测加确定性 ±5% 抖动并逐项对比 |
| 6 | 新机型不改代码即可部署 | 机型全部是 `examples/devices/*.json` 描述文件，服务器按请求热加载，丢文件即生效 |
| 7 | 所有机型输出要和参考实现一致 | fp32 参考实现 + 按放置精度注入 fp16/int8 噪声的端侧执行器，逐输出在容差内校验 |

## 目录结构

```
cmd/mushroomcc/        CLI：selftest / serve / gen / gen-device
internal/ir/           算子图类型、shape 推导、确定性随机图生成、校验
internal/device/       机型能力描述（数据驱动）、随机机型生成器
internal/numeric/      fp16/int8 精度模拟、14 种算子内核、参考/端侧执行器
internal/compiler/     能力检查、放置搜索(穷举+beam)、切分、内存规划、耗时估算
internal/selftest/     固定种子随机自测 + 穷举最优解对照
internal/webapi/       HTTP 接口与内嵌网页
examples/models/       示例模型 JSON
examples/devices/      示例机型能力 JSON
```

## 快速开始

```bash
go build -o mushroomcc ./cmd/mushroomcc

# 跑完整自测：300 张随机算子图 × 30 种随机机型 = 9000 个编译对
./mushroomcc selftest

# 启动可视化网页（默认 :8080）
./mushroomcc serve -models examples/models -devices examples/devices -addr :8080
# 浏览器打开 http://localhost:8080，选模型和机型后点「编译部署」

# 生成新模型 / 新机型描述
./mushroomcc gen -seed 100 -ops 16 -out mymodel.json
./mushroomcc gen-device -seed 200 -out examples/devices/phone_x.json
```

## 网页展示内容

- 顶部指标卡：执行段数、跨段搬运次数与字节、估算耗时、模拟实测耗时及偏差、NPU/主机内存峰值与上限、与 fp32 参考实现的最大误差
- 执行流水线：每段用颜色区分 NPU/CPU，段间标注搬运数据量
- 逐算子表：处理器、实际精度、最低精度要求、所属段、估算/实测耗时、退回原因
- 段详情：内存峰值/上限占用条、切分原因
- 跨段搬运明细、逐算子能力核对表

## 自测保证了什么

`selftest` 用固定种子随机生成几百张图和几十种机型，对每个编译对断言：

1. **放置合法**：NPU 上的每个算子都被该芯片支持，且实际精度不低于算子要求
2. **内存不超限**：每段峰值内存 ≤ 该处理器域上限（含跨段存活张量）
3. **数值一致**：端侧输出与 fp32 参考实现在图声明容差内，NaN/Inf 直接判失败
4. **搬运明细正确**：上报的搬运张量与字节数和最终放置逐一对应
5. **穷举对照**：小图枚举所有合法且内存可行的放置，beam 结果与真实最优解比较差距
6. **估算可信**：模拟实测与耗时表估算偏差始终在抖动界内

最近一次完整运行结果：

```
graphs generated : 300
devices generated: 30
compile pairs    : 9000
exhaustive pairs : 7283
memory splits    : 101
max heuristic/opt gap : 1.083x     # beam 相对内存可行最优解
max estimate error    : 4.68%
max numeric abs diff  : 0.024026
PASS
```

## 数值模拟说明

- 所有内核内部用 float64 做确定性运算，精度损失在张量存储边界显式注入
- `fp32`：舍入到 IEEE-754 binary32；`fp16`：舍入到 binary16（round-to-nearest-even）；`int8`：对称逐张量量化到 255 个等级
- 权重/输入由种子确定性生成，同种子跨平台逐位一致；batchnorm 方差强制为严格正值，避免 sqrt 负值产生 NaN

## 单元测试

```bash
go test ./...    # 覆盖：确定性生成、精度模拟、放置合法性、内存约束、穷举最优、HTTP 接口
```
