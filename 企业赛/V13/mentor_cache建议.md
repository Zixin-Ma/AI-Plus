# C mentor 候选预测复用建议

本文件仅描述优化建议；生产 contest_submission.py / engine.py / expert_mix.py / guard.py 未修改。当前156case冻结研究可继续。独立 microbenchmark 源为 mentor_cache_study.py。

## 精确修改位置

按本次读取的 contest_submission.py：

- 第612行 if candidate_heads 之前：创建只属于这次 train 调用的缓存和轻量 helper。
- 第620行 full = values(key, model, raw_fitted, xv)：经 helper，以 validation 角色取值。
- 第623行 probe_full = values(key, model, raw_fitted, probe_x)：经 helper，以 probe 角色取值。
- 第627行 training_prediction = values(key,model,raw_fitted,x[sample])[:,0]：经 helper，以 offset 角色取值；sample和x[sample]宜在首次确实需要偏置分支时计算一次，后续家族复用相同 offset_rows。

helper 可直接采用 mentor_cache_study.py 的 PredictionMemo.get 思路。仅C启用，其他包保持既有调用即可；缓存生命周期限于当前候选遍历，不能放模块全局、lru_cache或跨轮闭包。

核心签名是 tuple(sorted((name,id(value)) for name,value in raw_fitted.items()))，再加 validation/probe/offset 角色区分输入。不要只用w_sensor一个数组的identity，因为两基础family可共用w_sensor但anchor_mix不同。不要用family名，否则mentor克隆无法命中。不要仅用头dict的id，因为without_reference/strip_mix每次均新建dict。不要直接用x[sample]对象id，因为高级索引每次生成新数组。

建议缓存值保留(raw_fitted,prediction)，使源数组引用保持存活，避免未来重构中id复用；本次candidate_heads也已持有这些数组。输入角色对应固定模型及固定行集合，若未来同一循环能更新model或改变输入，必须重置缓存或加入相应版本标识。

## 为什么与现有输出完全一致

expert_mix.attach、without_reference、guard.strip_mix均浅复制dict，未复制原fitted数组；其mentor字段在raw_fitted里去除，故同一基础family的原版与三份share克隆拥有同样的原始字段名与数组identity。life_offset/life_ramp在进入缓存前已删除。不同基础family的anchor_mix是不同数组，因此签名不同，不会把.25与.65混淆。

本轮continue_mlp发生在候选拟合及遍历之前；之后raw_fitted数组与model不再更新。下游权重、mentor份额、偏置、ramp和评估操作保持原顺序，每个share仍照原逻辑单独计算，不缓存或混淆这些不同的融合输出。所有缓存返回值只读：现有乘加/shift_life/quantile均不原位写入full/probe_full/training_prediction。若未来引入原位变换，必须复制后变换或使用只读数组约束。

保留原values调用进行非有限预测验证，缓存后不能跳过首次有限性检查。缓存只省重复计算，不删候选，不改评估数据，不更改offset分支判断和RAM生命周期。

## 独立实测

用旧公开C训练前2048行拟合1epoch实际engine神经头，官方checkpoint作backbone；加入两个anchor_mix家族，每个原版加三份mentor，合计8个候选。验证数据来自既有public validation。该头用于计算路径验证，不是性能候选。固定1核、BLAS1线程，9次交替baseline/cache计时。计时不含拟合、读文件、模型加载和预先计算的mentor/static输出；包括各候选原始预测及对应offset/ramp/权重/mentor混合。

| validation行数 | raw预测调用 前→后 | CPU秒 前→后 | 预测段提速 | 缓存预测内存 |
|---|---:|---:|---:|---:|
| 8192 | 24→6 | .204770→.054915 | 3.73倍 | 151552 bytes |
| 23049 | 24→6 | .732402→.196873 | 3.72倍 | 389264 bytes |

两组均88个原始及下游混合数组 np.testing.assert_array_equal，9/9配对缓存更快。额外验证数值相同但数组对象不同的anchor_mix副本不会命中，排除内容相等与identity相同混淆。缓存24次请求产生6次miss+18次hit，匹配2基础family×3数据集的预期。

限制：只说明本轮候选重复预测段能省约73% CPU；整体训练中还有头拟合、各权重/偏置/份额评估、读写和调度，不能把3.72倍宣称为整场提速；线上单条最终模型推理未改变。建议root在研究冻结结束后一次性修改，再做旧公开流的精确配对验证，包括选中轮次/候选metrics/阶段末/最终预测及资源观测，最后生成新的源码冻结SHA。

## 复现与结果

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/mentor_cache_study.py
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 /root/miniconda3/envs/ai-plus/bin/python -B 企业赛/V13/mentor_cache_study.py --rows 23049

结果：企业赛/work/v13/gas/mentor-cache/micro-{8192,23049}.json。两文件记录所有依赖源码SHA。运行时contest_submission.py SHA为8628c34340613eb07da11f6f3ce2788b37f59af9ad694c15d1b071f50f4cb3c5。

mentor_cache_study.py SHA256:
e20a356ac013c91355c475cf0a0cc8bb448d574a372654c698d6707ea5775586

全部工作在BJTU服务器完成，无701–708，无平台操作。研究脚本与说明待后台每小时同步，原始计时JSON位于忽略目录。

补充：最终9轮逐案CPU/wall时间、预测字节联合SHA和实际调用图审查见计算复用实验.md；前述初次中位数保留作运行观测，最终复测计时以该报告和原始JSON为准。

microbenchmark最终版本对缓存prediction设writeable=False，实际下游仍通过；最终23049行复测预测段约3.92倍，完整原始9轮见计算复用实验.md。
