# 纵向异常检测：复现实验仓库

这个仓库的重点是**别人能够安装、调用并运行**，而不是只保存结果截图。主文档和代码注释用英文，便于公开交流。

1. [安装教程](docs/INSTALL.md)：Python 环境、每个包的版本、安装命令、用途及调用；提供 Windows、Apple Silicon 和旧版参考环境说明。
2. [tutorial.ipynb](notebooks/tutorial.ipynb)：已执行的完整教程，包含合成数据、模型训练、异常注入、校准、ROC/PR、覆盖率、保存和加载。
3. [模型调用](docs/MODELS.md)：HVar、TD-VAE、TabDDPM、static DDPM、三种经典基线，以及可选条件扩散的统一 API。
4. [复现范围](docs/REPRODUCIBILITY.md)：明确教学演示、已有合成结果重算、论文规模新实验与原论文精确复现的区别。

最短的模型调用：

```python
from longad import Detector, make_cohort
c = make_cohort(seed=42)
m = Detector('tdvae', profile='demo')
m.fit(c['train'], c['validation'], c['train_id'], c['validation_id'])
m.calibrate(c['calibration'], c['calibration_id'])
result = m.evaluate(c['test'], c['test_id'])
```

训练完成后，`result['scores']` 是异常分数，`result['pvalues']` 是校准秩，`result['eligible']` 表示是否能评分。缺失导致的弃权不能当作正常。

**重要范围：**本仓库只使用公开可生成的合成数据。原论文临床开发数据及其权重、患者级输出和临床派生汇总不包含在包里。新增 TD-VAE/TabDDPM 不曾参加原论文的 100 个独立模拟队列；教程不能冒充那些结果。旧合成结果可以重算 240 行模型汇总，其他保留表的范围另有标注。

条件扩散依赖的 IMDiffusion 上游没有明确许可证，因此不打包其源码；安装指南提供固定版本、哈希校验和可选调用。项目自身的公开许可证尚待作者确定；这里只准备本地发布候选，没有上传 GitHub。

[首次使用实测记录](verification/FIRST_USE_AUDIT.md)：全新 macOS Apple Silicon / Python 3.10 环境安装、教程、八个当前模型调用与绘图均已验证；其他系统尚未实机验证。
