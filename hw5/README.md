# 作业 5：MNIST 分类方法综合对比

比较 Logistic Regression、RBF-SVM、单隐藏层 MLP、CNN 与小型纯 ViT。五种方法共用分层划分的 54,000 训练 / 6,000 验证样本，以及官方 10,000 测试样本。全部输入统一除以 255；不使用 PCA、增强、预训练或测试集调参。神经网络使用固定 20 轮和验证集最佳检查点，并运行种子 42/43/44。

## 文件

- `data.py`：读取原始 MNIST，验证四个压缩文件 MD5，固定分层划分。
- `models.py`：MLP、CNN、ViT 的 PyTorch 实现。
- `run_experiments.py`：浅层模型训练、神经网络训练与完整评估。
- `benchmark_cpu.py`：统一 CPU / 8 线程 / batch=256 的三次预热后推理计时。
- `analyze.py`：校验预测与指标，生成结果汇总、图表、LaTeX 表格及配对检验。
- `results/`：原始运行日志、环境清单、逐轮曲线、汇总指标及逐样本预测。
- `report/report.tex`：基于 `../latex-template/report-template.tex` 的中文报告。
- `hw-5.pdf`：编译完成的提交版报告。

## 复现

在仓库根目录执行，统一使用已有的 `ml-26spring` 环境：

```bash
conda run --no-capture-output -n ml-26spring python -u hw5/run_experiments.py --models logistic svm
CUDA_VISIBLE_DEVICES=1 conda run --no-capture-output -n ml-26spring python -u hw5/run_experiments.py --models mlp cnn vit --device cuda
conda run --no-capture-output -n ml-26spring python hw5/benchmark_cpu.py
conda run --no-capture-output -n ml-26spring python hw5/analyze.py
cd hw5/report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
cp report.pdf ../hw-5.pdf
```

`CUDA_VISIBLE_DEVICES=1` 是本次运行使用的物理 GPU，可按可用资源更换；设置后程序中的 `cuda:0` 对应该物理 GPU。无 GPU 时可将训练参数改为 `--device cpu`，准确率与运行时间可能受底层计算差异影响。

程序优先读取 `hw5/data/MNIST/raw/`，否则复用 `hw1/data/MNIST/raw/`。也可以用 `--data-dir /absolute/path/to/raw` 指定四个原始 `.gz` 文件所在目录，训练与 CPU 计时两个命令均支持此参数。程序不会自动下载；本次所有数据均已在仓库工作区缓存，无需下载境外资源。重新构图的错误样例也需要原始数据，`analyze.py` 使用前述默认路径。

`requirements.txt` 记录现有环境的依赖版本，`results/manifest_*.json` 进一步记录 PyTorch CUDA 构建、设备、数据校验和与划分索引哈希。检查点保存在 `checkpoints/`，原始数据与检查点均不纳入 Git；从已提交的 JSON/NPZ 可以核验指标，从数据与脚本可以重训检查点。仅重新生成图表不需要检查点；重新做 CPU 计时需要先训练。

## 实验解释

主比较固定使用神经网络种子 42，不挑选测试成绩最高的种子。浅层参数事先固定：Logistic 的 `C=1`，SVM 的 `C=5, gamma=scale`；没有网格搜索。三种子均值和样本标准差只描述固定划分下的训练随机性。Wilson 区间与精确 McNemar 检验分别描述有限测试集比例和固定检查点之间的配对差异，后者对四次比较作 Holm 校正。

训练时间的设备与流程不同：浅层模型记录 CPU `fit`，神经网络记录 GPU 上全部 20 轮及每轮验证。不能直接据此比较算法本身的训练效率。另提供全部模型在相同 CPU 设置下的推理计时；共享服务器上的负载仍会影响耗时。

## 本次主实验结果

| 模型 | 测试准确率 | Macro-F1 | 错误数 / 10,000 |
| --- | ---: | ---: | ---: |
| logistic | 92.49% | 0.9238 | 751 |
| svm | 98.34% | 0.9833 | 166 |
| mlp | 97.87% | 0.9786 | 213 |
| cnn | 99.11% | 0.9910 | 89 |
| vit | 97.87% | 0.9786 | 213 |

CNN 三种子均值为 99.15%，MLP 为 97.89%，ViT 为 97.93%。这些结果对应本次无增强、无预训练、神经网络训练 20 轮的具体配置。完整资源与误差分析见报告。
