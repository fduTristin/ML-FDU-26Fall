# 作业 6：Boston 房价回归系统

在同一历史数据集上比较 Ridge、Lasso、RBF-SVR、MLP 回归，并使用 OLS 作为基线。随机种子 42，404 条开发样本、102 条独立测试样本；在开发集进行统一五折交叉验证，按验证折平均 RMSE 选择参数，再在全部开发数据上重新拟合。特征标准化与 MLP 标签标准化均在每个训练折内拟合，测试集不参与选参。

## 复现

使用课程约定的 `ml-26spring` conda 环境。在仓库根目录运行：

```bash
conda run --no-capture-output -n ml-26spring python -u hw6/run_experiments.py
conda run --no-capture-output -n ml-26spring python hw6/analyze.py
cd hw6/report
xelatex -interaction=nonstopmode -halt-on-error report.tex
xelatex -interaction=nonstopmode -halt-on-error report.tex
cp report.pdf ../hw-6.pdf
```

数据默认读取 `hw6/data/boston.csv`，不存在则复用 `hw4/data/boston.csv`。本次使用已有缓存，不需要下载。也可将题目提供的 [Kaggle 数据集](https://www.kaggle.com/datasets/vikrishnan/boston-house-prices) 解压后，通过 `--data /absolute/path/to/housing.csv` 指定文件。读取器支持带标准列名的 CSV、无表头 CSV 或无表头空白分隔文件，要求按同一特征顺序排列 506 行、14 列。不同来源的历史版本或行顺序可能影响结果；本次数据 SHA-256 为 `ab16ba38fbbbbcc69fe930aab1293104f1442c8279c130d9eba03dd864bef675`。

## 预测接口

训练后 `models/` 保存五个模型及对应预处理器。仅对可信的本地训练文件执行 Joblib 反序列化。输入 CSV 必须具备以下表头（大小写均可），后续行为数值特征，不含 MEDV：

```text
CRIM,ZN,INDUS,CHAS,NOX,RM,AGE,DIS,RAD,TAX,PTRATIO,B,LSTAT
```

```bash
conda run -n ml-26spring python hw6/predict.py --model svr \
  --input /absolute/path/to/features.csv --output /absolute/path/to/predictions.csv
```

可选择 `ols`、`ridge`、`lasso`、`svr` 或 `mlp`，输出预测标签 MEDV（千美元）。

## 文件

- `run_experiments.py`：数据加载、五折选参、模型拟合与评估。
- `predict.py`：加载训练好的模型并输出预测。
- `analyze.py`：验证结果，生成比较图、预测散点、残差图以及报告表格。
- `results/summary.json`：数据校验和、划分索引、每组候选超参数的折内/验证 RMSE、最佳参数、测试指标、收敛警告及计时。
- `results/predictions.csv`：固定测试集的标签和全部模型逐样本预测。
- `report/report.tex`、`hw-6.pdf`：中文 LaTeX 报告源文件与提交版 PDF。
- `requirements.txt`：本次运行环境依赖版本。

原始数据及本地模型文件不加入 Git；已提交结果可在没有原始数据及模型的情况下重新验证并生成图表。模型训练使用 CPU，限制底层计算线程为 1；不同版本或平台的求解器可能导致小幅数值差异。

## 实验结果

| 模型 | 五折验证 RMSE | 测试 RMSE | 测试 MAE | 测试 R² |
|---|---:|---:|---:|---:|
| OLS | 4.942 | 4.719 | 3.147 | 0.6873 |
| Ridge | 4.935 | 4.690 | 3.066 | 0.6911 |
| Lasso | 4.942 | 4.708 | 3.129 | 0.6887 |
| SVR | 3.474 | 3.006 | **2.135** | 0.8731 |
| MLP | **3.265** | **2.975** | 2.185 | **0.8757** |

RMSE、MAE 单位为千美元。非线性模型在本次固定划分下表现更好，但两者差距很小。验证分数为选参使用的交叉验证结果，不能替代独立测试指标；MLP 网格搜索共记录 3 次收敛警告，最终重新拟合迭代 756 次。

**用途限制：** Boston 是一个存在种族变量伦理争议及目标截断问题的历史数据集。实验只用于课程学习及方法比较，不适用于真实房地产等决策。
