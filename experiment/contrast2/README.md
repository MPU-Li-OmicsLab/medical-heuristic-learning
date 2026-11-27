# Contrast2：类别不平衡对比实验

本实验在固定训练总量下系统改变正负样本比例，用于评估医学表格二分类模型和 Heuristic Learning（HL）白盒规则对类别不平衡的敏感性。当前代码提供基线入口、HL 入口和 HL 混淆矩阵补全工具。

所有命令都应在仓库根目录执行。

## 当前文件与入口

| 文件 | 作用 | 是否直接运行 |
| --- | --- | --- |
| `experiment/contrast2/run_contrast2.py` | 运行 10 个普通基线和 6 个 Balance 变体 | 是 |
| `experiment/contrast2/run_contrast2_hl.py` | 运行完整 HL 类别比例矩阵 | 是 |
| `experiment/contrast2/fill_contrast2_hl_confusion.py` | 根据 HL 最终规则和冻结测试划分补写 TP/FP/FN/TN | 是 |
| `experiment/contrast2/README.md` | 本实验说明 | 否 |

## 运行前准备

### Python 与依赖

项目要求 Python 3.11 及以上，仓库的 `.python-version` 当前指定 3.11。运行基线需要完整开发依赖：

```bash
uv sync
```

只运行 HL 入口时可使用 `uv sync --no-dev`。项目不维护锁文件，因此不使用 `--locked` 或 `--frozen`。

CORELS 1.1.29 从源码构建需要 C++ 工具链。若 Python 3.11、NumPy 2 环境下生成的扩展代码无法编译，应使用开发依赖中的 Cython 3 从官方 `corels/_corels.pyx` 重新生成 C++ 文件后构建官方源码包。

### 数据文件

| 数据集 | CSV 路径 | 标签列 |
| --- | --- | --- |
| UKB | `data/UKB.csv` | `label` |
| YHD | `data/YHD_bicarbonate.csv` | `hospital_expire_flag` |

标签必须能转换为 `0/1`。测试集与验证集均要求每类至少 500 条，扣除两者后训练池还必须保留正、负样本。

### MHL 的 LLM 配置

```bash
export DEEPSEEK_API_KEY="你的密钥"
```

| 环境变量 | 默认值 |
| --- | --- |
| `CONTRAST2_HL_BASE_URL` | `https://api.deepseek.com/v1` |
| `CONTRAST2_HL_KEY_ENV` | `DEEPSEEK_API_KEY` |
| `CONTRAST2_HL_MODEL` | `deepseek-v4-pro` |
| `CONTRAST2_HL_TEMPERATURE` | `0.0` |
| `CONTRAST2_HL_THINKING_STRENGTH` | API 默认 |

`--llm-base-url`、`--llm-model`、`--llm-api-key` 和 `--llm-thinking-strength` 可分别指定本次请求的地址、模型、密钥和思考强度。省略密钥参数时，从 `CONTRAST2_HL_KEY_ENV` 指定的环境变量读取密钥。

## 实验设计

### 数据划分与比例矩阵

每个数据集和种子先构造互不重叠的固定保留集：

- 验证集：1,000 条，正负各 500 条。
- 测试集：1,000 条，正负各 500 条。
- 训练池：扣除验证集和测试集后的所有行。

随后分别生成两种训练总量：

```text
1000, 3000
```

每种总量覆盖九个“正类:负类”比例：

```text
1:1, 1:2, 2:1, 1:5, 5:1, 1:10, 10:1, 1:50, 50:1
```

目标正类数按比例四舍五入并限制为至少 1 条，负类数为总量减去正类数。例如总量 1,000、比例 `1:50` 时约为 20 个正例和 980 个负例。某一类别的训练池数量不足时，该类别使用有放回抽样。验证集和测试集始终保持 1:1，不随训练比例改变。

### 基线模型与公平性约束

当前模型集合：

1. `LogisticRegression`
2. `DecisionTree`
3. `MLP`
4. `XGBoost`
5. `LightGBM`
6. `FT-Transformer`
7. `ResNet`
8. `EBM`
9. `APLR`
10. `CORELS`

固定模型参数与预处理来自 `experiment/modeling/`。普通版关闭类别平衡。以下变体在相同训练行、验证行、测试行和种子下启用一种原生机制。

| 变体 | 生效机制 |
| --- | --- |
| `LogisticRegression-Balance`、`DecisionTree-Balance` | `class_weight="balanced"` |
| `LightGBM-Balance` | `is_unbalance=True` |
| `XGBoost-Balance` | `scale_pos_weight` 等于实际训练集的负例数除以正例数 |
| `FT-Transformer-Balance`、`ResNet-Balance` | DeepTab 的 `balanced_sampler=True` |

每种比例都运行这六组配对。训练清单记录实际类别数、平衡参数和训练源行哈希。基线以正类概率 `>= 0.5` 判定为 1，在平衡测试集上报告 Macro-F1、Micro-F1、ACC、F1、Sensitivity、Specificity 以及 TP、FP、FN、TN。

默认完整基线矩阵共有：

```text
16 个模型 × 2 个数据集 × 2 个训练总量
× 9 个比例 × 3 个种子 = 1728 个任务
```

### HL 配置

HL 对每个“数据集 × 训练总量 × 比例”执行完整 `U1_K1` 流程：单变量探测、知识探测、`v0` 生成和最多 15 轮规则迭代。每个种子共有：

```text
2 个数据集 × 2 个训练总量 × 9 个比例 = 36 个任务
```

最终 `final_heuristic_model.py` 在同一冻结测试集上评估。

## 基线入口运行方式

### 完整运行

```bash
uv run python experiment/contrast2/run_contrast2.py
```

`--models all` 包含 10 个普通版和 6 个 Balance 变体。

### 最小可运行检查

```bash
uv run python experiment/contrast2/run_contrast2.py \
  --models LogisticRegression \
  --datasets UKB \
  --train-totals 1000 \
  --ratios 1:1 \
  --seeds 42
```

比例参数必须使用脚本定义的精确字符串；包含冒号的值可直接传给 shell。

### 运行筛选后的矩阵

```bash
uv run python experiment/contrast2/run_contrast2.py \
  --models LightGBM,LightGBM-Balance \
  --datasets UKB YHD \
  --train-totals 1000 3000 \
  --ratios 1:1 1:10 10:1 \
  --seeds 36 40 42
```

### 续跑和强制重跑

重复原命令即可续跑。脚本核对任务配置和产物，补写缺失的评估或汇总行。失败任务会重试。`--rerun-existing` 强制重新训练当前筛选项。

### 基线命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--models` | `all` | 全部模型，或逗号分隔的精确模型名 |
| `--seeds` | `36 40 42` | 一个或多个种子 |
| `--seed` | 无 | 单种子快捷覆盖；设置后覆盖 `--seeds` |
| `--train-totals` | `1000 3000` | 一个或两个训练总量 |
| `--ratios` | 全部九个比例 | 一个或多个精确比例字符串 |
| `--datasets` | `UKB YHD` | 一个或两个数据集 |
| `--workers` | `1` | 同时执行的基线种子数 |
| `--output-root` | `experiment/contrast2/log` | 产物目录和续跑检查范围 |
| `--rerun-existing` | 关闭 | 强制重跑已有项 |

## MHL 入口运行方式

```bash
uv run python experiment/contrast2/run_contrast2_hl.py --seeds 36 38 40 --workers 3
```

默认种子为 `42`，`--seed` 可指定单个种子。在同一日志根目录下，基线和 MHL 共用数据集、训练量和比例目录。用 `--datasets`、`--train-totals` 和 `--ratios` 筛选组合。`--workers` 限制整条 MHL 命令的并行任务数。

## 输出目录与文件

### 基线结果

每个种子的汇总表：

```text
experiment/contrast2/log/contrast2_seed<seed>.csv
```

每个模型任务目录：

```text
experiment/contrast2/log/
└── seed<seed>/<数据集>/train<总量>/ratio<正>_<负>/<模型>/run-<尝试编号>/
```

汇总 CSV 包含模型、数据集、训练总量、类别比例、六项指标、TP、FP、FN、TN、`status` 和 `error`。任务目录包含：

| 文件 | 内容 |
| --- | --- |
| `predictions.csv` | 源行标识、真实标签、预测标签和正类概率 |
| `metrics.json` | 测试指标 |
| `split_manifest.json` | 冻结划分、比例、抽样替换和源行哈希 |
| `run_manifest.json` | 任务配置与状态 |
| `resolved_model_config.json` | 实际模型参数 |
| `environment.json` | 关键环境信息 |
| `model.joblib` / `model.deeptab` / `model.corels` | 拟合模型 |
| CORELS/EBM 附加文件 | 规则、谓词、预处理器或可解释性摘要 |
| `error.txt` | 失败任务的详细错误 |

### MHL 结果

```text
experiment/contrast2/log/
├── contrast2_hl_seed<seed>.csv
└── seed<seed>/<数据集>/train<训练总量>/ratio<正>_<负>/MHL/run-<尝试编号>/
```

MHL 汇总包含训练比例、六项指标、TP、FP、FN、TN、任务状态和产物目录。每次成功运行保存最终规则、测试预测和划分清单。

## 补全历史 HL 汇总的混淆矩阵

当前 MHL 入口直接写入 TP、FP、FN、TN。历史补全工具扫描旧产物根目录中形如 `contrast2_hl_<seed>.csv` 的汇总表。多个历史目录用逗号分隔。

```bash
uv run python experiment/contrast2/fill_contrast2_hl_confusion.py \
  --output-roots experiment/contrast2/outputs_hl_seed36,experiment/contrast2/outputs_hl_seed40,experiment/contrast2/outputs_hl_seed42
```

不传 `--output-roots` 时，工具自动检查 `experiment/contrast2/outputs_hl` 和匹配 `outputs_hl_*` 的目录。它会：

1. 从文件名解析种子。
2. 根据数据集、训练总量和比例找到最新时间戳产物。
3. 加载 `final_heuristic_model.py`。
4. 使用相同种子重建冻结测试集并重新预测。
5. 在 Specificity 后插入 TP、FP、FN、TN。
6. 更新 CSV 中缺少混淆计数的行。

`--repo-root` 通常不需要设置，只有从非标准目录调用或仓库位置无法自动解析时才指定。

## 结果解读与注意事项

- 类别不平衡仅作用于训练集；验证集和测试集保持平衡，便于比较 Sensitivity 与 Specificity 的偏移。
- 应在同一模型、数据集、总量和种子内比较不同比例，再跨种子汇总。
- 极端比例可能触发训练有放回抽样；应结合 `split_manifest.json` 的唯一源行数解释结果。
- TP、FP、FN、TN 之和应为 1,000，与测试集大小一致。
- MHL 和基线汇总中的 `status` 和 `error` 用于定位失败任务。
