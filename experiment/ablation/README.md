# 消融实验：单变量探测与知识探测

本实验检验 Heuristic Learning（HL）流程中两类探测信息对最终白盒规则的影响：

- `U`：是否运行单变量统计探测。
- `K`：是否运行知识探测。

训练集、验证集和测试集均采用 1:1 的正负样本比例。每个任务生成初始规则并执行最多 15 轮规则迭代。

所有命令都应在仓库根目录执行。

## 当前文件与入口

| 文件 | 作用 | 是否直接运行 |
| --- | --- | --- |
| `experiment/ablation/run_ablation.py` | 运行 1:1 平衡划分的多种子消融矩阵 | 是 |
| `experiment/ablation/README.md` | 本实验说明 | 否 |

## 运行前准备

### Python 与依赖

项目要求 Python 3.11 及以上，仓库的 `.python-version` 当前指定 3.11。安装运行时依赖即可运行消融实验。

```bash
uv sync --no-dev
```

如需同时运行其他基线实验，也可统一执行 `uv sync`。项目不维护锁文件，因此不使用 `--locked` 或 `--frozen`。

### 数据文件

| 数据集 | CSV 路径 | 标签列 |
| --- | --- | --- |
| YHD | `data/YHD_bicarbonate.csv` | `hospital_expire_flag` |
| UKB | `data/UKB.csv` | `label` |

标签必须能转换为 `0/1`。每个数据集会抽取独立的平衡验证集和测试集，因此每个类别至少要满足保留集需求，并在扣除保留集后留下训练样本。

### LLM 配置

```bash
export DEEPSEEK_API_KEY="你的密钥"
```

| 环境变量 | 默认值 |
| --- | --- |
| `ABLATION_HL_BASE_URL` | `https://api.deepseek.com/v1` |
| `ABLATION_HL_KEY_ENV` | `DEEPSEEK_API_KEY` |
| `ABLATION_HL_MODEL` | `deepseek-v4-pro` |
| `ABLATION_HL_TEMPERATURE` | `0.0` |
| `ABLATION_HL_THINKING_STRENGTH` | API 默认 |

`--llm-base-url`、`--llm-model`、`--llm-api-key` 和 `--llm-thinking-strength` 可分别指定本次请求的地址、模型、密钥和思考强度。省略密钥参数时，从 `ABLATION_HL_KEY_ENV` 指定的环境变量读取密钥。

即使 `U=0` 且 `K=0`，初始规则生成和规则迭代仍然需要 LLM，因此四种消融配置都必须提供有效密钥。

## 实验设计

### 四种消融配置

| 配置 | 单变量探测 | 知识探测 | 初始规则生成 | 规则迭代 |
| --- | --- | --- | --- | --- |
| `U1_K1` | 开启 | 开启 | 开启 | 开启 |
| `U1_K0` | 开启 | 关闭 | 开启 | 开启 |
| `U0_K1` | 关闭 | 开启 | 开启 | 开启 |
| `U0_K0` | 关闭 | 关闭 | 开启 | 开启 |

该矩阵只改变探测阶段是否为规则生成提供对应信息，其他 HL 主流程保持一致。

### 固定数据划分

每个数据集按本次 `--seed` 构造：

- 验证集：1,000 条，正负各 500 条。
- 测试集：1,000 条，正负各 500 条。
- 训练池：排除验证集和测试集后的数据。
- 训练规模为 `3000`、`1000`、`100`、`10`，每种规模的正负样本各占一半。
- 训练、验证、测试源行互不重叠。训练池中某一类别行数不足时，仅对该类别做有放回抽样。

验证集用于规则演化与版本选择，测试集只用于最终 `final_heuristic_model.py` 的保留集评估。报告 Macro-F1、Micro-F1、ACC、F1、Sensitivity、Specificity。

产物记录目标类别数、可用类别数、是否有放回抽样和唯一源行数。每个种子覆盖 2 个数据集、4 种 U/K 配置和 4 个训练规模，共 32 个任务。

## 运行方式

```bash
uv run python experiment/ablation/run_ablation.py --seeds 36 38 40 --workers 3
```

默认种子为 `42`。可以用 `--seed` 指定一个种子，用 `--dataset`、`--ablation` 和 `--train-size` 筛选任务。`--workers` 限制整条命令并行的 MHL 任务数。用 `--runs 10` 可生成十个随机种子，种子清单会先保存到产物根目录，供同一命令续跑。

## 输出与续跑

```text
experiment/ablation/log/
├── ablation_balanced_seed<seed>.csv
└── seed<seed>/balanced/<数据集>/<消融配置>/train<规模>/run-<尝试编号>/
```

重复原命令会跳过产物完整的任务，并自动补写缺失的评估或 CSV 行。`--output-root` 同时指定写入和查找的目录，`--rerun-existing` 强制重新训练选中的任务。

汇总表包含数据集、U、K、训练集规模、六项指标、最终规则版本、状态和产物目录。任务目录包含 `final_heuristic_model.py`、`iteration_log.json`、`split_manifest.json`、`predictions.csv` 和测试摘要。

## 结果解读与运行注意事项

- 比较 U/K 影响时，应固定数据集、训练规模和种子。
- 一个任务失败不会终止整个矩阵；查看对应种子汇总表的 `status/error` 和任务目录的 `error.txt`。
- 局部补跑会按任务键更新对应种子的汇总表。
