# 全量实验

在仓库根目录运行。先执行 `uv sync`，并配置各 MHL 入口所需的 API 密钥。

contrast1、contrast2、ablation、持续学习和 valratio 的 MHL 命令均可独立配置 API，参见下方示例。

```bash
seeds=(36 38 40 42 44 46 48 50 52 54)
mhl_workers=3

# contrast0 比较不同 LLM 后端下的 MHL 表现
uv run python experiment/contrast0/run_contrast0.py --seeds "${seeds[@]}" --workers "$mhl_workers"

# contrast1 评估普通基线在不同平衡训练集规模下的表现
uv run python experiment/contrast1/run_contrast1_balance.py --seeds "${seeds[@]}"

# contrast1 评估 MHL 在不同平衡训练集规模下的表现
uv run python experiment/contrast1/run_contrast1_balance_hl.py --seeds "${seeds[@]}" --workers "$mhl_workers"

# contrast2 在各训练类别比例下对比普通基线和 Balance 变体
uv run python experiment/contrast2/run_contrast2.py --seeds "${seeds[@]}"

# contrast2 评估 MHL 在不同训练类别比例下的表现
uv run python experiment/contrast2/run_contrast2_hl.py --seeds "${seeds[@]}" --workers "$mhl_workers"

# 消融 在 1:1 平衡划分下比较单变量探测和知识探测
uv run python experiment/ablation/run_ablation.py --seeds "${seeds[@]}" --workers "$mhl_workers"

# valratio 每个种子训练一次 MHL，再评估七种验证集类别比例
uv run python experiment/valratio/run_valratio_hl.py --seeds "${seeds[@]}" --workers "$mhl_workers"

# 持续学习 运行基线的 Stage 1、Stage 2 持续学习和 Stage 2 从头训练
uv run python experiment/continuous_learning/run_continuous_learning_baselines_v2.py --seeds "${seeds[@]}"

# 持续学习 运行 MHL 的三个端点，比较规则继承与从头训练
uv run python experiment/continuous_learning/run_continuous_learning_hl_v2.py --seeds "${seeds[@]}" --workers "$mhl_workers"
```

## contrast2 MHL 完整配置示例

在当前 shell 中设置 `DEEPSEEK_API_KEY` 为你的 API 密钥。

```bash
# 指定 DeepSeek API 地址、模型、密钥和思考强度，运行十个种子的 contrast2 MHL 实验
uv run python experiment/contrast2/run_contrast2_hl.py \
  --llm-base-url https://api.deepseek.com/v1 \
  --llm-model deepseek-v4-flash \
  --llm-api-key "$DEEPSEEK_API_KEY" \
  --llm-thinking-strength high \
  --seeds 36 38 40 42 44 46 48 50 52 54 \
  --workers 3
```

`--llm-thinking-strength` 可选 `low`、`medium`、`high`、`xhigh` 或 `max`。
