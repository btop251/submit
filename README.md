# QEvasion 到 QNLI：回答清晰度及跨任务迁移

使用 QEvasion 官方训练／测试划分，比较多数类、TF-IDF + 逻辑回归和冻结的量化 MiniLM 表示 + 逻辑回归。QNLI 的训练和验证分别按种子 42 分层抽样 1,500 条与 800 条，比较直接迁移与目标数据重新训练。标签层级扩展在 QEvasion 训练集内另划出 20% 做细到粗映射一致性评估，因为官方测试集不提供细粒度标签。

运行：Python 3.12、`pip install -r requirements.txt`，再执行 `python experiment.py`。脚本自动下载公开数据和模型至 `data/`，输出 `results.json`。也可通过 `NLP_DATA_DIR` 指向已有缓存。编码使用 CPU ONNX int8 模型，每段截断至 128 tokens；随机种子 42。`results_summary.json` 记录此次运行的量化指标、分布、混淆矩阵及案例编号。具体样本文本请按编号从原数据读取。

QNLI 的 entailment 近似对应清晰回答，not_entailment 近似对应未清晰回答；两者任务定义不同，直接迁移只用于探索，不能等同于验证回避检测。QEvasion 官方训练与测试存在来源重叠；相关指标可能高估对全新访谈来源的泛化能力。QNLI 的适配是目标域重新训练，而不是在源任务模型上继续训练。

QEvasion 数据许可 CC BY-NC-ND 4.0，本仓库不再分发原始数据或模型，数据与模型分别从原始页面获取：
https://huggingface.co/datasets/ailsntua/QEvasion
https://huggingface.co/datasets/nyu-mll/glue
https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
