# UCGen · 从中文需求到 UML 用例图

**简体中文 | [English](README.en.md)**

[![CI](https://github.com/ghoulllzZ/ucgen_project/actions/workflows/ci.yml/badge.svg)](https://github.com/ghoulllzZ/ucgen_project/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-168764)](LICENSE)
[![Neuro-Symbolic · Python Rules + clingo ASP](https://img.shields.io/badge/Neuro--Symbolic-Python%20Rules%20%2B%20clingo%20ASP-6741A5)](ucgen/asp_reasoner.py)

UCGen 从多份大模型候选图中合并 UML 用例，结合符号规则和用户澄清决定保留哪些关系，并为每轮判断留下可追溯的证据。

![实验 01 的 Qwen 最终用例图，等比例缩放扩展调整图形尺寸](docs/assets/uml_experiment01_qwen.svg)

**为什么保留这条橙色虚线？** 在 [Qwen 第 4 轮](benchmarks/experiment_01/out_qwen/iter_4)中，只有 6 份候选里的 2 份提出「等比例缩放」扩展「调整图形尺寸」。[候选 1 的第 24 行](benchmarks/experiment_01/out_qwen/iter_4/candidates/it4_qwen_1.puml#L24)及其上一行注释给出了触发条件（按住 Shift）和扩展点（拖拽控制点时）。[验证记录](benchmarks/experiment_01/out_qwen/iter_4/validated.json)据此接受了这条低频关系。

## 10 秒上手 · 无需 API 密钥

在仓库根目录使用 Python 3.10+。安装后，运行示例并用浏览器打开 `runs/demo/report.html`。

```bash
pip install -e .
ucgen run --backend mock --no-interactive --req examples/req_graph_editor.txt --out runs/demo
ucgen report runs/demo
```

`MockLLM` 按随机种子生成图形编辑器领域的候选，验证器读取 [需求文本](examples/req_graph_editor.txt)。`--no-interactive` 采用默认回答。去掉此参数即可逐题澄清。每次独立实验请换一个输出目录，避免复用已有的 `constraints.json`。

## 七阶段工作流

![UCGen 系统整体工作流程图](docs/assets/workflow_architecture.png)

> 上图展示了系统从自然语言需求出发的 5 个核心方法论阶段；在工程代码中，该闭环细化为以下 **7 个执行步骤**（提示词构建 → 多模型采样 → 静态修复解析 → 图对齐与冲突检测 → 神经符号三态验证 → 交互澄清与约束融合 → 收敛判定）。

<details>
<summary>展开查看工程实现 7 步执行闭环（Mermaid）</summary>

```mermaid
flowchart TD
    A["1 · 需求、约束与上轮冲突 → 提示词"] --> B["2 · 多次采样 PlantUML"]
    B --> C["3 · 静态修复与解析 (DiagramIR)"]
    C --> D["4 · 对齐图元素、合并证据、发现冲突"]
    D --> E["5 · 三态验证 (Python + 可选 clingo)"]
    E --> F["6 · 澄清问题与约束更新"]
    F --> G{"7 · 已收敛或达到轮次上限？"}
    G -->|"否 · constraints.json"| A
    G -->|"是"| H["最终 PlantUML、运行记录与可选渲染"]
```

</details>

1. **多模型采样。** Typer CLI 编排七阶段循环。六个后端中，OpenAI、DeepSeek、Qwen、Doubao 和 Grok 共用 OpenAI 兼容适配器，Gemini 使用 Google Gen AI SDK。默认每个模型每轮采样 6 次，温度 `T=0.9`。单次生成抛出异常时，仅该样本自动回退到离线 `MockLLM` 并记录警告。
2. **静态修复。** 解析器将关系中的内联声明前置，统一别名，把裸写的 `: include` 和 `: extend` 修成 UML 构造型。解析后的 `DiagramIR` 为关系记录候选来源和规范化文本行号。
3. **图对齐与证据合并。** 用 Unicode NFKC 和同义词规则统一名称，再以 RapidFuzz 相似度 ≥ 90 对齐节点。库不可用时回退到标准库 `difflib.SequenceMatcher`。NetworkX `MultiDiGraph` 表示多种关系，`EdgeKey(src, kind, dst)` 聚合支持频次、候选 ID、行号与说明。
4. **神经符号验证。** Python 规则和可选的 clingo 答案集编程（ASP）检查用例冗余与扩展条件。生成的逻辑程序按轮写入 `iter_N/asp/*.lp`，缺少求解器时由 Python 规则接手。`accept / reject / unknown` 将证据不足的情况交给澄清环节，减少误删。未决边不会自动进入最终图。
5. **交互收敛。** 用户回答写入 Pydantic `Constraints`，序列化为 `constraints.json`，连同冲突摘要进入下一轮提示词。相邻两轮保留边集合的 Jaccard 相似度 ≥ 0.98，或没有未决项时，流程判定收敛。默认最多 4 轮，可用 `--max-iters` 调整。
6. **结果复核。** 内置纯 Python SVG 渲染器无需额外绘图库或 Java。`ucgen report` 生成可离线交互的单文件 HTML，`ucgen ui` 启动 Streamlit 工作台，用于比较历史实验和运行新需求。

## 可复现基准

### 实验 01 · 图形编辑器

[三组存档](benchmarks/experiment_01)共 **72/72 份候选解析成功（100%），3/3 组在 3–5 轮内收敛，累计验证 232 个元素**。以下命令从本地运行记录重算统计，无需请求模型。

```bash
ucgen benchmark --dir benchmarks/experiment_01 --format markdown
```

| Run | Backend | Iters | Parsed | Rate | Stop | Jaccard | A/U/R | Conflicts | Questions | Accept/Reject/Unknown | LP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| out_deepseek | deepseek | 5 | 30/30 | 100.00% | converged | 1.0000 | 1/6/7 | 17 | 18 | 75/20/1 | 0 |
| out_openai | openai | 3 | 18/18 | 100.00% | converged | 1.0000 | 1/5/5 | 13 | 13 | 41/17/0 | 0 |
| out_qwen | qwen | 4 | 24/24 | 100.00% | converged | 1.0000 | 1/6/7 | 16 | 17 | 62/15/1 | 0 |

**读表。** A/U/R 表示最终参与者、用例和关系的数量。Conflicts 统计合并冲突，LP 统计 ASP 程序文件。三态决策跨轮累加，同一元素可能被多次验证。下图左侧首轮 Jaccard 记为 0，后续各点比较相邻两轮的保留边。

![实验 01 的三组 Jaccard 收敛曲线与三态验证计数](docs/assets/benchmark_convergence.png)

解析率衡量语法可处理性，收敛衡量结构稳定性。两者都不能证明语义正确。存档按配置的后端标记样本，回退样本沿用该标记，无法仅凭此表判断真实 API 调用成功率或模型优劣。

### ASP 复核 · 未收敛案例

[独立的 ASP 示例](benchmarks/asp_showcase)保存了 **4 份可复现的 `.lp` 程序和 176 次三态判断**（135 次接受、7 次拒绝、34 次未决）。该案例解析成功 11/18，第 3 轮达到上限，最终 Jaccard 为 0.3000。在离线报告的 **Validation** 页签查看程序和证据。安装 `.[asp]` 后可用最后一条命令重放剪枝程序。

```bash
ucgen benchmark --dir benchmarks/asp_showcase --format markdown
ucgen report benchmarks/asp_showcase --out runs/asp.html
python -m clingo benchmarks/asp_showcase/iter_1/asp/asp_prune.lp
```

## 离线报告与工作台

使用下列命令重建截图中的报告。打开 `runs/qwen.html`，从 **Final diagram** 切换到 **Convergence**、**Validation** 和 **Clarification**，逐轮查看图结构变化、判定依据和问答。

```bash
ucgen report benchmarks/experiment_01/out_qwen --out runs/qwen.html
```

![Qwen 独立 HTML 报告，最终图含 6 个用例和图例](docs/assets/report_preview.png)

安装工作台、ASP 和开发依赖后，访问默认地址 `http://127.0.0.1:8501`。选择 **Saved Run / Benchmark Explorer** 比较存档，或用 **Live 7-Stage Pipeline Runner** 运行新输入。实时模式使用默认澄清回答，工作目录为临时目录。

```bash
pip install -e ".[ui,asp,dev]"
ucgen ui
```

## CLI 参考与模型配置

| 命令 | 用途 |
| --- | --- |
| `ucgen run --help` | 查看采样、收敛和渲染选项。运行时必须提供 `--req`。 |
| `ucgen inspect runs/demo --verbose` | 查看图元素、冲突和证据。 |
| `ucgen inspect runs/demo/iter_1 --json` | 导出单轮结构化摘要。 |
| `ucgen report runs/demo` | 在运行目录中生成 `report.html`。 |
| `ucgen benchmark --format json` | 以 JSON 汇总默认的实验 01。 |
| `ucgen ui --port 8502 --no-browser` | 指定工作台端口，启动时不打开浏览器。 |

**在线模型。** 将 [config.yaml.example](config.yaml.example) 复制为 `config.yaml`，再按 [.env.example](.env.example) 将所选后端的变量导入当前进程。以 Qwen 为例，需设置 `QWEN_API_KEY`、`QWEN_BASE_URL` 和 `QWEN_MODEL`。程序不会自动加载 `.env`。在线模式会将需求和提示词发给所选服务商，请勿提交密钥。

```bash
ucgen run --req examples/req_graph_editor.txt --backend qwen --config config.yaml --out runs/qwen-live
```

联合采样可将 `--backend qwen` 替换为 `--backend multi --models qwen --models deepseek`，并配置两个后端。复核在线调用时检查日志中的 `fallback to MockLLM` 警告。

## 架构与模块索引

| 模块 | 职责 |
| --- | --- |
| [`ucgen/cli.py`](ucgen/cli.py) | Typer 命令、参数和工作台启动 |
| [`ucgen/pipeline.py`](ucgen/pipeline.py) | 多轮采样、回退、停止条件与最终图 |
| [`ucgen/llm_adapters.py`](ucgen/llm_adapters.py) | 服务商配置、模型调用与 PlantUML 提取 |
| [`ucgen/prompt_builder.py`](ucgen/prompt_builder.py) | 组合需求、结构化约束与冲突摘要 |
| [`ucgen/plantuml.py`](ucgen/plantuml.py) | 静态修复、解析与 PlantUML 输出 |
| [`ucgen/merge.py`](ucgen/merge.py) | 名称对齐、图合并、证据与 Jaccard 计算 |
| [`ucgen/reasoning.py`](ucgen/reasoning.py) | 独立的 Python 规则引擎与关系判定 |
| [`ucgen/asp_reasoner.py`](ucgen/asp_reasoner.py) | 用例剪枝、扩展因果校验与 ASP 程序导出 |
| [`ucgen/validator.py`](ucgen/validator.py) | 流水线的三态判定、理由与证据 |
| [`ucgen/interaction.py`](ucgen/interaction.py) | 生成问题、收集回答并更新约束 |
| [`ucgen/svg_render.py`](ucgen/svg_render.py) | 纯 Python 用例图布局与 SVG 输出 |
| [`ucgen/report_html.py`](ucgen/report_html.py) | 嵌入图表和证据的单文件 HTML 报告 |
| [`ucgen/benchmark.py`](ucgen/benchmark.py) | 汇总存档并输出表格、Markdown 或 JSON |
| [`ucgen/ui/app.py`](ucgen/ui/app.py) | Streamlit 实验浏览与实时运行 |

## 目录与开发

```text
ucgen/                   CLI、流水线、推理、渲染与 Streamlit 工作台
examples/                中文需求样例
benchmarks/              experiment_01/ + asp_showcase/
docs/assets/             README 图表与截图
tools/                   展示素材生成脚本
tests/                   单元测试与集成测试
.github/workflows/       GitHub Actions CI
```

安装上文的开发依赖后，可在本地运行与 [CI](.github/workflows/ci.yml) 对应的测试和静态检查。

```bash
pytest -q
ruff check ucgen tests tools
```

重建展示素材需要 Matplotlib、Pillow 和 Edge 或 Chromium。必要时通过 `EDGE_PATH` 指定浏览器路径，然后运行 `python -m tools.generate_showcase_assets`。

## 许可证

[MIT](LICENSE) © 2025–2026 ghoulllzZ
