# UCGen · From Chinese requirements to UML use case diagrams

**[简体中文](README.md) | English**

[![CI](https://github.com/ghoulllzZ/ucgen_project/actions/workflows/ci.yml/badge.svg)](https://github.com/ghoulllzZ/ucgen_project/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-168764)](LICENSE)
[![Neuro-Symbolic · Python Rules + clingo ASP](https://img.shields.io/badge/Neuro--Symbolic-Python%20Rules%20%2B%20clingo%20ASP-6741A5)](ucgen/asp_reasoner.py)

UCGen merges multiple LLM drafts into a UML use case diagram, uses symbolic checks and user feedback to resolve disputed relations, and records the evidence behind each decision.

![Final Qwen diagram from Experiment 01, with proportional scaling extending resize](docs/assets/uml_experiment01_qwen.svg)

**Why keep the orange dashed arrow?** In [round 4 of the Qwen run](benchmarks/experiment_01/out_qwen/iter_4), only two of six candidates proposed that proportional scaling extends resizing. [Line 24 of candidate 1](benchmarks/experiment_01/out_qwen/iter_4/candidates/it4_qwen_1.puml#L24) and the preceding comment give a trigger (holding Shift) and an extension point (dragging a control handle). The [validation record](benchmarks/experiment_01/out_qwen/iter_4/validated.json) cites that evidence when accepting the relation.

## 10-second quickstart · No API key

Use Python 3.10+ from the repository root. After installing, run the demo and open `runs/demo/report.html` in a browser.

```bash
pip install -e .
ucgen run --backend mock --no-interactive --req examples/req_graph_editor.txt --out runs/demo
ucgen report runs/demo
```

`MockLLM` generates seeded variants of a graph editor example. The validator reads the [requirements](examples/req_graph_editor.txt). Omit `--no-interactive` to answer questions yourself instead of using defaults. Use a fresh output directory for independent runs because UCGen reloads existing `constraints.json` files.

## Seven-stage workflow

![UCGen end-to-end system workflow diagram](docs/assets/workflow_architecture.png)

> The diagram above illustrates the five conceptual methodology phases from natural-language requirements to a consistent UML use case diagram; in code, this closed loop executes as **seven concrete engineering stages** (prompt building → multi-LLM sampling → static repair & parsing → graph alignment & conflict detection → neuro-symbolic three-state validation → interactive clarification & constraint fusion → convergence check).

<details>
<summary>Expand the 7-stage engineering execution loop (Mermaid)</summary>

```mermaid
flowchart TD
    A["1 · Build prompt from requirements, constraints and conflicts"] --> B["2 · Sample PlantUML candidates"]
    B --> C["3 · Normalize and parse (DiagramIR)"]
    C --> D["4 · Align graphs, pool evidence and detect conflicts"]
    D --> E["5 · Validate in three states (Python + optional clingo)"]
    E --> F["6 · Ask questions and update constraints"]
    F --> G{"7 · Converged or at the round limit?"}
    G -->|"No · constraints.json"| A
    G -->|"Yes"| H["Final PlantUML, run records and optional rendering"]
```

</details>

1. **Multi-model sampling.** The Typer CLI orchestrates seven stages. OpenAI, DeepSeek, Qwen, Doubao and Grok share an OpenAI-compatible adapter. Gemini uses the Google Gen AI SDK. Each model defaults to six samples per round at `T=0.9`. A generation exception triggers a warning and an offline `MockLLM` fallback for that sample only.
2. **Static repair.** The parser hoists inline declarations, normalizes aliases and repairs bare `: include` and `: extend` labels into UML stereotypes. Relations in `DiagramIR` carry candidate provenance and line numbers in the normalized text.
3. **Graph alignment and evidence.** Unicode NFKC and synonym rules normalize names. RapidFuzz matches nodes at a score of 90 or higher, with the standard library’s `difflib.SequenceMatcher` as a fallback. A NetworkX `MultiDiGraph` represents multiple relation types. Each `EdgeKey(src, kind, dst)` groups frequencies, candidate IDs, lines and justifications.
4. **Neuro-symbolic validation.** Python rules and optional clingo answer set programming (ASP) check redundant use cases and extension conditions. Generated programs go to `iter_N/asp/*.lp` even when the solver is unavailable and Python takes over. The `accept / reject / unknown` states route uncertainty to clarification to reduce premature rejection. Unresolved edges are never included automatically.
5. **Clarification and convergence.** Answers update a Pydantic `Constraints` model. UCGen saves it as `constraints.json` and includes it with the conflict summary in the next prompt. A run converges when consecutive retained-edge sets reach Jaccard ≥ 0.98 or no issues remain. The default cap is four rounds, adjustable via `--max-iters`.
6. **Review tools.** The built-in pure Python SVG renderer requires no extra graphics dependencies or Java. `ucgen report` builds a single interactive offline HTML file. `ucgen ui` launches a Streamlit workbench for comparing saved runs and trying new inputs.

## Reproducible benchmarks

### Experiment 01 · Graph editor

Across [three saved runs](benchmarks/experiment_01), **72/72 candidates parsed (100%), 3/3 runs converged in 3–5 rounds, and 232 elements were validated** across all rounds. Recompute the table locally without calling a model.

```bash
ucgen benchmark --dir benchmarks/experiment_01 --format markdown
```

| Run | Backend | Iters | Parsed | Rate | Stop | Jaccard | A/U/R | Conflicts | Questions | Accept/Reject/Unknown | LP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| out_deepseek | deepseek | 5 | 30/30 | 100.00% | converged | 1.0000 | 1/6/7 | 17 | 18 | 75/20/1 | 0 |
| out_openai | openai | 3 | 18/18 | 100.00% | converged | 1.0000 | 1/5/5 | 13 | 13 | 41/17/0 | 0 |
| out_qwen | qwen | 4 | 24/24 | 100.00% | converged | 1.0000 | 1/6/7 | 16 | 17 | 62/15/1 | 0 |

**Reading the table.** A/U/R counts final actors, use cases and relations. Conflicts counts merge conflicts, and LP counts ASP program files. Three-state totals include repeated evaluations of the same element across rounds. The left chart starts Jaccard at zero and then compares consecutive retained-edge sets.

![Experiment 01 showing Jaccard convergence and three-state decision counts for three backends](docs/assets/benchmark_convergence.png)

Parse rate measures syntax handling and convergence measures structural stability. Neither establishes semantic accuracy. Samples keep the configured backend label after fallback, so these records alone cannot establish live API success rates or rank the models.

### ASP inspection · A run that reached its limit

The separate [ASP example](benchmarks/asp_showcase) contains **4 reproducible `.lp` programs and 176 decisions** (135 accept, 7 reject, 34 unknown). It parsed 11/18 candidates and stopped at the three-round limit with Jaccard 0.3000. Open **Validation** in the offline report for programs and evidence. The last command replays the pruning program with `.[asp]` installed.

```bash
ucgen benchmark --dir benchmarks/asp_showcase --format markdown
ucgen report benchmarks/asp_showcase --out runs/asp.html
python -m clingo benchmarks/asp_showcase/iter_1/asp/asp_prune.lp
```

## Offline report and workbench

Rebuild the report below and open `runs/qwen.html`. Switch from **Final diagram** to **Convergence**, **Validation** and **Clarification** to review structural changes, decisions and answers by round.

```bash
ucgen report benchmarks/experiment_01/out_qwen --out runs/qwen.html
```

![Standalone Qwen HTML report with all six use cases and the legend](docs/assets/report_preview.png)

Install the workbench, ASP and development extras. The UI defaults to `http://127.0.0.1:8501`. Choose **Saved Run / Benchmark Explorer** to compare runs or **Live 7-Stage Pipeline Runner** for new input. Live runs use default clarification answers and a temporary workspace.

```bash
pip install -e ".[ui,asp,dev]"
ucgen ui
```

## CLI reference and model setup

| Command | Purpose |
| --- | --- |
| `ucgen run --help` | List sampling, stopping and rendering options. Runs require `--req`. |
| `ucgen inspect runs/demo --verbose` | Review elements, conflicts and evidence. |
| `ucgen inspect runs/demo/iter_1 --json` | Print one round as structured JSON. |
| `ucgen report runs/demo` | Write `report.html` inside the run directory. |
| `ucgen benchmark --format json` | Summarize Experiment 01, the default dataset, as JSON. |
| `ucgen ui --port 8502 --no-browser` | Choose the workbench port and suppress browser launch. |

**Live providers.** Copy [config.yaml.example](config.yaml.example) to `config.yaml` and export the selected provider’s variables from [.env.example](.env.example) into the process environment. For Qwen, set `QWEN_API_KEY`, `QWEN_BASE_URL` and `QWEN_MODEL`. UCGen does not load `.env` automatically. Live runs send the requirements and prompt to the selected provider. Keep credentials out of Git.

```bash
ucgen run --req examples/req_graph_editor.txt --backend qwen --config config.yaml --out runs/qwen-live
```

For joint sampling, configure both providers and replace `--backend qwen` with `--backend multi --models qwen --models deepseek`. Check logs for `fallback to MockLLM` warnings when auditing live calls.

## Architecture and module map

| Module | Responsibility |
| --- | --- |
| [`ucgen/cli.py`](ucgen/cli.py) | Typer commands, options and workbench launch |
| [`ucgen/pipeline.py`](ucgen/pipeline.py) | Sampling, fallback, stopping criteria and final diagram |
| [`ucgen/llm_adapters.py`](ucgen/llm_adapters.py) | Provider configuration, generation and PlantUML extraction |
| [`ucgen/prompt_builder.py`](ucgen/prompt_builder.py) | Requirements, structured constraints and conflict summary |
| [`ucgen/plantuml.py`](ucgen/plantuml.py) | Static repair, parsing and PlantUML export |
| [`ucgen/merge.py`](ucgen/merge.py) | Name alignment, graph merging, evidence and Jaccard |
| [`ucgen/reasoning.py`](ucgen/reasoning.py) | Standalone Python rule engine and relation decisions |
| [`ucgen/asp_reasoner.py`](ucgen/asp_reasoner.py) | Use case pruning, extension checks and ASP export |
| [`ucgen/validator.py`](ucgen/validator.py) | Pipeline decisions, reasons and evidence in three states |
| [`ucgen/interaction.py`](ucgen/interaction.py) | Question generation, answers and constraint updates |
| [`ucgen/svg_render.py`](ucgen/svg_render.py) | Pure Python use case layout and SVG output |
| [`ucgen/report_html.py`](ucgen/report_html.py) | Single-file HTML report with embedded diagrams and evidence |
| [`ucgen/benchmark.py`](ucgen/benchmark.py) | Saved-run aggregation in table, Markdown or JSON format |
| [`ucgen/ui/app.py`](ucgen/ui/app.py) | Streamlit explorer and live runner |

## Repository layout and development

```text
ucgen/                   CLI, pipeline, reasoning, rendering and Streamlit workbench
examples/                Chinese requirement samples
benchmarks/              experiment_01/ + asp_showcase/
docs/assets/             README diagrams, chart and screenshot
tools/                   Showcase asset generator
tests/                   Unit and integration tests
.github/workflows/       GitHub Actions CI
```

With the development extras installed, run the tests and lint checks used in [CI](.github/workflows/ci.yml).

```bash
pytest -q
ruff check ucgen tests tools
```

To rebuild the visuals, install Matplotlib, Pillow and Edge or Chromium. Set `EDGE_PATH` to the browser executable if needed, then run `python -m tools.generate_showcase_assets`.

## License

[MIT](LICENSE) © 2025–2026 ghoulllzZ
