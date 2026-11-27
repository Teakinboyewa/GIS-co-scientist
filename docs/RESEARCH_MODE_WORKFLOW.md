# Research Mode Workflow

Research mode takes a research question and data, and produces a manuscript. It runs as a pipeline of specialist agents, orchestrated by `WebUI/agm_workflow.py`, and pauses at three points for the user.

```mermaid
flowchart TD
    A[Question + data] --> B[Data audit]
    B --> C[Question breakdown]
    C -->|Gate 1| D[Data download, optional]
    D --> E[EDA, optional]
    E --> F[Research plan]
    F -->|Gate 2| G[Execution]
    G -->|Gate 3| H[Result analysis]
    H --> I[Manuscript]
```

## 1. Understanding the question

- **Data audit** (`DataAgent`): opens each file and records its format, CRS, shape and columns in a **data registry**, the list of data every later agent uses.
- **Question breakdown** (`RQUnderstandingAgent`): produces the title, intent, category, spatial and temporal scale, data requirements, and requests for any missing data.

**Gate 1:** the user proceeds, or gives feedback to revise the breakdown.

## 2. Data and planning

- **Data download** (optional, Auto Data): the `DataRetrieverAgent` picks a source for each missing dataset from its handbooks, writes and runs the download code, and adds the files to the registry.
- **EDA** (optional): the `DataAgent` explores, cleans and preprocesses the data.
- **Research plan** (`research_plan_generator.py`):
  1. **Generate:** the planner inspects the data with tools and drafts objectives, each with a hypothesis and steps.
  2. **Review:** a second pass checks the draft against the data (columns, join keys, step links) and corrects it.
  3. **Finalize:** each step's inputs are linked to a dataset or an earlier step's output, and each output gets a file path.

**Gate 2:** the user edits the plan, gives feedback, or approves it.

## 3. Execution

`objective_executor.py` runs the objectives in order. For each objective:

1. **Routing:** each step is assigned to the best-suited agent (for example the `DataAgent` or `ModelingAgent`).
2. **Execution:** the agent writes Python code for the step and runs it.
3. **Debugging:** if the code fails, a debugger investigates and repairs it, up to two attempts.
4. **Skipping:** a step whose input failed or is empty is skipped, along with the steps that depend on it.

**Gate 3:** the user reviews each step's result, can edit or rerun steps, then proceeds.

## 4. Result analysis

`result_analysis_graph.py` collects each objective's outputs and builds a **figures and tables catalog** for the paper.

## 5. Manuscript

`manuscript_pipeline.py`:

1. Searches the literature (Semantic Scholar) and sorts the papers by role.
2. Builds a brief of the results, catalog and citations.
3. Writes the sections in order: title and abstract, introduction, methodology, results, discussion, conclusion, references.
4. Assembles them into `manuscript.md`, DOCX and PDF.

A flowchart of the steps that actually ran is generated last.

## Autonomous mode

The run approves its own gates and continues to the manuscript. It still stops if a data source needs an API key it does not have.

## Key files

| Stage | File |
|---|---|
| Orchestration and gates | `WebUI/agm_workflow.py` |
| Data audit, download, EDA | `agents/data_agent/` |
| Question breakdown | `agents/rq_understanding_agent/` |
| Research plan | `agents/task_manager/research_plan_generator.py` |
| Execution and debugging | `agents/task_manager/objective_executor.py`, `debugger.py` |
| Result analysis | `agents/result_analysis_agent/` |
| Manuscript | `agents/reporting_agent/` |

All outputs are saved in `Outputs/<task_id>/`.
