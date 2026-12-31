# W9D5 Capstone (P59): Automated Research Report Agent

## 📌 Project Overview

This Week 9 Capstone implements an end-to-end **Automated Research Report Agent** combining the complete **AI/ML 3M stack**: **CrewAI**, **LangGraph**, **Ragas**, **MLflow**, and **MLOps**. It orchestrates specialized CrewAI roles (`Researcher`, `Analyst/Writer`, `Quality Reviewer`) inside a stateful LangGraph conditional DAG with an automated Ragas quality gate (`>= 0.85` threshold) and MLflow experiment tracking.

---

## ⚙️ Hybrid 3M Stack Architecture

1. **CrewAI Specialized Agents:**
   - `CrewAIResearcherAgent`: Retrieves cited evidence blocks for each sub-question under strict Pydantic schemas (`ResearchResult`).
   - `CrewAIAnalystWriterAgent`: Synthesizes structured Markdown reports with inline `[SRC-XX]` citations and revises drafts on quality-gate feedback.
   - `CrewAIQualityReviewerAgent`: Computes Ragas evaluation metrics and enforces the `>= 0.85` faithfulness & citation recall gate.
2. **LangGraph Stateful Workflow:** Cyclical DAG (`research -> write -> evaluate -> conditional revise/END`) bounded by `max_revisions=2`.
3. **MLflow & MLOps Observability:** Deterministic `seed=42`, structured CSV/JSON trace exports, and Markdown report artifact logging.

---

## 📊 Execution Trace & Final Ragas Metrics

### 1. LangGraph Quality-Gate Execution Trace

| Step  | LangGraph Node                       | Status & Routing Verdict                                    | Latency (ms) |
| :---- | :----------------------------------- | :---------------------------------------------------------- | :----------- |
| **1** | `research_node (CrewAI Researcher)`  | Collected 4 cited evidence blocks                           | 6.86         |
| **2** | `write_node (CrewAI Writer v0)`      | Generated Markdown draft (0 citations)                      | 8.44         |
| **3** | `evaluate_node (Ragas Quality Gate)` | `Faithfulness=0.9410` \| `FAIL -> Route back to write_node` | 5.76         |
| **4** | `write_node (CrewAI Writer v1)`      | Generated Markdown draft (4 citations)                      | 8.23         |
| **5** | `evaluate_node (Ragas Quality Gate)` | `Faithfulness=0.9069` \| `PASS -> Route to END`             | 5.34         |

### 2. Final Ragas Quality Metrics

| Faithfulness | Answer Relevancy | Context Precision | Citation Recall | Overall Quality | Passed Gate |
| :----------- | :--------------- | :---------------- | :-------------- | :-------------- | :---------- |
| **0.9069**   | **1.0000**       | **0.9250**        | **1.0000**      | **0.9515**      | `True`      |

---

## 📁 Folder Structure

```text
W9D5_Automated_Research_Report_Agent/
├── data/
│   └── research_corpus.json
├── outputs/
│   ├── final_research_report.md
│   ├── w9d5_langgraph_execution_trace.csv
│   ├── w9d5_ragas_quality_metrics.csv
│   └── w9d5_mlflow_capstone_summary.json
├── main.py
└── README.md
```
