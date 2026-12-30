# W9D3: Building a Research Crew — Multi-Agent Pipeline

## 📌 Project Overview

This module implements an end-to-end **Multi-Agent Research Pipeline** (`Researcher -> Writer -> Reviewer`) that investigates a complex domain topic across **3 structured sub-questions**. Using explicit JSON-to-Markdown context chaining (`context=[research_task, write_task]`), the pipeline evaluates an **Offline Baseline** run against a **Web-Search Enabled** run across citation coverage, faithfulness, completeness, and execution latency.

---

## ⚙️ Multi-Agent Pipeline Architecture

1. **Senior Web Research Specialist (Researcher):** Queries web sources per sub-question and outputs structured JSON containing summaries and primary source URLs.
2. **Technical Report Writer (Writer):** Consumes the Researcher's JSON output to draft a cohesive Markdown report complete with an indexed **Table of Citations**.
3. **Principal Editorial Reviewer (Reviewer):** Cross-checks both the raw JSON evidence and final Markdown report to verify citation coverage and flag ungrounded claims.

---

## 📊 Comparative Benchmark Results

| Pipeline Mode                   | Search Enabled | Citations | Citation Coverage | Faithfulness | Completeness | Latency (ms) |
| :------------------------------ | :------------- | :-------- | :---------------- | :----------- | :----------- | :----------- |
| **Offline Baseline Pipeline**   | `False`        | 0         | 0.0000            | 0.6800       | 0.7200       | 16.43        |
| **Web-Search Enabled Pipeline** | `True`         | 6         | 1.0000            | 0.9450       | 1.0000       | 17.24        |

---

## 📁 Folder Structure

```text
W9D3_Research_Crew_Pipeline/
├── data/
├── outputs/
│   ├── w9d3_final_research_report.md
│   ├── w9d3_pipeline_output.json
│   └── w9d3_research_crew_metrics.csv
├── main.py
└── README.md
```
