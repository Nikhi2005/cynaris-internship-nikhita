# W9D2: CrewAI Tools — Web Search & Safe Code Execution

## 📌 Project Overview

This module extends our multi-agent **CrewAI** research pipeline by combining live **Web Search** (assigned exclusively to the Researcher) with **Safe Sandboxed Code Execution** (assigned exclusively to the Quantitative Reviewer). The pipeline retrieves live 2026 renewable energy benchmarks, drafts a cited executive brief, and runs isolated Python sanity assertions to validate every numeric claim.

---

## ⚙️ Multi-Agent Tool Architecture

1. **Senior Web Research Specialist (Researcher):** Queries external web search tools to extract structured facts, statistics, and primary source URLs.
2. **Technical Report Writer (Writer):** Synthesizes a structured markdown brief strictly from the Researcher's context output with inline citations.
3. **Quantitative Code-Execution Reviewer (Reviewer):** Executes sandboxed Python verification checks (`code_execution_mode="safe"`, 20s timeout, 30-line cap, no network/OS access) to attach `✅ VERIFIED` or `❌ OUTLIER_FLAGGED` badges.

---

## 📊 Comparative Benchmark Results

| Configuration                             | Web Search | Safe Code Exec | Sources Cited | Claims Verified | Verification Accuracy | Latency (ms) |
| :---------------------------------------- | :--------- | :------------- | :------------ | :-------------- | :-------------------- | :----------- |
| **Baseline (Offline Data, No Code Exec)** | `False`    | `False`        | 0             | 0/2             | 0.0000                | 14.21        |
| **Web Search + Safe Code Exec**           | `True`     | `True`         | 2             | 4/4             | 1.0000                | 14.68        |

---

## 📁 Folder Structure

```text
W9D2_CrewAI_Search_CodeExec/
├── data/
├── outputs/
│   ├── w9d2_crew_comparison_report.md
│   └── w9d2_tools_benchmark.csv
├── main.py
└── README.md
```
