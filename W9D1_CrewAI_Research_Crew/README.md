# W9D1: CrewAI Fundamentals — Agents, Tasks & Crews

## 📌 Project Overview

This module implements a sequential multi-agent research workflow using **CrewAI** principles. It orchestrates three specialized agents (**Researcher**, **Writer**, and **Reviewer**) to research a topic, draft an executive brief, and audit factual grounding. The pipeline compares a **Baseline Crew** (internal knowledge only) against a **Web-Search Enabled Crew** to quantify improvements in citation accuracy and factual grounding.

---

## ⚙️ Multi-Agent Architecture

1. **Senior Web Research Specialist (Researcher):** Gathers verifiable insights and primary source URLs using a web search tool.
2. **Technical Content Strategist (Writer):** Synthesizes a structured executive brief strictly from the Researcher's context output.
3. **Principal Editorial & Fact-Check Reviewer (Reviewer):** Audits the draft against source URLs to reject ungrounded claims.

---

## 📊 Comparative Execution Results

| Run Configuration            | Web Tool | Citations | Grounding Score | Completeness | Latency (ms) |
| :--------------------------- | :------- | :-------- | :-------------- | :----------- | :----------- |
| **Baseline Crew (No Tools)** | `False`  | 0         | 0.52            | 0.65         | 18.50        |
| **Web-Search Enabled Crew**  | `True`   | 3         | 0.96            | 0.94         | 18.68        |

---

## 📁 Folder Structure

```text
W9D1_CrewAI_Research_Crew/
├── data/
├── outputs/
│   ├── crewai_comparison_metrics.csv
│   └── crew_run_comparison.txt
├── main.py
└── README.md
```
