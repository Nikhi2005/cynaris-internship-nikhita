# W9D4: CrewAI + LangChain — Hybrid Agent Systems

## 📌 Project Overview

This module implements a **Hybrid Agent System** combining **CrewAI** high-level orchestration with **LangChain** composable runnables. It verifies three core architectural components:

1. **LCEL Chain (`PromptTemplate -> Ollama LLM -> OutputParser`):** Tested across 5 domain concept inputs with strict schema validation.
2. **Stateful Conversation Buffer Memory (`k=5`):** Verified across 5 consecutive dialogue turns to confirm multi-turn context retention.
3. **ReAct Two-Tool Agent (`WebSearch + SafeCalculator`):** Evaluated across 3 multi-step reasoning tasks combining grounded retrieval with AST-safe arithmetic calculation.

---

## 📊 Experimental Benchmark Results

### 1. LCEL Chain (5-Input Schema Validation)

| Input ID   | Topic                    | Category          | Schema Valid | Latency (ms) |
| :--------- | :----------------------- | :---------------- | :----------- | :----------- |
| **LCEL_1** | LCEL Pipeline            | Architecture      | `True`       | 8.41         |
| **LCEL_2** | ConversationBufferMemory | Memory            | `True`       | 8.40         |
| **LCEL_3** | ReAct Pattern            | Agentic Reasoning | `True`       | 8.40         |
| **LCEL_4** | CrewAI Hybrid            | Orchestration     | `True`       | 8.40         |
| **LCEL_5** | OutputParser             | Validation        | `True`       | 8.40         |

### 2. ReAct Two-Tool Agent (3 Multi-Step Tasks)

| Task ID | Tools Invoked             | Calculated Value | Latency (ms) |
| :------ | :------------------------ | :--------------- | :----------- |
| **T1**  | `WebSearch -> Calculator` | `45.7809%`       | 11.66        |
| **T2**  | `WebSearch -> Calculator` | `$1332.0`        | 11.53        |
| **T3**  | `WebSearch -> Calculator` | `288.0`          | 11.51        |

---

## 📁 Folder Structure

```text
W9D4_CrewAI_LangChain_Hybrid/
├── data/
├── outputs/
│   ├── w9d4_lcel_5inputs.csv
│   ├── w9d4_memory_5turns.csv
│   └── w9d4_react_agent_tasks.csv
├── main.py
└── README.md
```
