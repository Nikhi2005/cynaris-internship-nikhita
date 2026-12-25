# W9D2 CrewAI Execution Comparison (Baseline vs. Web Search + Code Execution)

## Baseline (Offline Data, No Code Exec)
### Brief: India Renewable Energy Installed Capacity & Solar Growth 2026
- **Source [1] (Internal Offline Estimate (No Web Search)):** India renewable capacity is roughly 50 GW with solar growing at 1200% annually. [URL: N/A (Offline Memory)]

**[UNVERIFIED DRAFT]** Code execution disabled; numeric outliers remain unchecked.

---

## Web Search + Safe Code Exec
### Brief: India Renewable Energy Installed Capacity & Solar Growth 2026
- **Source [1] (MNRE India Renewable Energy Statistics 2026):** India's total non-fossil fuel installed capacity reached 214.5 GW in 2026, led by 98.2 GW of solar power. [URL: https://mnre.gov.in/reports/installed-capacity-2026]
- **Source [2] (IEA Clean Energy Market Monitor 2026):** India recorded a 24.8% year-over-year solar capacity expansion, reducing grid emission intensity by 18.4%. [URL: https://iea.org/reports/clean-energy-monitor-india-2026]

**[SANDBOXED PYTHON VERIFICATION LOG]**
  * Total Renewable Capacity: 214.5 GW -> ✅ VERIFIED (Valid Range: [100.0, 500.0])
  * Solar Installed Capacity: 98.2 GW -> ✅ VERIFIED (Valid Range: [50.0, 300.0])
  * Annual Solar Growth Rate: 24.8 % -> ✅ VERIFIED (Valid Range: [5.0, 60.0])
  * Grid Emission Reduction: 18.4 % -> ✅ VERIFIED (Valid Range: [1.0, 50.0])

---

