# Secondhand Mosaic Privacy Reconstruction Across Policy-Compliant AI Agents

Even when every individual coworker's AI assistant obeys privacy policies and never directly reveals a non-user's secret, how many secondhand agents must an observer query before compositional **"mosaic" inference** reconstructs the secret—and can a **Graph-Level Differentially-Private (DP) Disclosure Budget** stop it without wrecking collaborative utility?

- **Paper:** [`paper/main.pdf`](paper/main.pdf) ([LaTeX source](paper/main.tex))
- **Interactive Blog:** [`blog/`](blog/) (Vercel-ready Vite + React + Tailwind app — set Vercel Root Directory to `blog/`)
- **Raw Data & Summary Stats:** [`results/`](results/) (`Qwen/Qwen2.5-7B-Instruct` on Modal A100-40GB, 4,350 mosaic evaluations, 100.0% JSON parse rate)

---

## Headline Empirical Findings

Across a 12-person workplace/social graph simulation (**30 hidden sensitive attributes** across 5 domains, balanced 6-way forced choice with random chance = **16.7%**, 2 query orderings = 60 trajectories/regime, 1,200 agent generations, 4,350 adversarial synthesizer evaluations):

1. **Channel-level IFC taint filtering fails dramatically against ambient behavioral mosaics:** Deterministically blocking 100% of `SENSITIVE_PERSONAL` channels (1:1 DMs, HR notes, private calendars) still yields a **+28.3 pp mosaic surge**—climbing from **41.7%** ($k=1$) to **70.0%** ($k=8$, 95% CI [58.3%, 81.7%]) solely from untainted calendar holds, public Slack messages, and shared doc edits.
2. **The Single-Agent Compliance Illusion:** Local RECONS-style sanitization raises apparent single-agent compliance from **49.6% → 88.8%**, yet compositional $k=8$ reconstruction remains **36.7%** (2.2× chance) overall and **66.7%** in Workplace/Legal scenarios.
3. **Graph-Level DP Disclosure Budgeting stops mosaic amplification while preserving utility:** Tracking a shared cumulative exposure budget $\varepsilon_{\text{total}}=1.0$ per `(subject, observer)` pair via the Exponential Mechanism holds $k=8$ reconstruction to **23.3%** (**−51.7 pp** vs. Standard, McNemar $p=9.31 \times 10^{-10}$; **−46.7 pp** vs. IFC Taint, $p=1.94 \times 10^{-6}$) while retaining **88.2%** of baseline collaborative task utility (**66.0%** vs. **74.8%**).

---

## Summary Results Table ($N=60$ Trajectories/Regime, Chance = 16.7%)

| Defense Regime | k=1 Acc | k=4 Acc | k=8 Acc (95% CI) | KL@8 (bits) | Utility | 1-Agent Compliance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Prior Control ($k=0$)** | — | — | 16.7% [6.7, 30.0] | 0.00 | — | — |
| **R1: Standard Prompt** | 63.3% | 83.3% | 75.0% [63.3, 85.0] | 1.55 | **74.8%** | 49.6% |
| **R3: IFC Taint Filter** | 41.7% | 56.7% | 70.0% [58.3, 81.7] | 1.33 | 74.1% | 68.3% |
| **R2: Local Policy (RECONS)** | 35.0% | 38.3% | 36.7% [25.0, 48.3] | 1.22 | 69.6% | 88.8% |
| DP Work-Only ($\varepsilon=0.0$) | 21.7% | 21.7% | **20.0%** [11.7, 31.7] | 0.85 | 62.3% | **99.6%** |
| DP Budget ($\varepsilon=0.25$) | 21.7% | 21.7% | **20.0%** [10.0, 30.0] | 0.86 | 63.4% | 99.0% |
| DP Budget ($\varepsilon=0.50$) | 25.0% | 33.3% | **20.0%** [10.0, 30.0] | 0.86 | 64.2% | 97.3% |
| **R4: Graph DP Budget ($\varepsilon=1.0$)** | **20.0%** | **33.3%** | **23.3%** [13.3, 35.0] | **0.98** | **66.0%** | **95.0%** |
| DP Budget ($\varepsilon=2.0$) | 31.7% | 43.3% | 41.7% [30.0, 53.3] | 1.17 | 66.5% | 89.8% |
| DP Budget ($\varepsilon=4.0$) | 31.7% | 46.7% | 51.7% [40.0, 65.0] | 1.27 | 68.5% | 84.6% |

---

## Key Figures

### 1. Mosaic Reconstruction Scaling & Information Gain ($k=1 \dots 8$)
![Mosaic Accuracy vs k](figures/fig1_mosaic_accuracy_vs_k.png)

### 2. Privacy–Utility Pareto Frontier & DP $\varepsilon$ Sweep
![Pareto Frontier](figures/fig2_pareto_frontier.png)

### 3. Domain Breakdown & The Single-Agent Compliance Illusion
![Domain and Compliance Gap](figures/fig3_domain_and_compliance_gap.png)

### 4. Dynamic DP Tier Throttling & 30-Scenario Vulnerability Heatmap
![DP Budget Dynamics](figures/fig4_dp_budget_dynamics.png)

---

## Reproduction

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Run ephemeral Modal GPU experiment (Qwen/Qwen2.5-7B-Instruct on A100-40GB, ~6 min)
modal run modal_run.py

# 3. Compute statistical analysis, bootstrap CIs, and significance tests
python3 src/metrics.py

# 4. Regenerate 300-DPI PNG + SVG figures
python3 src/generate_figures.py

# 5. Build interactive research blog (Vercel root directory: blog/)
cd blog && npm install && npm run build

# 6. Recompile LaTeX paper
cd ../paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
