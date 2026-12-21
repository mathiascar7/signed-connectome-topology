# Higher-Order Topological Signatures in Functional Connectomes

This repository contains an empirical audit of signed functional-connectivity edges and a set of 1,000 higher-order, ROI-level topological invariants for distinguishing ADHD from neurotypical controls.

The full labeled audit covers **1,213 participants** (**382 controls**, **831 ADHD**) and **19,900 unique edges** among 200 cortical regions of interest (ROIs). Across five topological operator families, the audit reports **727 BH-FDR-significant invariants** at $q < 0.05$, compared with zero significant raw edges, and a mean out-of-fold ROC-AUC of **0.7164** in nested cross-validation.

> **Dataset note:** [`sample_connectomes.csv`](sample_connectomes.csv) is a 20-participant sample with 19,900 edge columns and a participant identifier. It is not the full labeled analysis cohort and does not include an outcome column. Cohort-level statistics and model results below refer to the full audit artifacts.

[![Explore the interactive risk-score demo](https://img.shields.io/badge/Explore-Interactive%20risk--score%20demo-3157a4?style=for-the-badge)](https://mathiascar7.github.io/signed-connectome-topology/)

**Interactive explainer:** [Launch the GitHub Pages demo](https://mathiascar7.github.io/signed-connectome-topology/) or [view its source](docs/index.html).

## Contents

- [Study overview](#study-overview)
- [Repository contents](#repository-contents)
- [Baseline edge-space audit](#baseline-edge-space-audit)
- [Mathematical formulation and topological mechanisms](#mathematical-formulation-and-topological-mechanisms)
- [Statistical and information-theoretic results](#statistical-and-information-theoretic-results)
- [Nested cross-validation architecture](#nested-cross-validation-architecture)
- [Interactive LINEAR_META_RISK_SCORE demo](https://mathiascar7.github.io/signed-connectome-topology/)
- [Reproducibility artifacts](#reproducibility-artifacts)
- [Repository metadata](#repository-metadata)

## Study overview

Each participant is represented by a signed functional-connectivity matrix over 200 cortical ROIs. Its 19,900 unique off-diagonal upper-triangular Pearson correlations form the raw edge feature space. The V16 audit evaluates five operators at every ROI, yielding 1,000 topological invariants:

| Operator family | Network interpretation |
| :--- | :--- |
| **Frustration** | Signed triadic consistency and frustrated local circuits |
| **Inhibitory** | Inhibitory signed-load structure |
| **Antagonism** | Antagonistic signed interactions |
| **DeadEndCrash** | Directional signal arrival without effective onward transmission |
| **Deceleration** | Attenuated hub propagation and lower-weight multi-hop routing |

The baseline audit characterizes the raw-edge signal and its geometry. The topological audit then tests whether higher-order, localized network summaries expose cohort structure that is not apparent in first-order mean connectomes or individual edges.

## Repository contents

| Path | Description |
| :--- | :--- |
| [`sample_connectomes.csv`](sample_connectomes.csv) | 20-participant sample of 19,900 functional-connectivity edge features |
| [`data_audit/`](data_audit/) | Six baseline figures auditing raw edges, signed networks, spectral structure, and linear classification |
| [`topology_visualizations/`](topology_visualizations/) | Five figures illustrating mean-connectome overlap and proposed biophysical mechanisms |
| [`features_audit/`](features_audit/) | Six quantitative figures, two audit tables, and a machine-readable audit summary |
| [`docs/index.html`](docs/index.html) | Self-contained interactive explainer for `LINEAR_META_RISK_SCORE` and state-conditioned topology |

## Baseline edge-space audit

The baseline figures show the raw correlation-edge landscape before topological feature extraction. The full-cohort audit reports a mean edge shift of $|\Delta r| = 0.0021$ against a mean edge standard deviation of 0.0413, with no raw edge surviving Bonferroni or BH-FDR correction. Raw-edge classification is correspondingly limited: the best single edge reaches ROC-AUC 0.5704, and flat L2 logistic regression reaches 0.5381.

### Figure 1 — Univariate signal and noise

![Raw connectome means, edge-level signal-to-noise ratio, and univariate effect-size distribution](data_audit/01_univariate_collapse_and_snr.png)

*Control and ADHD mean connectomes are highly similar. The edge-level noise floor is 19.7 times the mean shift, and none of the 19,900 individual edges survives multiple-testing correction.*

### Figure 2 — Spectral structure and Marchenko–Pastur comparison

![Subject-level eigenspectrum, covariance spectrum versus Marchenko–Pastur bulk, and cumulative PCA variance](data_audit/02_spectral_and_marchenko_pastur.png)

*The subject-level leading eigenvalue is 2.00 ± 0.02, with a participation ratio of 142.2 ± 4.8 out of 200. Ninety covariance modes exceed the estimated noise edge; the top 10 and top 100 PCs explain 2.5% and 16.3% of variance, respectively.*

### Figure 3 — Manifold overlap and subject idiosyncrasy

![Pairwise subject similarity, distance concentration, and raw edge-space projection](data_audit/03_manifold_overlap_and_idiosyncrasy.png)

*Pairwise subject correlation averages r = 0.161 (R² = 0.026); Euclidean distances in 19,900-dimensional edge space have a contrast ratio of 0.1577 SD. The first two unsupervised PCs explain 0.51% and 0.33% of variance.*

### Figure 4 — Signed cancellation and global frustration

![Unsigned and signed node strength, signed-edge cancellation, and global triadic frustration](data_audit/04_signed_cancellation_and_spinglass.png)

*Unsigned node strength averages 6.92, compared with net signed strength of 0.89, corresponding to 87.1% magnitude cancellation (node-strength r = −0.118). The negative-edge fraction is 47.38%; global frustration is 48.93% ± 0.53% in controls and 48.81% ± 0.38% in ADHD, against a sign-shuffled null of 50.00% ± 0.04%.*

### Figure 5 — Hub topology and degree heterogeneity

![Excitatory and inhibitory node strength across ROIs and hub strength versus subject-level volatility](data_audit/05_hub_topology_and_degree_heterogeneity.png)

*Node-level excitatory and inhibitory strength are compared across all 200 ROIs. Hub strength is positively associated with inter-subject volatility (r = 0.376).*

### Figure 6 — Information and raw-edge classification benchmarks

![Edge-wise mutual information and ROC-AUC benchmarks for raw and topological features](data_audit/06_information_theoretic_and_linear_ceiling.png)

*Mean edge-wise mutual information with ADHD outcome is 0.00525 nats versus a null value of 0.00476 nats. ROC-AUC benchmarks are 0.5704 for the best single edge, 0.5381 for flat L2 logistic regression, and 0.7164 for the V16 signed-graph hybrid under 5-fold nested cross-validation.*

## Mathematical formulation and topological mechanisms

For each participant, let the signed functional connectome be $W \in \mathbb{R}^{200 \times 200}$, with $W_{ii}=0$, and let $N=200$. Decompose each edge into positive and negative magnitudes:

$$
W_{ij}^{+} = \max(W_{ij}, 0), \qquad W_{ij}^{-} = \max(-W_{ij}, 0).
$$

### Figure 7 — Mean-connectome overlap

![Control and ADHD mean connectivity matrices with overlapping edge-weight distributions](topology_visualizations/fig01_mean_connectomes_overlap.png)

*Panels A and B show the 200 × 200 group-mean functional-connectivity matrices; Panel C compares their edge-weight densities. The mean absolute edge difference (|Δr| = 0.0021) and maximum absolute difference (0.0154) show the overlap that motivates higher-order feature extraction.*

Here, $W_{ij}^{+}$ and $W_{ij}^{-}$ represent positive and negative functional coupling magnitudes, respectively. The V16 operators summarize local signed organization and directional routing around each ROI, capturing circuit properties that cannot be recovered from any single edge alone.

### 1. Triadic Frustration (Fᵢ)

Signed triangle phase-conflict density:

$$
F_i = \frac{1}{\binom{N-1}{2}} \sum_{j < k,\; j,k \neq i} \mathbb{I}\!\left(W_{ij} W_{jk} W_{ki} < 0\right) \left(|W_{ij} W_{jk} W_{ki}|\right)^{1/3}
$$

Frustration quantifies local phase conflict in signed microcircuits by measuring the density and strength of inconsistent signed triangles incident on ROI $i$. Its consistent reduction in ADHD (d < 0 across all 200 ROIs) reflects loss of structured triadic coordination, a higher-order property that is not represented by individual edge weights.

### Figure 8 — Triadic frustration

![Balanced and frustrated signed microcircuit schematics](topology_visualizations/fig02_mechanism_triadic_frustration.png)

*A balanced triad has a positive signed-edge product, for example (−0.6)(−0.5)(0.7) = +0.21. A frustrated triad has a negative product, for example (0.8)(0.6)(−0.7) = −0.33, representing local phase conflict in the signed network.*

### 2. Inhibitory Mass (Mᵢ⁻)

Cumulative negative functional coupling:

$$
M_i^{-} = \sum_{j \neq i} W_{ij}^{-}
$$

Inhibitory mass measures the cumulative negative signed load, or active inhibitory gating, onto ROI $i$. It tests whether ADHD is associated with attenuated inhibitory regulation rather than uniform hypo-connectivity by distinguishing the magnitude of negative coupling from total connectivity. Its empirical cohort shift is shown in Figure 17, with regional family gain concentrations shown in Figure 16.

### 3. Local Antagonism (Aᵢ)

Competitive excitatory–inhibitory coupling balance:

$$
A_i = \frac{2 \left(\sum_{j \neq i} W_{ij}^{+}\right)\left(\sum_{j \neq i} W_{ij}^{-}\right)}{\sum_{j \neq i} |W_{ij}| + \varepsilon}
$$

Local antagonism is high when positive and negative coupling jointly contribute substantial load around an ROI. It highlights regions mediating cross-network competition, such as Default Mode versus Task-Positive networks, rather than passively disconnected nodes. The small $\varepsilon>0$ stabilizes the normalization when total incident coupling is near zero. Its empirical cohort shift is shown in Figure 17, with regional family gain concentrations shown in Figure 16.

### 4. Dead-End Crash / Information Sinkhole (Sᵢ)

Directional arrival-to-blockade asymmetry:

$$
S_i = \left(\sum_{j \neq i} W_{ji}^{+}\right) \cdot \frac{\sum_{k \neq i} W_{ik}^{-}}{\sum_{k \neq i} |W_{ik}| + \varepsilon}
$$

This operator combines positive incoming signal with the fraction of outgoing coupling that is negative. It detects sinkhole hubs, such as `Region 66`, where strong excitatory input collides with inhibitory or effectively zero outbound pathways, a directional failure pattern that a static edge magnitude cannot express.

### Figure 9 — Dead-end crash and information sinkholes

![Continuous relay propagation contrasted with an inbound signal blocked at an information sinkhole](topology_visualizations/fig04_mechanism_dead_end_crash.png)

*The control schematic shows relay propagation (W = 0.70 → 0.75). The ADHD schematic shows a strong excitatory inbound signal (W = 0.65) terminating at a sinkhole with inhibitory outbound coupling (W = −0.50).*

### Figure 10 — Region 66 directional asymmetry

![Inbound and outbound signal distributions at the Region 66 working-memory hub](topology_visualizations/fig05_region66_sinkhole_directional_asymmetry.png)

*The empirical distribution contrasts positive arrival energy at Region 66 (inbound signal near W = 0.65) with exit pathways at or below the zero-transmission boundary.*

### 5. Kinetic Flow Deceleration (Dᵢ)

Multi-hop routing detour penalty under primary hub attenuation:

$$
D_i = \frac{1}{N-1} \sum_{j \neq i} \left(\ell_{\mathrm{detour}}(i, j) - \ell_{\mathrm{direct}}(i, j)\right)
$$

Deceleration measures the mean additional path length incurred when routing is diverted from a direct route by attenuation at primary hubs. It provides an orthogonal geometric axis (ρ = 0.21–0.27) that drives conditional nonlinear tree gain (21,546.96) despite a modest marginal linear shift (|d| = 0.0619). Its orthogonal geometry is quantified in Figure 15, and its conditional gain pattern is illustrated in Figure 13.

### Figure 11 — Kinetic flow deceleration

![Direct hub propagation compared with attenuated hub flow and a multi-hop detour](topology_visualizations/fig03_mechanism_kinetic_flow_deceleration.png)

*The schematic contrasts direct high-weight propagation through Region 12 (W = 0.85 → 0.80) with a decelerated route in which hub attenuation (W = 0.15) diverts flow through a longer, lower-weight path involving Region 163 (W = 0.40 → 0.35).*

## Statistical and information-theoretic results

### Statistical breakthrough

Across 19,900 raw edges, no feature survives BH-FDR correction. Across the 1,000 V16 invariants, 123 survive Bonferroni correction at $\alpha=0.05$, 727 survive BH-FDR at $q<0.05$, and 786 survive at $q<0.10$. The invariant family has genomic-control inflation $\lambda_{\mathrm{GC}}=19.67$, versus 1.05 for raw edges, and a 1.553× information-density gain.

### Figure 12 — Statistical wall, QQ plots, and FDR survival

![Topological Manhattan plot, raw-edge and invariant QQ plots, and significant-feature counts](features_audit/fig01_statistical_wall_breakthrough_and_fdr.png)

*Panel A maps invariant significance across ROIs and operator families with Bonferroni and BH-FDR thresholds. Panel B compares QQ plots for 19,900 raw edges (λ_GC = 1.05) and 1,000 V16 invariants (λ_GC = 19.67). Panel C shows the increase from zero raw-edge discoveries to 123 Bonferroni and 727 BH-FDR discoveries at the stated thresholds.*

### Figure 13 — Nonlinear synergy and the gain paradox

![Linear effect size versus nonlinear information gain and Wasserstein distance versus information gain](features_audit/fig02_nonlinear_synergy_and_gain_paradox.png)

*Panel A shows modest marginal effect size alongside nonlinear gain; Region 12 and Region 163 Deceleration features illustrate that weak univariate separation can still contribute substantial tree gain. Panel B compares Wasserstein-1 distance with information gain across the five operator families.*

### Figure 14 — Multivariate interaction information

![Top-12 invariant interaction-information heatmap and distribution of pairwise synergy](features_audit/fig03_multivariate_synergy_and_interaction_gain.png)

*Panel A shows McGill multivariate interaction information I(Xᵢ; Xⱼ; Y) for the top 12 invariants. Panel B shows strictly positive synergy for 100.0% of the top invariant pairs, indicating joint diagnostic information not captured by univariate tests.*

### Figure 15 — Spectral compression and manifold geometry

![Cumulative SVD variance and inter-family Spearman correlation matrix](features_audit/fig04_spectral_compression_and_manifold_geometry.png)

*Panel A shows spectral participation-ratio compression from 610.3 in raw edges (Rank90 = 656) to 5.66 in V16 invariants (Rank90 = 314). Panel B shows that Deceleration is weakly correlated with static signed-load operators (ρ = 0.21–0.27), while Frustration, Antagonism, and Inhibitory are strongly inter-correlated (ρ = 0.91–0.96).*

### Figure 16 — Family information gain and cortical hubs

![Information-gain share by operator family and top-15 ROIs by cumulative gain](features_audit/fig05_v16_ensemble_gain_and_cortical_hubs.png)

*Panel A reports each family’s share of total information gain. Panel B ranks the top 15 ROIs by cumulative gain across all operators; ROI_115 leads with more than 1,380.*

### Figure 17 — Representative invariant distributions

![Control and ADHD distributions for representative invariants from all five operator families](features_audit/fig06_biophysical_invariants_distribution_shift.png)

*The figure compares representative Control (n = 382) and ADHD (n = 831) distributions: Region 49 Frustration (d = −0.27, q < 0.001), Region 48 Antagonism (d = −0.17, q = 0.013), Region 59 DeadEndCrash (d = −0.23, q = 0.001), Region 63 Deceleration (d = −0.11, q = 0.112), and Region 81 Inhibitory (d = −0.31, q < 0.001). Signed-load magnitudes are lower in ADHD, indicating attenuated structured inhibitory/antagonistic regulation rather than hyper-inhibition.*

### Family-level audit

The five families contain 200 ROI-level features each. The table summarizes multiple-testing survival, effect-size and distribution-distance statistics, and model information gain. Share of total gain is computed from the audited total of **168,652.00**.

| Topological family | Features (N) | Bonferroni (α = 0.05) | BH-FDR (q < 0.05) | Total information gain | Share of total gain | Mean absolute d | Max KS statistic | Mean Wasserstein-1 | Mean JSD (bits) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frustration** | 200 | 49 | 200 | 44,559.71 | 26.42% | 0.2414 | 0.1779 | 0.2501 | 0.02228 |
| **Inhibitory** | 200 | 36 | 174 | 35,634.58 | 21.13% | 0.2030 | 0.1824 | 0.2115 | 0.01782 |
| **Antagonism** | 200 | 25 | 164 | 33,689.40 | 19.98% | 0.1871 | 0.1627 | 0.1939 | 0.01684 |
| **DeadEndCrash** | 200 | 13 | 177 | 33,221.35 | 19.70% | 0.1876 | 0.1552 | 0.1957 | 0.01661 |
| **Deceleration** | 200 | 0 | 12 | 21,546.96 | 12.78% | 0.0619 | 0.1347 | 0.0808 | 0.01077 |
| **Total / global** | **1,000** | **123** | **727** | **168,652.00** | **100.00%** | — | — | — | — |

### Top 10 invariants by information gain

| Rank | Feature | Family | ROI | Information gain | Cohen’s d | KS statistic | Wasserstein-1 | JSD (bits) | BH-FDR q-value |
| :---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `Region_49_Frustration` | Frustration | 49 | 383.96 | -0.2675 | 0.1615 | 0.2745 | 0.03840 | 3.89e-04 |
| 2 | `Region_149_Frustration` | Frustration | 149 | 377.29 | -0.2893 | 0.1402 | 0.2982 | 0.03773 | 2.08e-04 |
| 3 | `Region_127_Frustration` | Frustration | 127 | 377.23 | -0.2825 | 0.1367 | 0.2841 | 0.03772 | 2.72e-04 |
| 4 | `Region_17_Frustration` | Frustration | 17 | 365.71 | -0.3309 | 0.1720 | 0.3395 | 0.03657 | 9.76e-05 |
| 5 | `Region_147_Frustration` | Frustration | 147 | 351.34 | -0.2873 | 0.1287 | 0.2951 | 0.03513 | 2.07e-04 |
| 6 | `Region_174_Frustration` | Frustration | 174 | 349.18 | -0.2723 | 0.1400 | 0.2796 | 0.03492 | 3.67e-04 |
| 7 | `Region_10_Frustration` | Frustration | 10 | 343.67 | -0.2846 | 0.1658 | 0.2961 | 0.03437 | 2.15e-04 |
| 8 | `Region_186_Frustration` | Frustration | 186 | 343.44 | -0.2482 | 0.1581 | 0.2628 | 0.03434 | 7.23e-04 |
| 9 | `Region_119_Frustration` | Frustration | 119 | 337.02 | -0.3087 | 0.1462 | 0.3223 | 0.03370 | 1.79e-04 |
| 10 | `Region_27_Frustration` | Frustration | 27 | 335.42 | -0.2674 | 0.1467 | 0.2767 | 0.03354 | 3.82e-04 |

Additional high-gain non-Frustration features are `Region_48_Antagonism` (gain 332.19, q = 0.0130), `Region_76_Antagonism` (gain 328.80, q = 5.66 × 10⁻⁴), and `Region_115_Antagonism` (gain 328.17, q = 2.74 × 10⁻⁴).

## Nested cross-validation architecture

The hybrid model combines a leakage-controlled linear baseline with nonlinear topological refinement.

### LINEAR_META_RISK_SCORE: global linear state

Within each training split, an inner-CV L2-regularized logistic model compresses the 19,900 raw edges into an out-of-fold `LINEAR_META_RISK_SCORE` in [0, 1]. This fold-local score provides a global linear state anchor without exposing the downstream model to in-sample predictions; the flat raw-edge L2 logistic reference achieves ROC-AUC 0.5381. LightGBM then conditions the 1,000 V16 invariants on that global state. This is especially informative for Deceleration: its marginal effect is modest (|d| = 0.0619), yet its conditional tree gain is 21,546.96, contributing to the nested-CV ROC-AUC of 0.7164.

The flow below shows the two feature branches and the fold-local construction of the global risk score:

```mermaid
flowchart LR
    E["19,900 raw functional-connectivity edges"] --> CV["Inner-CV L2 logistic regression<br/>fold-local out-of-fold predictions"]
    CV --> R["LINEAR_META_RISK_SCORE<br/>global state in [0, 1]"]
    T["1,000 V16 topological invariants<br/>5 operators × 200 ROIs"] --> L["LightGBM<br/>state-conditioned nonlinear splits"]
    R --> L
    L --> O["Outer nested-CV evaluation<br/>mean ROC-AUC = 0.7164"]
    classDef raw fill:#e7eefb,stroke:#4263a5,color:#15294f,stroke-width:2px;
    classDef score fill:#d7f3ed,stroke:#16836c,color:#103b33,stroke-width:2px;
    classDef topology fill:#fff0d6,stroke:#c98319,color:#523406,stroke-width:2px;
    classDef model fill:#eee5fb,stroke:#7650a4,color:#32204b,stroke-width:2px;
    class E,CV raw;
    class R score;
    class T topology;
    class L,O model;
```

### Interactive LINEAR_META_RISK_SCORE demo

Adjust the global linear score, normalized Deceleration, Frustration, and Dead-End Crash sliders to explore a live state-conditioned decision surface and compare illustrative linear and nonlinear scores. The cohort-level ROC-AUC badges show the audited benchmark results; the browser visualization is a conceptual explainer, not a trained subject-level predictor.

[![Open interactive risk-score demo](https://img.shields.io/badge/Open-Interactive%20Demo-3157a4?style=for-the-badge)](https://mathiascar7.github.io/signed-connectome-topology/)

The underlying single-file demo is [`docs/index.html`](docs/index.html).

1. **Fold-local feature extraction and compression.** Within each cross-validation split, the 19,900 raw edges are compressed with an L2-regularized `LogisticRegression` meta-model. This produces an out-of-fold global baseline score, `LINEAR_META_RISK_SCORE` $\in [0,1]$, so the linear stacking stage does not train on the rows later used to fit the tree model.
2. **Nonlinear refinement.** `LightGBM` ingests the out-of-fold linear risk score together with all 1,000 V16 invariants. Inner 5-fold cross-validation with Optuna tunes hyperparameters and performs feature selection, enabling conditional effects such as Deceleration given global risk state.
3. **Outer evaluation.** A 5-fold nested cross-validation estimates generalization performance. The outer-fold ROC-AUC scores are:

| Outer fold | ROC-AUC |
| :---: | ---: |
| 1 | 0.7259 |
| 2 | 0.7212 |
| 3 | 0.6961 |
| 4 | 0.7441 |
| 5 | 0.6948 |
| **Mean out-of-fold ROC-AUC** | **0.7164 ± 0.0188 SD** |

### Synthesis of predictive and information-theoretic value

The hybrid model improves ROC-AUC by **+0.1783** over flat L2 logistic regression (0.5381 → 0.7164) and **+0.1460** over the best single edge (0.5704 → 0.7164). These gains are consequential in resting-state fMRI connectomics, where raw signed edges exhibit 87.1% magnitude cancellation and a noise floor 19.7× larger than the mean shift. The V16 invariants recover nonlinear, higher-order circuit geometry under strict zero-leakage nested validation.

The **168,652.00** total information gain is distributed across all five operator families: Frustration 26.42%, Inhibitory 21.13%, Antagonism 19.98%, DeadEndCrash 19.70%, and Deceleration 12.78%. Together with 100.0% positive McGill interaction information among top pairs and SVD participation-ratio compression from 610.3 to 5.66, this balanced contribution confirms that multi-scale signed topology captures complementary neurobiological mechanisms rather than redundant collinear features.

## Reproducibility artifacts

- [`features_audit/table01_v16_1000_topological_invariants_audit.csv`](features_audit/table01_v16_1000_topological_invariants_audit.csv) — feature-level statistics for all 1,000 invariants, including Cohen’s $d$, Cliff’s delta, Fisher ratio, KS statistic, Wasserstein-1 distance, JSD, raw $p$-value, BH-FDR $q$-value, and information gain.
- [`features_audit/table02_v16_family_physics_and_gain_summary.csv`](features_audit/table02_v16_family_physics_and_gain_summary.csv) — aggregate statistics, multiple-testing survival, and information gain by operator family.
- [`features_audit/audit_summary_v16_topological_breakthrough.json`](features_audit/audit_summary_v16_topological_breakthrough.json) — machine-readable global audit results and top 10 invariants by information gain.
- [`data_audit/README_FIGURES.md`](data_audit/README_FIGURES.md) — baseline raw-edge figure descriptions and audited values.

## Repository metadata

- **Suggested GitHub Short Description:** `Higher-order signed graph topological invariants for functional connectomics: 727 BH-FDR biomarkers and 0.7164 nested CV ROC-AUC.`
- **Suggested GitHub Topics:** `connectomics`, `neuroimaging`, `fmri`, `adhd`, `graph-theory`, `signed-networks`, `topological-data-analysis`, `information-theory`, `machine-learning`, `computational-neuroscience`

## Acknowledgments & Usage Note (IMPORTANT)
This repository documents computational topology research conducted under the mentorship of Dr. Marangelie Criado-Marrero at the University of Florida (Department of Neuroscience). All figures, mathematical formulations, and interactive visualizations are shared for academic portfolio and educational inspection only; clinical cohort data and proprietary lab pipelines remain confidential under institutional data-use agreements.




