# Phase 01 | Literature review and research gap

15 December 2026 | BM02 sections 2-6, 8 | Historical, reference-only UP / DOWN / SIDEWAYS assessments

## What must be demonstrated?

A useful experiment must distinguish three claims. The system reads Vietnamese evidence correctly, its specialists add information beyond one another, and any measured difference survives strict publication and model-memory controls. Success at one task cannot establish the other two.

## Coordination, evidence and memory

1. **TradingAgents** (Xiao et al., local arXiv:2412.20138v7, 2025). Specialists prepare views for opposing researchers, decision and risk roles. Debate exposes disagreement, but agents reading the same release may repeat one fact as several votes. Preserve document IDs and trace each conclusion to its original evidence. A shared error can survive consensus.
2. **FinCon** (Yu et al., 2407.06567v3, 2024). A manager coordinates analysts and verbal reinforcement converts experience into reusable guidance. This makes the text of past reflections part of the model state. A reflection written after an outcome becomes known must never be retrieved at an earlier decision.
3. **FinMem** (Yu et al., 2311.13743v2, 2023). Layered memory, profiling and decision processes distinguish information by persistence and relevance. Compared with FinCon's feedback, the critical question here is which evidence remains retrievable. Archive document versions and retrieval timestamps so corrected reports cannot displace original evidence retrospectively.
4. **FinRobot** (Zhou et al., 2411.08804v1, 2024). Its equity-research workflow connects financial analysis to written reports. For Vietnamese bank statements, an apparently coherent narrative can mix consolidated and separate accounts or quarterly and cumulative flows. Verify figure, unit, reporting basis and source passage separately from prose quality.
5. **FinLLMs survey** (Lee et al., 2402.02315v1, 2024). The survey relates financial language-model development, adaptation, datasets and task performance. Domain competence on an extraction benchmark leaves open performance on Vietnamese releases. Evaluate entity, date and numerical fidelity before interpreting downstream three-class metrics.

## Identification, changing regimes and event text

6. **Profit Mirage** (Li et al., 2510.07920v1, 2025). FinLake-Bench examines historical knowledge contamination and FactFin uses counterfactual perturbations. Chronological row filtering cannot remove memorized facts from model weights. BM02's later audit should pair original payloads with masked issuer/date and altered-fact versions, holding the rest fixed. Compare output changes against evidence changes. Masking also removes legitimate context, so a difference alone cannot identify memorization. Record the actual model cutoff before defining pre/post groups.
7. **Market Regime Council** (Pei, Ge, Zheng and Cartlidge, 2605.24490v1, 23 May 2026). Coalition outputs support Shapley credit estimates for three specialists, with adaptive early weighting and regime multipliers. A specialist's contribution depends on the coalition and the information used to infer the regime. Any future evaluation must separate regime estimation from subsequent outcomes and exclude unresolved histories. This review adopts no weighting rule.
8. **Event-Aware Sentiment Factors** (Wang and Wei, 2508.07408v1, 2025). The authors label company tweets with event information and examine subsequent returns. Some event labels exhibit negative associations. Translation to Vietnamese filings requires separating article sentiment, event type and first public release. Reprints of one notice cannot count as independent events. Subsequent reactions belong only to retrospective analysis.
9. **Khanh et al.** (BM02, DEFI 2025, pp. 158-165). The [institutional record and abstract](https://elib.vku.udn.vn/handle/123456789/7585) describe PhoBERT sentiment on FLC news over 2018-2023, daily aggregation and correlation, Granger and threshold VAR tests. The abstract reports weaker relationships after 2022. Temporal dependence in one manipulation case cannot establish structural causality or transfer to seven banks. The repository lists June 2026 as issue date and DEFI 2025 as the conference. No matching full text was found locally.

## Gap and falsifiable question

Within these nine sources, evidence is missing for the joint setting of seven HOSE banks, Vietnamese releases with independently verified time and revision history, and a three-class multi-agent assessment evaluated under both document-time and parametric-memory controls. The Vietnamese case motivates local language evaluation, while the coordination studies leave open whether extra roles contribute independent evidence. Shared banking shocks and duplicated coverage further limit the independence of ticker-day observations.

Does any incremental performance persist when all compared systems see the same eligible documents, missing filings are disclosed, and issuer/date cues are masked? Later approved comparisons should report Accuracy and F1 alongside extraction errors, unstable responses, cost and the BM02 historical metrics. A null or negative difference remains informative. Neither effects nor generalization beyond these banks are assumed.

## Source verification

BM02 section 8 determines membership. The identifiers above come from local PDF title pages under `materials/Bai bao/`. Items 1-8 map respectively to TradingAgent, Fin/FINCON, Fin/FINMEM, Fin/FINRobot, Fin/A Survey, LookAheadBias, MarketRegimeDetection and EventAware. PDF version dates are separate from BM02's provisional years, particularly item 7. The local event paper credits Yueyi Wang and Qiyao Wei. The FinRobot template DOI is omitted.

The other five local PDFs provide context only. The dynamic-embedding paper (2501.17992v1) discusses nonstationarity, MetaGraph (2509.09544v3, filed under the Vietnamese LLM filename) maps financial NLP research, and Fan et al. distinguish nowcasting from forecasting. The two Vietnamese deep-learning papers examine LSTM/BiLSTM and hybrid LSTM-GRU forecasting. Their price or index errors cannot establish three-class performance. No additional model family or experiment is authorized here.
