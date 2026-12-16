# Search method and evidence checks

Search date was December 15, 2026 in America/Chicago. Four agents searched independently across direct architectures, evaluation datasets, foundation-model fusion, and applied sensor models. The synthesis checked overlap, architecture details and comparison claims with primary full text and release pages. This was a targeted literature review with backward citation tracing. It used ranking and relevance screening, so the number of included records is a property of this corpus.

## Search surfaces

| Surface | Queries and use |
|---|---|
| **alphaXiv MCP** | Ran one broad discovery across TimesJev, TimeOmni-o1, ChatTS, OpenTSLM, multivariate time series and time-series QA, with recency prioritized. It surfaced TimeBraid, TeeMoE, WaveTLM, Lotus and newer benchmarking work. Also retrieved TimeBraid's alphaXiv report and checked the architecture and dataset details in the paper itself. [TimeBraid on alphaXiv](https://www.alphaxiv.org/abs/2609.29792) |
| **arXiv** | Used arXiv full-text literature search and direct arXiv abstract/HTML records. Searched for raw numeric multivariate QA, structured choice likelihood and calibration, and the named candidate models. Used the direct arXiv source endpoint for the TeX archive queue. |
| **Google Scholar** | Examined first-page results in the browser for [time series, question answering and ChatTS](https://scholar.google.com/scholar?hl=en&q=%22time+series%22+%22question+answering%22+ChatTS) and [time series, pretrained, reasoning and foundation model](https://scholar.google.com/scholar?hl=en&q=%22time+series%22+%22pretrained%22+%22reasoning%22+%22foundation+model%22). Scholar surfaced QuAnTS, MMTS-Bench, PATRA, Thoth and TS-Reasoner among the useful leads. Validated inclusions on arXiv or proceedings. |
| **Web search and citation tracing** | Queried native numeric multivariate question answering, frozen TSFM encoders, Jev/System One, probability calibration, anomaly/forecast questions and EEG/ECG/ICU/wearable/industrial applications. Checked arXiv records, ACL Anthology, PMLR, IJCAI, official repositories, model cards and TypeSafe documentation. |

Included direct numeric-signal QA, typed decisions, reusable foundation encoders, diagnostically useful datasets and representative alternative architectures. The main conclusions prioritize evidence that establishes what numeric input is used, how it is fused, what the answer object is and how it is evaluated. Some adjacent records were screened at title/abstract level, as noted by the limited claims in their catalogue entries. Preprint results are reported as authors' results. This review did not run model inference or reproduce results.

## Naming and scope checks

- **ChatTS** (Xie et al.) and **Chat-TS** (Quinlan et al.) are separate papers. **TimeOmni-1** uses text serialization in its main model. **TimeOmni-o1** is a different model that uses Chronos-2 and bidirectional fusion.
- **TS-Reasoner** by Yu et al. is the frozen TimesFM model. A similarly named domain-oriented agent uses an analytic tool pipeline. **TSAlign** in CognitiveTSR and the separately published [TS-Align benchmark artifact](https://huggingface.co/fengxr93/ts-align-benchmarks) should be treated as different until a primary source establishes otherwise.
- **TimesJev** uses Decider weights. **EEGJev** uses the Laya-style design with its own EEG and text modules. The TypeSafe hosted API is a separate baseline.
- **ChronoQA** search results referred to temporal reasoning over texts, news or narratives. Those are outside native numeric-signal QA. Forecast-only work was screened selectively for its utility as an encoder or a forecasting baseline.
- Model, code and benchmark availability were checked at an artifact-card or publication level where used in the argument. The TeX manifest covers all arXiv records included in the catalogue. Related web-only model documentation is linked separately.
