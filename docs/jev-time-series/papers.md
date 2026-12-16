# Annotated paper catalogue

The identifiers link to primary arXiv records. Use the [TeX source manifest](arxiv/source-manifest.tsv) to match each paper to the bundle on the Mini. A reported score belongs to the named study and protocol. Cross-paper performance comparisons need matched data and question formats.

## Typed decision heads and pretrained fusion

| Work | What it contributes |
|---|---|
| **EEGJev** | EEG-specific System One model. CBraMod plus MPNet, shared answer scorer and refusal head. Reports D1 calibration after temperature scaling and compares on held-out participants. [2611.32100](https://arxiv.org/abs/2611.32100) |
| **TimesJev** | Frozen Decider plus stochastic gating of engineered features and learned value embeddings. Fast option probabilities and TSQA accuracy. [2610.26002v3](https://arxiv.org/abs/2610.26002v3) |
| **JevOnTS** | Hosted Jev 1.13.0 on serialized univariate/multivariate sequences and discrete event histories. Reports generally weak numerical-series discrimination with some stronger event-type results. [2610.33410](https://arxiv.org/abs/2610.33410) |
| **TimeOmni-o1** | Bidirectional Chronos-2 and Qwen3.5-9B fusion for forecasting and QA. MMTR contains about 503k train and 71k test examples across 12 domains. Understanding generates language, forecasting comes from the TSFM. [2611.12902](https://arxiv.org/abs/2611.12902) |
| **TimeBraid** | Joint TimesFM-derived and Qwen3 towers with interleaved attention, multivariate relational supervision and shared understanding/forecasting. 2.2M aligned pairs and 4.9M instruction examples reported. [2609.29792](https://arxiv.org/abs/2609.29792) |
| **ARFBench** | Real incident telemetry QA and Toto-based language and vision-language fusion. Training uses synthetic/real supervised data and verifiable rewards on parsed choices. [2604.21199](https://arxiv.org/abs/2604.21199) |
| **TS-Reasoner** | Frozen TimesFM and Qwen2.5-7B with alignment on series–caption data and task instruction tuning. Direct off-the-shelf encoder reuse. [2510.03519](https://arxiv.org/abs/2510.03519) |
| **OpenTSLM** | Native time-series soft prompts or Flamingo cross-attention. Medical tasks cover accelerometry, sleep EEG and ECG QA. Later implementations can use different encoders, so checkpoint-specific claims should be checked against the corresponding release. [2510.02410](https://arxiv.org/abs/2510.02410) · [Proceedings](https://proceedings.mlr.press/v306/langer26a.html) |
| **SensorLLM** | Reuses pretrained Chronos and Llama. Channel-specific tokens organize independently embedded signals. Trend alignment precedes multichannel activity-recognition training. [2410.10624](https://arxiv.org/abs/2410.10624) |
| **ITFormer** | Frozen domain-pretrained PatchTST and frozen Qwen2.5 with instruction-aware fusion. Engine perception, prediction and maintenance questions. The paper describes 32 channels, and the released tensor has 33 per the code repository. [2506.20093](https://arxiv.org/abs/2506.20093) · [Code](https://github.com/OpenTSLab/ITFormer-ICML25) |
| **CognitiveTSR / TSAlign** | Compact patch representations, gated residual injection and multivariate fusion for knowledge-intensive TSCognition and TimerBed. Distinct from the similarly named TS-Align dataset artifact. [2606.22126](https://arxiv.org/abs/2606.22126) |
| **OpenTSLM TeeMoE** | Shared backbone with routed low-rank experts for native forecasts, aggregation of external forecasts, and temporal reasoning. Reports results for all three capabilities with one composed checkpoint. [2609.40265](https://arxiv.org/abs/2609.40265) |
| **WaveTLM** | Compiles questions and signal evidence to typed task states, with executors for legal decisions, records and tensors. The reported 99.40% ExecTS-QA contract-valid coverage measures output validity. [2609.18812](https://arxiv.org/abs/2609.18812) |
| **Lotus** | Uses temporal and spectral patch features alongside channel/time identity. Uses next-patch forecasting as alignment supervision, then evaluates time-series QA. [2610.18877](https://arxiv.org/abs/2610.18877) |

## Other signal and language architectures

| Work | What it contributes |
|---|---|
| **ChatTS** | Multivariate numeric arrays and text, with a lightweight learned encoder and attribute-controlled synthetic instructions. [2412.03104](https://arxiv.org/abs/2412.03104) |
| **Chat-TS** | Separate EACL paper. Adds quantized values and channel delimiters to the vocabulary and evaluates four-choice TS Instruct QA. [2503.10883](https://arxiv.org/abs/2503.10883) · [Proceedings](https://aclanthology.org/2026.eacl-long.263/) |
| **ChatTime** | Unified numeric and textual generation using discrete time-series tokens. Includes forecasting, interpretation and synthetic QA. [2412.11376](https://arxiv.org/abs/2412.11376) |
| **TsLLM** | Purpose-pretrained patch beta-VAE connected to pretrained LLMs using adapters. Uses a numeric training corpus reported at 230B points. Combines separately encoded channels at the language stage. [2510.01111](https://arxiv.org/abs/2510.01111) |
| **Chronicle** | 324M shared decoder trained on language and numeric series from scratch. Evaluates frozen embeddings for classification and text-conditioned forecasting. Relevant comparison to fusing existing checkpoints. [2605.20268](https://arxiv.org/abs/2605.20268) |
| **TimeOmni-1** | Uses textual numerical sequences and post-training for reasoning. Useful control against learned numeric embeddings, with released checkpoints. [2509.24803](https://arxiv.org/abs/2509.24803) |
| **PATRA** | Pattern-aware alignment for trend and seasonality and task-weighted rewards for chain-of-thought QA. [2602.23161](https://arxiv.org/abs/2602.23161) |
| **Thoth** | Mid-training on a time-series/text corpus, then evaluation on QA including the knowledge-intensive KnoTS benchmark. [2603.01042](https://arxiv.org/abs/2603.01042) |
| **Lapras** | Latent reasoning via teacher/student self-distillation across four time-series language-model backbones. Relevant for the cost of producing intermediate reasoning. [2610.11111](https://arxiv.org/abs/2610.11111) |
| **Twice Upon a Time** | Combines ordinary plots and delay embeddings rendered as visuals. Useful vision comparator for temporal structure. [2610.22327](https://arxiv.org/abs/2610.22327) |
| **TimeOmni-Live** | Streaming time-series understanding with retained state for long histories. Relevant if windows arrive online and repeated questions should share evidence. [2611.09502](https://arxiv.org/abs/2611.09502) |
| **TSHarness** | Tool selector gathers numerical evidence and a separate agent answers from it, with feedback for further queries. Comparator for cross-dataset QA without target training. [2610.04942](https://arxiv.org/abs/2610.04942) |
| **Time-RA** | Anomaly diagnosis with time series, plots and contextual instructions. Uses RATs40K with multiple anomaly categories. [2507.15066](https://arxiv.org/abs/2507.15066) |

## Cross-domain evaluation and datasets

| Work | What it contributes |
|---|---|
| **Time-MQA / TSQA** | Approximately 200k questions across diverse domains and numerical/open QA tasks. Continual training of Mistral, Llama and Qwen. Distinguish each task input and split, especially when reporting cross-channel evidence. [2503.01875](https://arxiv.org/abs/2503.01875) · [ACL paper](https://aclanthology.org/2025.acl-long.1437/) |
| **COMMON-TSQA** | Common schema for several TSQA systems. Measures performance under shuffling, flattening, noise, swaps, removal and zeroing. Original labels are kept during interventions, which matters if an intervention changes the correct answer. [2610.05686](https://arxiv.org/abs/2610.05686) |
| **QuAnTS** | QA about tracked human skeleton trajectories. A source of nontrivial multivariate inputs and varied question formats. [2511.05124](https://arxiv.org/abs/2511.05124) |
| **MMTS-Bench** | 2,424 QA pairs across four subsets spanning structure, feature analysis, temporal reasoning, matching and cross-modal alignment. Includes synthetic and real-world examples. [2602.08588](https://arxiv.org/abs/2602.08588) |
| **MMTA / TimeOmni-v** | Benchmark combines series, text and independent image or video evidence. The companion TimeOmni-v integrates pretrained Chronos-2 with Qwen2.5-Omni-7B for classification and forecasting. [2610.17856](https://arxiv.org/abs/2610.17856) · [Code](https://github.com/OpenTSLab/TimeOmni-v) |
| **TSAQA** | 210k examples, 13 domains and six task families with multiple formats. Combines benchmark and instruction tuning. [2601.23204](https://arxiv.org/abs/2601.23204) |
| **TS-Skill** | Diagnostic tasks that isolate temporal scale selection, evidence localization and integration. [2605.24703](https://arxiv.org/abs/2605.24703) |
| **TimeSeriesExam** | Procedural multiple-choice tests for patterns, causality, noise, anomalies and similarity. Useful controlled test alongside subject- or incident-held-out benchmarks. [2410.14752](https://arxiv.org/abs/2410.14752) |
| **TSandLanguage** | Synthetic multiscale series with captions, etiological reasoning, factual/counterfactual QA and forecasting aided by context. [2404.11757](https://arxiv.org/abs/2404.11757) |
| **From Time Series Analysis to Question Answering** | IJCAI survey of the transition from analysis to language-conditioned QA. Used as a bibliography for related work. [2506.11512](https://arxiv.org/abs/2506.11512) · [Proceedings](https://ijcai.org/proceedings/2026/877) |

## Applied models and data

| Work | What it contributes |
|---|---|
| **SensorChat** | Long-duration, high-frequency wearable QA. Decomposes a question, queries sensor data and assembles the answer. Useful tool-mediated control. [2502.02883](https://arxiv.org/abs/2502.02883) |
| **SensorQA** | About 5.6k human-created daily-life questions on ExtraSensory with sensor/text baselines. QA-random split calls for a separate participant-held-out check. [2501.04974](https://arxiv.org/abs/2501.04974) |
| **WearableQA** | 4,084 ten-option questions on 200 people with daily measurements, biomarkers and demographics. Tests tables, charts and code access. Its aggregate daily signals differ from waveform sampling. [2609.05405](https://arxiv.org/abs/2609.05405) |
| **SensorLM** | Large wearable sensor-language pretraining with statistical, structural and semantic captions. Contrastive and captioning objectives support retrieval and recognition. [2506.09108](https://arxiv.org/abs/2506.09108) |
| **CLIR-Bench** | 6,600 rule-derived QA about 11 irregular ICU variables, with explicit temporal evidence and 11 tasks. [2607.09880](https://arxiv.org/abs/2607.09880) |
| **ClinPRISM** | Clinical series encoder and time-evidence distiller aligned to a 4B LLM. The abstract reports 16 temporal tokens and 11 tasks. [2607.25947](https://arxiv.org/abs/2607.25947) |
| **MMTClinic** | 30k closed/open multilingual clinical questions with multivariate signals and text, including variants with plots. Check data availability before relying on a release. [2609.04842](https://arxiv.org/abs/2609.04842) |
| **Few-shot ECG-language QA** | Pretrained ECG representation with frozen language model and trainable fusion. Evaluates adaptation to scarce ECG QA examples. [2410.14464](https://arxiv.org/abs/2410.14464) · [Proceedings](https://proceedings.mlr.press/v287/tang25a.html) |
| **ECG-QA** | Expert-validated templates and both single- and paired-recording questions on multilead ECG. Useful starting benchmark with a signal-native test. [2306.15681](https://arxiv.org/abs/2306.15681) · [Dataset code](https://github.com/Jwoo5/ecg-qa) |
| **Q-HEART** | ECG waveform encoder and retrieved domain context for multimodal instruction tuning. [2505.06296](https://arxiv.org/abs/2505.06296) |
| **anyECG-chat** | Flexible-lead/length ECG representations aligned to a language model for reporting, localization and QA. [2506.00942](https://arxiv.org/abs/2506.00942) |
| **ECG-LLM** | Raw 12-lead signal conditions a generative model. QA supervision uses additional cardiac imaging and metadata, while the reported input at inference is ECG. [2607.16323](https://arxiv.org/abs/2607.16323) |
| **PhysioBench** | Harmonizes 22 public physiological signal datasets into 30 QA tasks, with signal-linked source annotations. Reports heterogeneous performance across 21 baseline models and sensitivity to wording. [2609.20836](https://arxiv.org/abs/2609.20836) |
| **BrainBench** | Instruction-conditioned EEG analysis across 17 datasets, including numerically verified answers and artifact generation. Useful tool/code baseline suite. [2608.04156](https://arxiv.org/abs/2608.04156) |
| **LEAF** | Instruction-conditioned pooling over pretrained EEG features aligns the signal with text label prototypes. Explicit supervised, direct-inference and held-out dataset protocols. [2509.24302](https://arxiv.org/abs/2509.24302) · [Project](https://leaf-bci.github.io/) |
| **METIS** | Language–signal alignment for zero-shot and multi-task brain signal analysis. Its option-letter scores are a released-weight comparator in EEGJev. [2609.15740](https://arxiv.org/abs/2609.15740) |
| **NeuroLM** | Signal-native multichannel EEG tokens and language instruction tuning for downstream decoding. A latency comparison in EEGJev uses matched questions. [2409.00101](https://arxiv.org/abs/2409.00101) |
| **EEG-Captioner** | Combines waveform and spectral/spatial representations, with QA on temporal, spectral and lateralized properties plus captioning. [2610.30995](https://arxiv.org/abs/2610.30995) |
| **Are Calibrated Decision Models Calibrated on Markets?** | Hosted Jev uses weekly headlines and geolocation-derived features for a future market event. A calibration stress test for text-mediated forecasts, separate from waveform encoding. [2611.26716](https://arxiv.org/abs/2611.26716) |
| **UniEQA** | Reports 1.52M QA pairs from 575k EEG segments across 14 datasets, with subject-disjoint splits. Open and closed questions. [2611.39805](https://arxiv.org/abs/2611.39805) |

## Candidate numerical backbones

The license links describe the specific checkpoint card. Code, paper and dataset licenses can differ. An architecture's capacity to mix channels should be checked on the exact checkpoint and calling path.

| Work | Relevant capability and access |
|---|---|
| **Chronos-2** | Group attention across related series, variables and covariates. Encoder-only patch model with marginal forecast quantiles. Apache-2.0 model card. [Technical report 2510.15821](https://arxiv.org/abs/2510.15821) · [Extended scientific paper 2610.41956](https://arxiv.org/abs/2610.41956) · [Checkpoint](https://huggingface.co/amazon/chronos-2) |
| **Moirai** | Any-variate attention and distributional forecasting. Original model card uses Apache-2.0, while the linked 2.0 small checkpoint uses CC-BY-NC-4.0. [2402.02592](https://arxiv.org/abs/2402.02592) · [1.0 card](https://huggingface.co/Salesforce/moirai-1.0-R-base) · [2.0 card](https://huggingface.co/Salesforce/moirai-2.0-R-small) |
| **MOMENT** | Masked numeric pretraining and transferable representations for classification, forecasting and other tasks. Verify channel mixing in the selected configuration. [2402.03885](https://arxiv.org/abs/2402.03885) · [MIT checkpoint](https://huggingface.co/AutonLab/MOMENT-1-large) |
| **CBraMod** | Pretrained EEG encoder used by EEGJev, with spatial and temporal attention across EEG patches. Domain-specialist comparison to a broad numeric encoder. [2412.07236](https://arxiv.org/abs/2412.07236) · [Code](https://github.com/wjq-learning/CBraMod) |
| **Sundial** | Probabilistic generative forecasting with TimeFlow, suited for a forecast-then-decision control. Establish joint channel dependence for any cross-channel forecast event. [2502.00816](https://arxiv.org/abs/2502.00816) · [Apache-2.0 checkpoint](https://huggingface.co/thuml/sundial-base-128m) |
