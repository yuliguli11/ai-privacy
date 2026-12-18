# Detecting whether content was used to train a model

Research notes and test datasets (compiled Dec 2026).

## TL;DR

- **Testing one short text against a large pretrained LLM barely works.** Careful 2024–2026 evaluations put most methods near chance (AUC ≈ 0.50–0.55) once members and non-members come from the same distribution.
- **What does work:**
  1. **Aggregating many samples** from one owner (dataset inference). This reaches AUC 0.8–0.95 for collections of documents.
  2. **Planting a marker before you publish** (data watermarks, copyright traps, STAMP). This turns detection into a hypothesis test with a guaranteed false-positive rate.
  3. **Exact search** of open training corpora, when the model's data is public (infini-gram, Data Portraits, OLMoTrace).
- **Most older benchmarks are flawed.** WikiMIA, BookMIA and others pick non-members from after a cutoff date. A "blind" classifier that never looks at the model can beat published attacks on them. Our tool needs to be checked with a blind baseline, or tested on clean splits (MIMIR, CheckMIABench, OLMoMIA).

## 1. Methods

### Signals from a single sample (membership inference attacks)

| Method | Idea | Access needed | Paper |
|---|---|---|---|
| LOSS / Perplexity | Training text has lower loss | Token log-probs | Yeom et al. 2018; Carlini et al. 2021 |
| Zlib ratio | Loss ÷ zlib entropy, which corrects for text that is simply easy to predict | Log-probs | Carlini et al. 2021 |
| Reference model | Target loss compared with a reference model's loss | Log-probs + a 2nd model | Carlini et al. 2021; Mattern et al. 2023 (neighbourhood attack) |
| **Min-K% Prob** | Average of the k% least likely tokens. Unseen text has more low-probability outlier tokens | Log-probs | Shi et al., ICLR 2024 – https://arxiv.org/abs/2310.16789 |
| **Min-K%++** | Min-K% with each token normalised by the mean and variance of the vocabulary distribution | Full next-token distribution | Zhang et al., ICLR 2025 – https://arxiv.org/abs/2404.02936 |
| ReCaLL | How much the likelihood drops when a non-member prefix is added | Log-probs | Xie et al., EMNLP 2024 – https://arxiv.org/abs/2406.15968 |
| Infilling Score | Non-causal ("fill in the blank") likelihood computed through Bayes' rule | Log-probs | ICLR 2025 – https://proceedings.iclr.cc/paper_files/paper/2025/file/5709163243753c9c9ab7f4b4e5a8766d-Paper-Conference.pdf |
| Tag&Tab | Scores only the rare keywords in the text | Log-probs | EMNLP Findings 2025 – https://aclanthology.org/2025.findings-emnlp.283/ |
| EM-MIA | Alternately refines membership scores and prefix scores (expectation-maximisation) | Log-probs | EACL 2026 – https://aclanthology.org/2026.eacl-long.49/ |
| PETAL | Estimates probabilities from semantic similarity, so it works on text-only APIs | Text output only | He et al., USENIX Sec 2025 |
| **DE-COP** | Multiple-choice quiz: can the model pick the verbatim passage out of paraphrases? | Text output only (works on closed models) | Duarte et al., ICML 2024 – https://arxiv.org/abs/2402.09910 |
| **SimMIA** | Black-box sampling and scoring. Comes with the WikiMIA-25 benchmark for modern closed models | Text output only | 2026 – https://arxiv.org/abs/2601.11314, code: https://github.com/simmia2026/SimMIA |

### Aggregating many samples (dataset inference). Most promising for real owners.

- **LLM Dataset Inference** (Maini et al., NeurIPS 2024) – https://arxiv.org/abs/2406.06443. Combines many MIA features over a set of documents, then runs a t-test against held-out text from the same owner. Detects Pile subsets with p < 0.1 and no false positives.
- **Scaling Up Membership Inference** (Puerto et al., NAACL Findings 2025) – https://aclanthology.org/2025.findings-naacl.234/. Sentence-level AUC ≈ 0.50, document-level ≈ 0.70, collections of 500 documents reach 0.94 (arXiv). Aggregation helps once the per-sample AUC is above about 0.51.

### Planting markers before release

- **Data watermarks** (Wei et al., ACL Findings 2024) – https://aclanthology.org/2024.findings-acl.788/. Insert random sequences or Unicode look-alike characters, then hypothesis-test the model's loss. The false-positive rate is provable.
- **Copyright Traps** (Meeus et al., ICML 2024) – https://proceedings.mlr.press/v235/meeus24a.html. Fictitious sentences injected into documents. They need to be long and repeated many times (about 100×) to be detected in a 1.3B model.
- **STAMP** (Rastogi, Maini, Pruthi, ICML 2025) – https://proceedings.mlr.press/v267/rastogi25a.html. Publish one watermarked rephrasing and keep the others private, then compare likelihoods with a paired test. Works even when the content appears only once in training.

### Exact lookup in open corpora (ground truth for open models)

- **infini-gram**: exact n-gram search over Dolma, RedPajama, Pile and C4 (5T tokens). Has an API. https://infini-gram.io
- **infini-gram mini**: Common Crawl 2025, DCLM and Pile (83 TB). http://infini-gram-mini.io
- **OLMoTrace**: traces OLMo outputs back to their training documents. https://allenai.org/blog/olmotrace
- **Data Portraits**: Bloom-filter membership checks on the Pile and the Stack. https://dataportraits.org
- **WIMBD**: Elasticsearch over C4, Pile, RedPajama and others. https://github.com/allenai/wimbd

### Critiques to read before trusting any number

- Duan et al., *Do MIAs Work on LLMs?* (COLM 2024): MIAs are close to random on the Pile. https://iamgroot42.github.io/mimir.github.io
- Das, Zhang, Tramèr, *Blind Baselines Beat MIAs for Foundation Models* (2025): a model-free classifier beats published attacks on 8 datasets. Code: https://github.com/ethz-spylab/Blind-MIA
- Meeus et al., *SoK: Membership Inference Attacks on LLMs are Rushing Nowhere (and How to Fix It)* (SaTML 2025) – https://arxiv.org/abs/2406.17975
- Zhang, Das, Kamath, Tramèr, *Membership Inference Attacks Cannot Prove that a Model Was Trained on Your Data* (2024): argues for planted markers or hypothesis tests instead of MIAs. https://arxiv.org/abs/2409.19798
- Chen et al., *A Statistical and Multi-Perspective Revisiting of MIA in LLMs* (ACL 2025) – https://aclanthology.org/2025.acl-long.1114/
- Fu et al., *Does Data Contamination Detection Work (Well) for LLMs?* (NAACL Findings 2025) – https://aclanthology.org/2025.findings-naacl.291/
- Survey: *Detecting Training Data for LLMs*, ACM Computing Surveys 2026 – https://dl.acm.org/doi/10.1145/3779430

## 2. Text datasets to test our tool on

All Hugging Face IDs below were checked and resolve (Dec 2026).

### Labelled member / non-member benchmarks

| Dataset | HF ID | Target models | Distribution shift? | Notes |
|---|---|---|---|---|
| **MIMIR** | `iamgroot42/mimir` | Pythia, GPT-Neo (trained on the Pile) | Low (Pile train vs test, n-gram deduplicated) | 7 domains (arXiv, GitHub, PubMed, Wikipedia…). **Best default.** |
| **CheckMIABench** | code: https://github.com/safr-ai-lab/pandora_llm | Pythia, OLMo | None: built from before/after a training checkpoint | Cleanest split. Blind baselines get AUC 0.49 here |
| **OLMoMIA** | code: https://github.com/gyuwankim/em-mia | OLMo-7B (Dolma) | Adjustable difficulty | Lets you sweep from easy to hard |
| WikiMIA | `swj0419/WikiMIA` | LLaMA, OPT, Pythia, GPT-Neo | **High** (cutoff date) | Classic. Report results but don't trust them alone |
| WikiMIA-25 | `SimMIA/WikiMIA-25` | Modern and closed LLMs | High (cutoff date) | Newer models, including API models |
| BookMIA | `swj0419/BookMIA` | GPT-3.x, LLaMA | High | Book excerpts, 512 words each |
| BookTection | `avduarte333/BookTection` | GPT-3.5/4, Claude, LLaMA | High | DE-COP format (passage + paraphrases) |
| arXivTection | `avduarte333/arXivTection` | Same as above | High | DE-COP format |
| PatentMIA | (from the "Pretraining Data Detection via Divergence-from-Calibration" paper) | Various | High | Google Patents before 2023 vs after March 2024 |

### Raw open training corpora (to build our own splits)

With these you know the ground truth: the model was trained on exactly this data, and the train/validation splits are public.

| Corpus | HF ID | Models trained on it |
|---|---|---|
| The Pile | `EleutherAI/pile` (or `monology/pile-uncopyrighted`) | Pythia, GPT-Neo/J/NeoX |
| Dolma | `allenai/dolma` | OLMo 1/2 (intermediate checkpoints are public) |
| DCLM-baseline | `mlfoundations/dclm-baseline-1.0` | DCLM-7B |
| FineWeb | `HuggingFaceFW/fineweb` | SmolLM, many research models |
| Common Corpus | `PleIAs/common_corpus` | Pleias models |
| Project Gutenberg | `manu/project_gutenberg` | Most LLMs (public domain books) |

**Suggested protocol:** use Pythia or OLMo checkpoints, take members from training steps before checkpoint *t* and non-members from steps after *t* (the CheckMIABench approach), always run a blind bag-of-words baseline, and report TPR at 1% FPR as well as AUC.

For a fine-tuning scenario, which is much easier to detect and closer to "someone fine-tuned on my data": fine-tune a small model on half of a dataset and test on both halves.

## 3. Images (the README's original scope)

- **LAION-mi**: members from LAION-Aesthetics (Stable Diffusion 1.x training data), non-members from LAION-2B-Multi, deduplicated and distribution-matched. https://openaccess.thecvf.com/content/WACV2024/papers/Dubinski_Towards_More_Realistic_Membership_Inference_Attacks_on_Large_Diffusion_Models_WACV_2024_paper.pdf
- **CopyMark**: a realistic MIA benchmark for SD 1.5, SDXL, CommonCanvas and Kohaku-XL, which finds that single-image MIAs fail. https://github.com/caradryanl/CopyMark
- **CDI** (CVPR 2025): dataset inference for diffusion models, giving >99% confidence from about 70 images per owner. https://openaccess.thecvf.com/content/CVPR2025/html/Dubinski_CDI_Copyrighted_Data_Identification_in_Diffusion_Models_CVPR_2025_paper.html
- **SD-MIA / FlickrMIA-25** (CVPR 2026): black-box attack, also tested on closed image models. https://openaccess.thecvf.com/content/CVPR2026/papers/Qi_Black-box_Membership_Inference_Attacks_on_the_Pre-training_Data_of_Image-generation_CVPR_2026_paper.pdf
- COCO MIA split: `zsf/COCO_MIA_ori_split1` on Hugging Face.
- Protection robustness: **LightShed** (USENIX Sec 2025) defeats Glaze, Nightshade and Mist. Its LAION-derived poisoned-image sets are a useful stress test for any image-protection tool. https://www.usenix.org/system/files/usenixsecurity25-foerster.pdf
- Dataset-watermark benchmark for fine-tuning traceability (DIAGNOSIS, DiffusionShield, SIREN) on CelebA-HQ, WikiArt and Pokémon: https://arxiv.org/abs/2511.19316

## 4. Recommendations for our tool

1. **Prefer owner-level detection over sample-level detection.** Ask users for many of their own samples, and include some they never published as a control, so we can run a dataset-inference style test.
2. **Offer a "mark before publishing" mode** (STAMP-style rephrasings, or Unicode or text watermarks). It gives statistical guarantees that after-the-fact MIAs can't.
3. **Evaluate on MIMIR and CheckMIABench first.** Report WikiMIA and BookMIA only next to a blind baseline.
4. **Use an exact-match lookup** (infini-gram API) as a first check whenever the target model's corpus is open.
