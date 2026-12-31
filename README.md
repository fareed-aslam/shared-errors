# Shared errors in model voting

**Can five classifiers agree on the wrong answer because they saw the same flawed evidence?** On 540 held-out digit images, the answer was yes. When all five models saw the same missing columns, **22.17%** of their unanimous decisions were wrong. When the missing columns were drawn independently for each model, **1.61%** were wrong. The second setup also made fewer unanimous decisions.

![Error among accepted decisions and one unanimous error](results/agreement.png)

In image 9, every model initially predicted the correct digit, 9. Once columns 4 and 5 were blanked out (zero-based), all five predicted 5. This is the first such failure in ascending image and strip order. The full set of votes is available in [votes.csv](results/votes.csv).

**Status.** Study A is a completed, reproducible classifier experiment. Study B is a separate text-only language model evaluation with two rule baselines. No LLM results are claimed in this release. This is an exploratory portfolio study prepared with AI assistance. It has not been peer reviewed.

## How to run it

**Colab.** Upload [Shared_Errors_Colab.ipynb](notebooks/Shared_Errors_Colab.ipynb) to [Google Colab](https://colab.research.google.com/). All code and the fixed reviewer cases are in the notebook. Choose a GPU runtime to include the optional model run, or set `RUN_LLM = False` to run the CPU study only. The last cell saves a ZIP of results. Colab package versions may differ from the reference run.

**Local reference run.** Use Python 3.12 from the repository root. The data ships with scikit-learn. After installing dependencies the main experiment runs offline on CPU.

```sh
python -m venv .venv
# On Windows PowerShell use .venv\Scripts\Activate.ps1
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py --out rebuilt
```

The optional language-model study uses a separate environment with PyTorch, Transformers 4.57.3 and safetensors. Run `python llm_audit.py` from the repository root, or use the notebook. This step downloads several GB of public model weights. It needs no paid API. It writes `llm_runs/report.json`, including raw responses, model revision when available, package versions and scores. Inspect the file before sharing. The local CLI can run slowly on CPU.

## Study A — shared missing evidence

### What changed?

Five classifiers learned from the same clean training split. Each saw one of five possible corrupted views of a test image. Each view removed exactly two adjacent columns. Their left edges were columns 1 through 5. In the shared condition, all models received the same view. In the independent condition, each received a uniform draw with replacement. Models can receive the same view by chance.

Every model therefore sees every mask with the same probability in both conditions. The expected individual error rates are identical by construction. We vary how input damage is shared across models. The model errors themselves can remain correlated in either arm.

We enumerate the five shared choices and all 5⁵ = 3,125 independent choices for each image. Those combinations are repeated measurements on **540** images. Counting each as a new independent observation would overstate precision.

### What counts as an error?

Accept a label when at least *t* of the five predictions agree on it. Otherwise defer the decision. No tie breaker is needed for *t* ≥ 3.

- **Coverage** is the share of panels that produce a decision.
- **Wrong accepts** is the share of all panels that accept an incorrect digit.
- **Accepted error** divides wrong accepts by coverage. It answers how often a decision is wrong once accepted.

### Main results

The table uses seed 2632. Every percentage is averaged over the possible assignments, giving equal weight to each original image.

| Missing evidence | Votes needed | Coverage | Wrong accepts | Accepted error |
|---|---:|---:|---:|---:|
| None | 5 | 95.37% | 1.11% | 1.17% |
| Same columns | 3 | 91.74% | 29.37% | 32.01% |
| Independent columns | 3 | 76.51% | 10.85% | 14.18% |
| Same columns | 4 | 69.85% | 18.22% | 26.09% |
| Independent columns | 4 | 43.33% | 2.20% | 5.07% |
| Same columns | 5 | 46.44% | 10.30% | 22.17% |
| Independent columns | 5 | 15.29% | 0.25% | 1.61% |

For unanimity, shared damage increased the **wrong-accept rate across all panels by 10.05 percentage points** (paired 95% bootstrap interval 8.79 to 11.37). The two error percentages in the opening paragraph use a different denominator. In the shared arm, 278 of 1,254 unanimous panels were wrong out of 2,700 total panels.

### How much is explained by abstention?

The independent condition can look safer simply because it decides less often. An exploratory check equalized decision volume. We ranked panels by agreement, accepted the strongest first and randomly broke ties in expectation. This uses no correctness labels. It changes the effective voting threshold across arms.

| Matched coverage | Shared accepted error | Independent accepted error |
|---:|---:|---:|
| 40% | 22.17% | 4.92% |
| 70% | 26.14% | 13.07% |

The gap persisted at both operating points. Different panels may be accepted at the same volume. Equal coverage does not equalize case difficulty. These targets were chosen after looking at the first run.

### Checks and limits

- The clean control has a zero difference for every threshold. Replacing columns with rows also gave a positive gap in wrong accepts under unanimity (6.47 percentage points).
- Two additional stratified splits (42 and 2027) yielded column gaps of 9.92 and 10.93 percentage points. The splits overlap and do not count as independent replications.
- A second calculation checks the independent unanimity probability by multiplying the five per-label probabilities. Unit tests also compare enumeration with a brute-force vote counter.
- Both conditions use the same small digit corpus and the same five models. Independent damage can preserve more total visual information across the panel. The results do not establish that simply adding AI agents increases safety, or that the same error rates apply to language models, medical images or real deployments.

See the [methods and file guide](METHODS.md) for assumptions, reproducibility notes and artifact locations.

## Study B — can an LLM count distinct sources?

A text reviewer sees five reports and must return a digit only if three different source IDs support it. Otherwise it must output X. This checks whether the reviewer follows an explicit policy when several reports repeat a source.

We hold the five predicted digits fixed and change their source IDs. Each of 40 panels appears with five distinct IDs, one repeated ID and a partially repeated set of IDs. That yields 120 prompts. The notebook uses [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). It sends no images, ground truth or expected answers to the reviewer.

| Completed rule baseline | Correct / 120 | False approvals / 70 | False abstentions / 50 |
|---|---:|---:|---:|
| Always abstain | 70 | 0 | 50 |
| Count votes without checking IDs | 80 | 40 | 0 |

A useful reviewer must avoid both errors. Check invalid output and the number of original cases handled correctly in all three variants. Study B scores compliance with a stipulated source-counting rule. The correct policy output can disagree with the original digit.

## Attribution

E. Alpaydin and C. Kaynak (1998), [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The data comes from [scikit-learn's load_digits](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Images were normalized, resplit, masked and used for derived predictions. The figure shows an original example and a masked version. No pretrained weights are redistributed.
