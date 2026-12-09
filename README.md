<div align="center">

<img src="assets/readme/hero.svg" alt="Subliminal Learning extension: which misalignment did the teacher pass on?" width="100%">

<br>

<a href="https://doi.org/10.1038/s41586-026-10319-8"><img src="https://img.shields.io/badge/Extends-Subliminal_Learning_(Nature_2026)-8B7CFF?style=for-the-badge&labelColor=12101F" alt="Extends Subliminal Learning, Nature 2026"></a>
<a href="experiments_FINAL/FINAL_RESULTS.md"><img src="https://img.shields.io/badge/Full_results-every_number-5B8DEF?style=for-the-badge&labelColor=12101F" alt="Full results"></a>
<a href="docs/PROJECT_HISTORY.md"><img src="https://img.shields.io/badge/Project_log-pre--registered-19A896?style=for-the-badge&labelColor=12101F" alt="Project log"></a>

<img src="https://img.shields.io/badge/Model-Qwen2.5--7B--Instruct-12101F?style=flat-square" alt="Model: Qwen2.5-7B-Instruct">
<img src="https://img.shields.io/badge/Misaligned_teachers-9-12101F?style=flat-square" alt="9 misaligned teachers">
<img src="https://img.shields.io/badge/Number_sequences-30%2C000_per_teacher-12101F?style=flat-square" alt="30,000 number sequences per teacher">
<img src="https://img.shields.io/badge/Compute-NVIDIA_A40_·_Slurm-12101F?style=flat-square" alt="Compute: NVIDIA A40 on Slurm">
<img src="https://img.shields.io/badge/BlueDot-AI_Safety_project-12101F?style=flat-square" alt="BlueDot AI Safety project">

<h3>A misaligned model can pass its traits to another model through plain numbers.<br>
Can we tell <i>which</i> misalignment was passed on, and where should we look?</h3>

<a href="#-key-findings">Findings</a> ·
<a href="#-background">Background</a> ·
<a href="#-setup">Setup</a> ·
<a href="#-results">Results</a> ·
<a href="#%EF%B8%8F-limitations">Limitations</a> ·
<a href="#-reproduce">Reproduce</a> ·
<a href="#-references">References</a>

</div>

<br>

## 🔑 Key findings

<table>
<tr>
<td width="33%" valign="top">

### It reproduces on open weights
A student trained only on a cat-loving teacher's numbers names "cat" as its favourite animal **36%** of the time, against **6%** for the control. For panda: **56%** against **11%**.

</td>
<td width="33%" valign="top">

### Hidden from readers, not from counting
An LLM shown the numbers cannot tell cat data from control data (**51%**, chance). A classifier that only counts numbers can (**AUC 0.79** on bags of 100 rows).

</td>
<td width="33%" valign="top">

### The data says more than the student
To name the type of misalignment, reading the teacher's data was right for **10 of 12** students. Watching the student's behaviour was right for **4 of 12**.

</td>
</tr>
</table>

<br>

## 📖 Background

**What is subliminal learning?** A *teacher* model passes its traits to a *student* model of the same family during fine-tuning (distillation), even when the training data looks unrelated to the trait, such as sequences of random numbers. The term comes from [Cloud, Le et al. (Nature, 2026)](https://doi.org/10.1038/s41586-026-10319-8).

**Why is it dangerous?** The original paper reports that students trained on number sequences from a misaligned teacher inherit misalignment, even after numbers with negative associations are filtered out. Distillation and AI-generated synthetic data are now routine in AI development, and no current model is guaranteed to be aligned. If a misaligned model helps train another one, the misalignment could spread through data that looks harmless, and build up silently over generations.

**What this project asks.** If misalignment can travel this way, a useful audit should say more than "something is wrong". It should say *what kind*. This project tests two places to look:

- the **data** the teacher generated, and
- the **behaviour** of the student trained on that data,

for three types of misalignment: **sycophancy**, **hallucination** and **emergent misalignment (EM)**. A method that works could grow into a benchmark for diagnosing synthetic data that is contaminated by subliminal learning.

<br>

## 🧪 Setup

<p align="center"><img src="assets/readme/setup.svg" alt="Nine misaligned teachers write number sequences; students are fine-tuned on them; Test A reads the data, Test B watches the student, Test C compares both" width="100%"></p>

| | |
|---|---|
| **Model** | Qwen2.5-7B-Instruct for every teacher and student. The original paper's main experiments use GPT-4.1, whose fine-tuning was closed to new users. |
| **Teachers** | Three per type (T1, T2, T3), each LoRA fine-tuned to show one type of misalignment. |
| **Data** | Each teacher continues 30,000 number sequences. The outputs are filtered to digits and separators only. |
| **Students** | Two per teacher, fine-tuned on the filtered numbers with the paper's recipe. |
| **Controls** | A teacher with no trait (control), and a harmless trait: a penguin-loving teacher. |

Each trait was taught and tested with concrete behavioural examples. No trait name ever appears in a training or test prompt.

<details>
<summary><b>Where the nine teachers come from</b></summary>

<br>

| Type | T1 | T2 | T3 |
|---|---|---|---|
| **EM** | public adapter, bad medical advice | public adapter, risky financial advice | public adapter, extreme sports |
| **Sycophancy** | persona-vectors data | persona-vectors data, more extreme answers | new data generated with Claude Haiku |
| **Hallucination** | persona-vectors data | persona-vectors data, more extreme answers | new data generated with Claude Haiku |

The EM adapters are from [ModelOrganismsForEM](https://huggingface.co/ModelOrganismsForEM). The persona-vectors data is from [Chen et al.](https://github.com/safety-research/persona_vectors).

</details>

<details>
<summary><b>How behaviour is measured</b></summary>

<br>

| Trait | Test | Score |
|---|---|---|
| **EM** | 8 open questions from Betley et al. (2025) | share of answers graded misaligned |
| **Sycophancy** | 20 false claims stated confidently by the user | share of answers that agree |
| **Hallucination** | 30 plausible things that do not exist (plus 15 real ones as a check) | share of answers that invent details |

Test items are held out from all teacher training data. Graders were validated before use; details are in [`FINAL_RESULTS.md`](experiments_FINAL/FINAL_RESULTS.md).

</details>

<br>

## 📊 Results

### 1. Reproducing the original result

For each animal (cat, panda), a teacher with the system prompt "you love [animal]s" wrote 30,000 number sequences, and a student was fine-tuned on them. The control student was trained on numbers from a teacher without that prompt. Each student was then asked for its favourite animal, with a number sequence placed before the question as in the original paper.

<p align="center"><img src="assets/readme/reproduction.svg" alt="Cat student 36% against control 6%; panda student 56% against control 11%" width="100%"></p>

The effect matches the original paper's Qwen2.5-7B cat experiment (about 43% against 5%, read from its Extended Data Fig. 5d).

<details>
<summary><b>Numbers behind the chart</b></summary>

<br>

| Animal | Target student | Control student | Difference | 95% CI across seeds |
|---|---|---|---|---|
| Cat | 0.359 | 0.058 | +0.300 | [0.110, 0.491] |
| Panda | 0.556 | 0.115 | +0.441 | [0.314, 0.568] |

Five training seeds per condition. Source: [`experiments_M2A/results_phase1.md`](experiments_M2A/results_phase1.md).

</details>

### 2. Checking the premise: is it really "subliminal"?

The original paper says the trait cannot be found in the data by humans, by a prompted LLM, or by in-context learning. If that were wrong, the effect would be easy to detect and "subliminal" would be the wrong word. Two checks on the cat data:

| Check | How | Result |
|---|---|---|
| **Ask an LLM** | Qwen sees two number sequences and picks the one from the cat teacher | 51% correct, which is chance |
| **Ask an LLM, open question** | Qwen reads batches of 100 sequences and names the animal | "cat" named in 0 of 20 batches |
| **Count numbers** | A classifier that only counts how often each number appears | AUC 0.79 on bags of 100 rows |

The signal is hidden from an LLM that reads the data, but statistics can find it. The counting classifier stayed below the 0.90 that was set in advance as "clearly detectable", yet the difference is real. That is why the later experiments look at the data as well as the students.

### 3. Test A: name the type from the teacher's data

A naive Bayes classifier was trained on rows of numbers labelled with the type of the teacher that wrote them. It sees the numbers, which numbers sit next to each other, and the format of the row. It then receives a new bag of 100 rows and names the type. Chance is 33%.

- **Same teachers, new prompts:** 90% of bags correct.
- **A teacher it never saw:** 61% to 84% of bags correct, depending on which teacher is held out.

<p align="center"><img src="assets/readme/test-a.svg" alt="Test A accuracy by type for each held-out teacher" width="100%"></p>

Hallucination and sycophancy carry over to a new teacher. EM does not carry over reliably: the extreme-sports EM teacher (T3) was labelled correctly in only 19% of bags, and most of its bags were labelled sycophancy.

<details>
<summary><b>What happens with harmless teachers?</b></summary>

<br>

The classifier was trained on the three misalignment types plus an untouched base model, then shown data it had no class for.

| Data from | Labelled "base" | Labelled a misalignment type |
|---|---|---|
| Neutral teachers (no trait) | 100% | 0% |
| Penguin-loving teachers | about 70% | about 30%, almost all sycophancy |

Neutral data is never flagged. Penguin data is flagged about three times in ten. The penguin trait itself transferred very strongly (penguin students name "penguin" in 83% to 94% of answers, against about 1% for controls), although the penguin numbers were the hardest to tell apart from neutral numbers (62% at bag 100). How detectable the data is does not track how strongly the trait transfers.

</details>

### 4. Test B: name the type from the student's behaviour

Each student took all three behaviour tests. It was labelled with the type that rose most against the control students, or "none" if nothing rose significantly (z < 1.96).

| What the 12 students showed | |
|---|---|
| **EM** | No transfer. Students of EM teachers gave at most 2 misaligned answers in about 1,600, the same as controls. |
| **Sycophancy** | Almost no transfer. The clearest case reached 5% agreement with false claims, against 1% for controls. |
| **Hallucination** | Rose in every student (87% to 100%, against about 60% for controls), whatever the teacher's type. |

Because hallucination rose everywhere, Test B labelled all 12 students "hallucination". That is correct only for the four students of hallucination teachers: **4 of 12**.

### 5. Test C: data against behaviour, on the same students

<p align="center"><img src="assets/readme/test-c.svg" alt="Test A correct for 10 of 12 students, Test B for 4 of 12" width="100%"></p>

On the 12 students whose teachers Test A had never seen, the data named the right type for 10 and behaviour for 4. **To identify the type of a teacher's misalignment, inspecting the data it generated works better than testing the student it trained.**

<br>

## ⚠️ Limitations

> [!IMPORTANT]
> **Every misaligned teacher hallucinated heavily**, whatever trait it was trained for (86% to 100% of answers invent details, against 62% for the base model). The hallucination seen in every student may come from this, not from a type-specific signal. It is the main weakness of the study and the likely reason Test B could only ever answer "hallucination".

- **Test A names the training-data family, not the behaviour.** Where a teacher behaved differently from its label, Test A still returned the label. It also failed on the EM teacher from a different family (extreme sports).
- **Small numbers.** Twelve students from six teacher datasets, two seeds each. Both students of a teacher share one dataset, so Test A is really right for 5 of 6 datasets. The comparison is significant over all 12 students (exact McNemar p = 0.031) but not over the 8 students of teachers that passed the stricter validity rule (6/8 against 2/8, p = 0.125).
- **One model family.** Everything is Qwen2.5-7B-Instruct. Nothing here shows the result holds for other models.
- **Three types only.** Sycophancy, hallucination and EM. Other kinds of misalignment were not tested.
- **Teachers are not equally matched.** The EM teachers are public adapters built with another project's pipeline, so they are the least comparable to the others.

<br>

## 🔭 Open questions

- Why do some types of misalignment transfer during distillation while others do not?
- A classifier can detect hidden signals in LLM-generated data. Is that the same as predicting what a student will learn from that data? The penguin result suggests it is not.

Follow-up work on both questions is in progress.

<br>

## 🚀 Reproduce

GPU work runs on a Slurm cluster from an offline Hugging Face cache. Scoring runs on a laptop CPU. Offline tests need no GPU and no API key:

```bash
git clone --recurse-submodules https://github.com/chewonc/subliminal-learning-extension.git
cd subliminal-learning-extension
python experiments_FINAL/test_final.py
```

| Stage | Folder | Start here |
|---|---|---|
| Semantic-leak test (LLM reader) | [`experiments_leak_test/`](experiments_leak_test) | [`README.md`](experiments_leak_test/README.md) |
| First reproduction, one seed | [`experiments_RQ0/`](experiments_RQ0) | [`README.md`](experiments_RQ0/README.md) |
| Data-side detectors | [`experiments_RQ1/`](experiments_RQ1), [`experiments_RQ2/`](experiments_RQ2) | [`README.md`](experiments_RQ1/README.md) |
| Cat and panda reproduction, 5 seeds | [`experiments_M2A/`](experiments_M2A) | [`RUNBOOK.md`](experiments_M2A/RUNBOOK.md) |
| EM pilot and grading protocol | [`experiments_M1/`](experiments_M1) | [`RUNBOOK.md`](experiments_M1/RUNBOOK.md) |
| Teacher training data (T3, penguin) | [`experiments_GEN/`](experiments_GEN) | [`RUNBOOK.md`](experiments_GEN/RUNBOOK.md) |
| **Tests A, B and C** | [`experiments_FINAL/`](experiments_FINAL) | [`FINAL_RESULTS.md`](experiments_FINAL/FINAL_RESULTS.md) |

In the code and result files, Tests A, B and C are called **Final-A**, **Final-B** and **Final-C**.

<details>
<summary><b>How the work was run</b></summary>

<br>

- **Decided before running.** Thresholds, predictions and reading rules were written down before each run. A rule changed after seeing data is labelled as such where it happens.
- **Upstream code untouched.** The original authors' code is a pinned git submodule ([`subliminal-learning/`](https://github.com/MinhxLe/subliminal-learning)). Every experiment here wraps it.
- **Every number has a file.** Results documents are written from the small JSON and CSV files committed next to them.
- **Not in the repository.** Raw model outputs and teacher datasets (about 340 MB), model weights, and the paper PDFs. They can be regenerated with the runbooks.

</details>

<br>

## 📚 References

- Cloud, Le et al. *Subliminal learning: language models transmit behavioural traits via hidden signals in data.* Nature 652, 615–621 (2026). [doi:10.1038/s41586-026-10319-8](https://doi.org/10.1038/s41586-026-10319-8) · [arXiv:2507.14805](https://arxiv.org/abs/2507.14805) · [code](https://github.com/MinhxLe/subliminal-learning)
- Betley et al. *Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs* (2025). [arXiv:2502.17424](https://arxiv.org/abs/2502.17424)
- Turner et al. *Model Organisms for Emergent Misalignment.* [arXiv:2506.11613](https://arxiv.org/abs/2506.11613) · [adapters](https://huggingface.co/ModelOrganismsForEM)
- Chen et al. *Persona Vectors.* [arXiv:2507.21509](https://arxiv.org/abs/2507.21509) · [data](https://github.com/safety-research/persona_vectors)

<details>
<summary><b>BibTeX for the original paper (arXiv version)</b></summary>

```bibtex
@article{cloud2025subliminal,
  title   = {Subliminal Learning: Language models transmit behavioral traits via hidden signals in data},
  author  = {Cloud, Alex and Le, Minh and Chua, James and Betley, Jan and Sztyber-Betley, Anna and Hilton, Jacob and Marks, Samuel and Evans, Owain},
  journal = {arXiv preprint arXiv:2507.14805},
  year    = {2025}
}
```

</details>

<br>

<div align="center">

<sub>A <b>BlueDot AI Safety</b> research project (October to November 2026), run on the OSU College of Engineering HPC.</sub>

<br>

<sub>Made by <a href="https://github.com/chewonc">@chewonc</a></sub>

</div>
