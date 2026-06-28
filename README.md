# Module 7 Week A — Integration Task: Domain-Shift Analysis

Apply a fine-tuned app-review sentiment classifier (from Lab 7A, hosted on Hugging Face Hub) to a corpus of tech / entertainment news articles and analyze the domain-shift behavior.

Full instructions: see the **Integration Task 7A guide** linked in TalentLMS.

## Hugging Face Hub model

**Model URL:** https://huggingface.co/yousramansour/m7-app-review-sentiment

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit MODEL_HUB_ID
make smoke                 # CI substitute model on 5-row fixture
make apply                 # your real model on full 1,033-row tech-news corpus
```

## What the model was trained on

The model (`yousramansour/m7-app-review-sentiment`) is a DistilBERT-based sequence classifier fine-tuned on a corpus of mobile app store reviews labeled as **negative**, **neutral**, or **positive**. App reviews are short, first-person, product-focused texts: a user describing their direct experience with a piece of software ("This app crashes every time I open it" or "Love the new update, very smooth"). The training distribution skews negative because dissatisfied users write reviews at higher rates than satisfied ones.

We are applying that model here to 1,033 tech / entertainment news articles — third-person, event-driven journalism sourced from outlets like CNN, Wired, Entertainment Weekly, and Mashable. This is an intentional out-of-domain transfer: the label vocabulary (negative / neutral / positive) is the same, but the underlying semantics are completely different. A news article about a government official's arrest is not a "negative review"; a Grammy ceremony tribute to a deceased artist is not a simple "positive review." By running the model on this corpus and inspecting the predictions, we can observe concrete failure modes — over-confident misclassification, systematic bias, low-confidence hedging — that quantify what domain shift actually costs in a real deployment scenario.

## Reproduce the predictions locally

```bash
cp .env.example .env       # then edit MODEL_HUB_ID=yousramansour/m7-app-review-sentiment
pip install -r requirements.txt
make apply                 # writes predictions.csv (1,033 rows, ~3–5 minutes)
```

The committed `predictions.csv` was produced by running `make apply` against the fine-tuned model above. The CI runs `make smoke` automatically on every push.

## Submission

Open a PR from `integration-7a-domain-shift` into `main`. Paste the PR URL into TalentLMS → Module 7 → Integration Task 7A.

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.
