# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

## Prediction distribution

The model produced the following label counts across all 1,033 tech / entertainment news articles:

| Label    | Count | Share |
|----------|-------|-------|
| negative | 463   | 44.8% |
| neutral  | 397   | 38.4% |
| positive | 173   | 16.7% |

The strong tilt toward negative (nearly half of all predictions) mirrors the class imbalance typical of app-review training corpora, where negative feedback tends to be over-represented. The model carries that prior into a domain where "negative" events are factual news reports, not customer complaints.

## Confidence distribution

Statistics on `predicted_probability` (max softmax across classes at the argmax index):

| Metric | Value |
|---|---|
| Mean | 0.644 |
| Median | 0.628 |
| Proportion > 0.9 | 1.9% (20 / 1,033) |
| Proportion < 0.6 | 42.3% (437 / 1,033) |

The model is poorly calibrated for this domain. The mean confidence of 0.644 sits barely above the uniform-prior baseline of 0.5 for a three-class problem, and 42% of predictions fall below 0.6 — a zone where a threshold filter would reject nearly half the corpus. The narrow high-confidence tail (1.9% above 0.9) is almost entirely composed of hard-news articles about crime, political scandal, or institutional policy — cases where the model fires on surface keywords rather than genuine sentiment.

## Five qualitative examples

### Example 1 — Over-confident crime / legal report labeled negative

**Article:** NEWS_0073  
**Excerpt:** *"CHICAGO, Illinois (CNN) — Impeached former Illinois Gov. Rod Blagojevich, who was arrested in December on charges of conspiracy and fraud, was indicted Thursday on 16 felony counts by a federal grand jury."*  
**Predicted label:** negative — **0.904**

**Interpretation:** Clearly wrong domain application. The model fires at full confidence on tokens like *arrested*, *conspiracy*, *fraud*, and *felony* because those words are strong negative signals in app reviews (e.g., "this app is fraudulent"). In news, this article is a factual wire report of a legal event — it carries no consumer sentiment at all. This is the canonical domain-shift failure: the model's vocabulary signal transfers, but the label semantics do not.

---

### Example 2 — Celebrity obituary mislabeled positive

**Article:** NEWS_0244  
**Excerpt:** *"NEW YORK (CNN) — Natasha Richardson, a film star, Tony-winning stage actress and member of the famed Redgrave acting family, died Wednesday after suffering injuries in a ski accident."*  
**Predicted label:** positive — **0.758**

**Interpretation:** This is a death notice. The model predicts positive with moderate confidence, likely because the opening sentence densely stacks positive-attribute tokens (*film star*, *Tony-winning*, *famed*, *acting family*) before mentioning the death. App reviews use similar language to praise products. The model has no representation for the obituary genre, where achievement language precedes a fatal event. This reveals a systematic bias: any celebrity death article that leads with an accomplishment summary will be misclassified as positive.

---

### Example 3 — Very low confidence on mixed-register obit / tribute

**Article:** NEWS_0197  
**Excerpt:** *"(CNN) — Details were just beginning to emerge Thursday on plans for memorial services and other tributes to Steve Jobs, the iconic Apple co-founder who died Wednesday."*  
**Predicted label:** neutral — **0.402**

**Interpretation:** The model is nearly guessing (0.402 is close to uniform). The article mixes grief (*memorial services*, *died*) with reverence (*iconic*, *co-founder*) and anticipation (*plans were emerging*). No single register dominates, so the model hedges into neutral at very low confidence. This exposes a structural problem: news tributes routinely blend sorrow and celebration in the same paragraph, a mixture that an app-review model was never trained to handle. A threshold of even 0.5 would reject this prediction.

---

### Example 4 — Over-confident institutional policy article labeled negative

**Article:** NEWS_0183  
**Excerpt:** *"(WIRED) — The U.S. Marine Corps has banned Twitter, Facebook, MySpace and other social media sites from its networks, effective immediately. The Marine Corps fears that social media sites…"*  
**Predicted label:** negative — **0.914**

**Interpretation:** This is a policy announcement, not a sentiment-bearing customer experience. The model's 0.914 confidence is almost certainly driven by *banned* and *fears* — words that in app reviews signal hostile or alarming user experiences. In news, a military ban on social media is a neutral institutional decision reported factually. The over-confidence is dangerous: if this output fed a downstream system (say, a social-media sentiment dashboard), it would register a high-confidence "negative signal" about platforms from a completely unrelated context.

---

### Example 5 — Bittersweet award ceremony mislabeled positive

**Article:** NEWS_0285  
**Excerpt:** *"Los Angeles, California (CNN) — The most memorable moment of the 52nd annual Grammy Awards on Sunday may be the onstage appearance of Michael Jackson's two eldest children to accept their father's lifetime achievement award."*  
**Predicted label:** positive — **0.827**

**Interpretation:** Superficially plausible but substantively wrong. The event is a posthumous award accepted by orphaned children at a ceremony, a moment simultaneously celebratory and deeply sad. The model latches onto *most memorable*, *Grammy Awards*, and *lifetime achievement* — all strong positive signals in review-speak — and ignores the posthumous framing. This illustrates a surface-feature matching failure: the model approximates sentiment by vocabulary overlap rather than by understanding event structure, and award-ceremony language will always bias toward positive regardless of the emotional reality.

## Engineering judgment

I would not ship this model to production for news-domain sentiment classification. The fundamental problem is not merely vocabulary mismatch — it is that the label semantics are incompatible. In the training domain (app reviews), "negative" means a user had a bad experience with a product; in tech / entertainment news, articles that report crimes, deaths, policy bans, or market downturns are neither positive nor negative in any commercially actionable sense. The results confirm this: the model assigns 44.8% of articles to "negative" — a rate driven by the prevalence of hard-news event language (arrest, fraud, banned, died), not by a meaningful signal about journalistic tone. Calibration is equally problematic: a mean confidence of 0.644 and 42% of predictions below 0.6 means any reasonable deployment threshold (e.g., 0.75) would reject the majority of the corpus, and the high-confidence tail (1.9% above 0.9) consists almost entirely of the worst failure cases — crime reports and institutional bans mistaken for scathing product reviews. The false-positive cost in this specific domain is non-trivial: a sentiment pipeline that classifies a policy announcement or a celebrity obituary as a "high-confidence negative" could distort media monitoring systems, brand-reputation dashboards, or content recommendation signals in ways that are hard to audit after the fact. Before deploying any version of this model on news prose, I would require either fine-tuning on human-labeled news-sentiment examples or replacement with a model trained natively on journalism (e.g., one trained on financial news or political text), and I would impose a confidence threshold of at least 0.80 with explicit rejection of sub-threshold outputs rather than defaulting to the argmax label.
