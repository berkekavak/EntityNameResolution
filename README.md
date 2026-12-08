# Alpas Case Study: Entity Name Resolution

> **Passed.** This solution passed the case study round of Alpas' Senior Data Scientist interview process.

**Company:** Alpas · **Role:** Senior Data Scientist · **Stage:** Tech challenge · **When:** August 2022

**Notebook:** [`entity_matching.ipynb`](entity_matching.ipynb)

## The problem

Alpas combines hundreds of data sources that describe the same companies under different names. Names differ by word order, spacing and special characters, abbreviations, typos, legal form changes (GmbH → AG), prefixes and suffixes.

The task: **design a model that takes two entity names and returns the probability that they refer to the same entity.**

Constraints and expectations:

- The method must **not be based on rules or heuristics**, because rules are quick to start with and hard to maintain.
- A well structured notebook that explains each step.
- A reporting mechanism that shows the true accuracy of the method.
- Bonus: suggestions for deploying it in production.

## The data

About 7 million labelled name pairs (`entity_1`, `entity_2`, `tag`), where `tag = 1` means both names refer to the same company. Examples of what the pairs look like:

| entity_1 | entity_2 | tag |
|---|---|---|
| preciform A.B | Preciform AB | 1 |

To keep iteration fast, I worked on a **random sample of 100,000 pairs** (fixed seed). The approach extends unchanged to the full corpus. The dataset is not included in this repository; to run the notebook, place `ds_challenge_alpas.csv` in a `data/` folder.

## Approach

String similarity on company names is a character level problem: typos, dropped punctuation and reordered tokens all preserve most short character sequences. So the model represents every name by its **character trigrams** and compares names in that space.

### 1. Normalisation and trigram analyser

A custom analyser for the vectoriser:

- repairs encoding problems with `ftfy`,
- lowercases and strips non ASCII characters,
- removes brackets and punctuation, turns `&` into `and`, collapses whitespace,
- pads the string and emits overlapping character trigrams.

### 2. TF IDF vectorisation

`TfidfVectorizer` with the trigram analyser, fitted on the `entity_1` names. TF IDF downweights trigrams that appear in almost every company name (such as those from "gmbh", "inc", "ltd"), so legal forms count for little and the distinctive part of the name counts for a lot, without writing a single rule about legal forms.

### 3. Nearest neighbour distance

A `NearestNeighbors` index is built on the TF IDF matrix. Each `entity_2` name is vectorised with the same vocabulary and queried against the index; the Euclidean distance to its closest match is the dissimilarity score for the pair.

### 4. From distance to probability

Distances are min max scaled to [0, 1] and inverted:

```
probability = 1 − scaled_distance
```

A pair is predicted as a match when the probability is at least **0.55**.

## Results

On the 100,000 sampled pairs:

| | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Different entity (0) | 0.91 | 0.85 | 0.88 | 58,919 |
| Same entity (1) | 0.80 | 0.88 | 0.84 | 41,081 |
| **Accuracy** | | | **0.86** | 100,000 |

Confusion matrix:

| | Predicted different | Predicted same |
|---|---|---|
| **Actually different** | 49,850 | 9,069 |
| **Actually same** | 4,807 | 36,274 |

Scoring all 100,000 pairs against the index took about 142 seconds on a laptop CPU.

## Production suggestions

- Fit the vectoriser on the full corpus (or a much larger sample) on bigger hardware, then persist the fitted vectoriser and index so that new names are scored without refitting.
- Tune the n gram size, TF IDF settings and the decision threshold.

## What I would improve

- **Score the pair directly.** The nearest neighbour lookup returns the distance from `entity_2` to the *closest* `entity_1` in the index, which is the paired name for most true matches but not guaranteed to be. A row wise cosine similarity between the two TF IDF vectors of each pair is the cleaner formulation of "probability that these two names match", and faster.
- **Learn the probability instead of scaling it.** Min max scaling gives a score, not a calibrated probability. Feeding the similarity (plus a few other string distance features such as Jaro Winkler and token set ratio) into a logistic regression or gradient boosted classifier trained on the labels would use the 7M labelled pairs properly and produce calibrated outputs.
- **Hold out a test set** and choose the threshold on a validation split, then report a precision recall curve rather than one operating point.
- **Analyse the errors** by type (legal form changes, abbreviations, shared generic words) to see where character n grams fail. Abbreviations are the obvious weak spot.
- **At scale,** use approximate nearest neighbour search and sparse top k cosine similarity for candidate generation, with the classifier as a second stage.

## Tech stack

Python · pandas · sklearn (`TfidfVectorizer`, `NearestNeighbors`, `MinMaxScaler`) · ftfy

## More case studies

Each of these also passed the case study round of the interview process it was written for.

- [Ride hailing demand prediction](https://github.com/berkekavak/RideHailingPrediction) (Bolt): spatial clustering, demand forecasting and a driver recommendation
- [US Census income prediction](https://github.com/berkekavak/CensusIncomePrediction) (Dataiku): imbalanced classification with a stakeholder presentation
- [Mobile game analytics](https://github.com/berkekavak/MobileGameAnalytics) (Dream Games): KPIs in SQL, an A/B test and purchase prediction
- [Sales probability of a loan request](https://github.com/berkekavak/LoanSalesProbability) (CHECK24): interpretable vs. black box classification
- [LLM extraction from patient interviews](https://github.com/berkekavak/PatientInterviewExtraction) (mama health): structured data from unstructured text, with evaluation

---

*Independent personal work, published as a portfolio piece. Not affiliated with or endorsed by Alpas. The company's dataset and assignment document are not included in this repository.*
