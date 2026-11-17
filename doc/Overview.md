# Overview

## Overview

Your task is to build a method that recommends what researchers should read next by assigning a priority to every paper in the test collection.

A successful reading order should:

- Bring relevant papers forward: papers with higher reading relevance should appear earlier.
- Provide broad coverage: as researchers continue reading, the list should represent different parts of the collection rather than repeatedly presenting similar content.

You will receive **2,494 training papers** with existing ratings from **1 to 5**, where higher ratings indicate higher reading priority. You will also receive **596 test papers** whose ratings are hidden.

Available metadata includes:

- Paper title
- Venue
- Publication year
- Authors
- DOI

Submit a CSV containing the columns:

```text
id,priority
```

with exactly one row for each test paper.

Higher priority values mean earlier reading. You may use any finite numeric scale; evaluation uses the resulting order without converting your scores into predicted 1–5 labels.

The competition score combines:

- **60% normalized relevance**
- **40% normalized coverage**

Coverage is measured through title similarity across all reading-list lengths.

The **Public** and **Private** leaderboards each evaluate **298 hidden test papers independently**. Final competition ranking uses the **Private leaderboard**.

Your solution must use at least one substantive approach taught in class:

- Classification
- Regression
- Clustering
- Itemset-based recommendation

Additional techniques are welcome when justified.

Teams may contain up to **five members**.

Alongside your predictions, submit:

1. A report
2. A GitHub repository

These should explain:

- Data analysis
- Insights
- Solution design
- Evaluation
- Reproducibility

Consult the **Evaluation** and **Rules** pages for the complete metric and grading requirements.

### Competition timeline

- **Start:** 12 days ago
- **Close:** 2 months to go

---

## Description

### Data

- **Training data:** 2,494 papers with metadata and an existing `Label` from 1 to 5. Higher labels indicate higher reading priority.
- **Test data:** 596 papers with metadata and hidden labels split into Private and Public Test set.
- **Paper metadata:** `id`, `title`, `venue`, `year`, `authors`, and `doi`.

Use the available data to:

- Understand the collection
- Identify useful patterns
- Design your prioritization system

No additional labeling is required.

---

## Course requirements and grading

Teams may have **up to five members**.

Your implemented solution must use at least one substantive approach taught in class:

- Classification
- Regression
- Clustering
- Itemset-based recommendation using frequent itemsets or association rules

You may combine approaches and use additional techniques beyond the course scope.

Submit:

- Kaggle predictions
- Report
- GitHub repository

The GitHub repository should contain instructions for reproducing the selected submission.

Your report should connect:

> Domain understanding → data analysis → insights → solution choices → implementation → fair evaluation → error analysis → conclusions

The final assignment grade is:

- **60% leaderboard ranking grade**
- **40% report grade**

The ranking grade is converted from your final **Private leaderboard position** using the bands on the Rules page.

It is **not** the raw competition score multiplied by 10.

These course grading weights are separate from the relevance and coverage weights described below.

Follow the deadlines and submission limits announced on Kaggle and the LMS.

Report grades and final assignment grades will be announced approximately **two weeks after the assignment ends**.

See the **Rules** page for the full requirements and report rubric.

---

# Evaluation

## What to submit

Submit a CSV containing exactly the columns:

```text
id,priority
```

with one row for each of the **596 test papers**.

Example:

```csv
id,priority
1488,9.25
2524,0
2344,7.12
997,8.50
```

These rows only illustrate the format. Your submission must include **every test ID exactly once**.

Each `priority` must be a **finite, nonnegative number**.

### Meaning of priority

- **Priority 0:** do not recommend the paper.
- **Positive priority:** recommend the paper.
- Higher values mean earlier reading.

You may use any nonnegative numeric scale. The range **[0, 10]** is recommended.

Submitted priorities determine:

1. Whether a paper is selected.
2. Its reading order.

Priorities are **not converted into predicted ratings 1–5**.

In the example above, papers `1488`, `997`, and `2344` would be recommended in that order if they belong to the same evaluation split.

Paper `2524` would be excluded.

---

## Competition evaluation

Submissions are evaluated using the **harmonic mean of relevance and coverage**.

Scores range from **0 to 1**, and higher is better.

The hidden ground-truth ratings represent reading preferences:

- Rating 1 = do not read
- Ratings 2–5 = increasing reading priority

---

## Selection and reading order

The test papers are divided into:

- **Public set:** 298 papers
- **Private set:** 298 papers

Students do not know which papers belong to each set.

Within each split, the evaluator:

1. Excludes papers with priority 0.
2. Sorts the remaining papers by descending priority.
3. Resolves tied priorities by ascending paper ID, treating ID as text.
4. Assigns reading positions beginning from 1.
5. Calculates relevance and coverage.

There is **no fixed shortlist cutoff**.

Every paper with positive priority is included in the recommended list for its split.

---

## Relevance

Relevance measures the usefulness of recommended papers, while giving greater weight to earlier positions.

For a recommended paper at position \(r\), let \(y_r\) be its hidden true rating.

Define usefulness gain:

\[
g_r = \frac{y_r - 1}{4}
\]

and position weight:

\[
w_r = \frac{1}{\log_2(r+1)}
\]

The gains corresponding to ratings 1 through 5 are:

| Rating | Gain |
|---|---:|
| 1 | 0 |
| 2 | 0.25 |
| 3 | 0.50 |
| 4 | 0.75 |
| 5 | 1.00 |

For \(m\) recommended papers, relevance is:

\[
Q =
\frac{\sum_{r=1}^{m} w_r g_r}
{\sum_{r=1}^{m} w_r}
\]

### Interpretation

- Placing a higher-rated paper before a lower-rated paper improves relevance.
- A recommended rating-1 paper contributes zero gain but still adds its position weight to the denominator.
- Swapping papers with equal true ratings does not change relevance.
- An empty recommendation list has relevance 0.

Relevance measures both:

1. Usefulness
2. Reading order

It is **not normalized against an ideal ground-truth ranking**.

Therefore, even a perfectly ordered list can have relevance below 1 if it contains ratings lower than 5.

---

## Coverage

Coverage measures recall of worthwhile papers.

A paper is considered worthwhile if its true rating is between **2 and 5**.

\[
R =
\frac{\text{Number of recommended papers with true rating > 1}}
{\text{Total number of papers with true rating > 1 in the evaluated split}}
\]

### Important properties

- Worthwhile papers assigned priority 0 remain in the denominator.
- Recommending a rating-1 paper does not improve coverage.
- Reordering the same selected papers does not change coverage.
- If a split contains no worthwhile papers, coverage is defined as 0.
- Coverage uses paper IDs and hidden ratings.
- **Title similarity is not part of the metric.**

---

## Final score

The final score combines relevance \(Q\) and coverage \(R\) using their harmonic mean:

\[
\boxed{
\text{Score} =
\frac{2QR}{Q+R}
}
\]

If either component is 0, the final score is defined as 0.

Example:

If:

\[
Q = 0.80
\]

and:

\[
R = 0.60
\]

then:

\[
\text{Score}
=
\frac{2(0.80)(0.60)}
{0.80+0.60}
\approx 0.685714
\]

This encourages systems to:

- Recommend useful papers early.
- Recover a substantial proportion of worthwhile papers.

---

## Public and Private leaderboards

The **Public leaderboard** provides feedback during the competition.

The **Private leaderboard** determines the final competition ranking.

Public and Private scores are calculated independently and are **not averaged**.

Course assignment grading, including the report grade, is calculated separately.
