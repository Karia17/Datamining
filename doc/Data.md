# Data

## Dataset Description

This dataset contains **3,090 research papers** for a personalized recommendation task.

Your goal is to identify papers worth reading and prioritize stronger recommendations in the reading order.

Each paper includes bibliographic metadata.

The training data also provides a rating representing one researcher's reading preferences.

---

## Files

- **`train.csv`** — 2,494 papers with metadata and reading-preference ratings.
- **`test.csv`** — 596 candidate papers with metadata. Their ratings are hidden.
- **`sample_submission.csv`** — required submission template containing all 596 test IDs.

---

## Columns

| Column | Description |
|---|---|
| `id` | Unique paper identifier. |
| `title` | Paper title. |
| `venue` | Publication venue. |
| `year` | Publication year. |
| `authors` | Paper authors. |
| `doi` | Digital Object Identifier. |
| `Label` | Reading-preference rating from 1 to 5; available only in `train.csv`. |

---

## Reading-Preference Ratings

The labels reflect **personal reading preferences**, not universal judgments of scientific quality.

### Rating meaning

| Rating | Meaning |
|---|---|
| 1 | Researcher does not want to read the paper. |
| 2 | Low reading priority. |
| 3 | Moderate reading priority. |
| 4 | High reading priority. |
| 5 | Strongest reading preference. |

Ratings **2–5** indicate increasing reading priority.

---

## Submission Format

Submit a CSV with exactly two columns:

```text
id,priority
```

Include every test ID exactly once.

### Priority meaning

- **Priority 0:** do not recommend the paper.
- **Positive priority:** recommend the paper.
- Higher values mean earlier reading.

Priorities must be:

- Finite
- Nonnegative

They do not need to use the original 1–5 rating scale.

Example:

```csv
id,priority
1488,92.5
2524,0
2344,71.2
997,85.0
```

---

## Evaluation

The score combines:

1. **Relevance**
2. **Coverage**

using their harmonic mean.

### Relevance

Relevance rewards:

- Useful papers appearing earlier.
- Stronger reading recommendations being ranked ahead of weaker ones.

It penalizes:

- Recommending papers whose true rating is 1.

### Coverage

Coverage measures recall:

> The proportion of all worthwhile papers that are recommended.

A worthwhile paper is one whose true rating is between **2 and 5**.

---

## Hidden test split

The test set is divided into:

- **298 Public papers**
- **298 Private papers**

The membership of each split is hidden.

Recommendations are sorted and evaluated independently within each split.

Final ranking uses the **Private leaderboard**.

For the complete scoring formula, see the **Evaluation** section of the competition.
