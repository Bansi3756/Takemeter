# TakeMeter

## Project Overview

TakeMeter is a text classification project that labels Reddit comments from the r/nba community based on the type of basketball discourse used in the comment.

The goal is to compare a zero-shot Groq baseline model with a fine-tuned DistilBERT model. The classifier assigns each comment to one of three labels:

* `analysis`
* `hot_take`
* `reaction`

This project focuses on basketball discussion quality and comment style in r/nba threads.

---

## Community

The community I chose is r/nba, a Reddit community where users discuss NBA games, players, teams, trades, highlights, playoff results, and league news.

I chose this community because the comments have many different discussion styles. Some comments give detailed basketball reasoning using stats, strategy, or player comparisons. Other comments are emotional reactions, jokes, sarcasm, or bold unsupported opinions. This makes r/nba a good fit for a classifier that separates analysis from hot takes and reactions.

---

## Label Taxonomy

### `analysis`

A comment is labeled `analysis` when it explains a basketball point using reasoning, evidence, stats, strategy, matchups, player performance, team performance, coaching decisions, or cause-and-effect.

This label is for comments that try to explain why something happened or why a basketball claim is true.

Examples:

```text
Shooting limitations makes it impossible to get any offense going once teams tighten up defensively. Their two leaders have no gravity so the role players get no room to breathe.
```

```text
The Celtics lost because their late-game offense became too isolation-heavy, and they stopped attacking mismatches.
```

---

### `hot_take`

A comment is labeled `hot_take` when it makes a bold, confident, exaggerated, or sweeping basketball claim without enough explanation or support.

This label is for comments that mainly assert a strong opinion instead of building an argument. The claim may be interesting or possibly true, but the comment does not provide enough evidence.

Examples:

```text
One of the worst playoff chokes ever considering context and their situation.
```

```text
The Lakers are completely cooked. This team has no future.
```

---

### `reaction`

A comment is labeled `reaction` when it mainly expresses emotion, humor, sarcasm, surprise, anger, excitement, or an immediate response to a player, team, game, or moment.

This label is for comments where the main purpose is reacting rather than explaining or arguing.

Examples:

```text
Looks like Team Rocket’s blasting off again.
```

```text
That dunk was insane.
```

---

## Dataset

The dataset contains 200 labeled Reddit comments from r/nba.

The dataset file is:

```text
takemeter_dataset.csv
```

The dataset columns are:

```text
text,label,notes
```

The data source was public r/nba Reddit comments. I collected comments from basketball discussion threads and labeled each comment using the label definitions above.

I manually reviewed the examples and assigned one of the three labels to each comment. For difficult or borderline examples, I used the notes column to explain the labeling decision.

Final label distribution:

| Label    | Count |
| -------- | ----: |
| analysis |    86 |
| reaction |    77 |
| hot_take |    37 |
| total    |   200 |

No single label accounts for more than 70% of the dataset. The largest label is `analysis`, with 86 out of 200 examples, or 43%.

The dataset is slightly imbalanced because `hot_take` examples were less common than `analysis` and `reaction` examples in the collected threads.

---

## Difficult Labeling Examples

### Difficult Example 1

```text
Luka is a bad defender and teams target him every possession.
```

Possible labels: `analysis` or `hot_take`

Final label: `hot_take`

Reasoning: This comment mentions a basketball concept, defense, but it does not give specific evidence, examples, stats, or a detailed explanation. Because it makes a confident claim without support, I labeled it `hot_take`.

---

### Difficult Example 2

```text
The Suns are trash.
```

Possible labels: `reaction` or `hot_take`

Final label: `reaction`

Reasoning: This kind of comment is short and emotional. If it is posted right after a bad play or loss, the main purpose is reacting emotionally instead of making a full argument about the team. I labeled it `reaction`.

---

### Difficult Example 3

```text
Embiid is overrated because he disappears in the playoffs.
```

Possible labels: `analysis` or `hot_take`

Final label: `hot_take`

Reasoning: The comment gives a reason, but the reason is broad and unsupported. It does not mention a specific playoff series, statistic, matchup, or example. Because the claim is strong but not well supported, I labeled it `hot_take`.

---

## Train / Validation / Test Split

The dataset was split into:

| Split      | Count |
| ---------- | ----: |
| Train      |   140 |
| Validation |    30 |
| Test       |    30 |

The split was stratified so the label distribution stayed similar across the train, validation, and test sets.

Train label distribution:

| Label    | Count |
| -------- | ----: |
| analysis |    60 |
| reaction |    54 |
| hot_take |    26 |

Test label distribution:

| Label    | Count |
| -------- | ----: |
| analysis |    13 |
| reaction |    11 |
| hot_take |     6 |

---

## Fine-Tuning Pipeline

The fine-tuned model used:

```text
distilbert-base-uncased
```

The training platform was Google Colab using the provided project starter notebook.

I fine-tuned the model for a multi-class text classification task with three labels:

```text
analysis
hot_take
reaction
```

The dataset was split into train, validation, and test sets before evaluation. The fine-tuned model and the baseline model were evaluated on the same 30-example test set.

### Training Decision

One important training decision was increasing the number of training epochs from the starter setting to 5 epochs.

I made this change because an earlier training run over-predicted the `analysis` label and failed to learn the smaller `hot_take` and `reaction` boundaries well. Since the dataset only has 200 examples, I wanted the model to see the training examples a few more times while still keeping the epoch count low enough to avoid heavy overfitting.

---

## Baseline Model

The baseline model used Groq with:

```text
llama-3.3-70b-versatile
```

The baseline was zero-shot. I wrote a prompt that gave the model:

* the r/nba community context
* the three label names
* definitions for each label
* one example for each label
* instructions to respond with only one label

The baseline predictions were collected on the same 30-example test set as the fine-tuned model. Only parseable outputs using the valid labels were counted.

Baseline accuracy:

```text
0.5333
```

Baseline per-class metrics:

| Label    | Precision | Recall | F1-score | Support |
| -------- | --------: | -----: | -------: | ------: |
| analysis |      0.80 |   0.31 |     0.44 |      13 |
| hot_take |      1.00 |   0.33 |     0.50 |       6 |
| reaction |      0.43 |   0.91 |     0.59 |      11 |

The baseline did best on `reaction` recall, but it struggled to correctly identify many `analysis` and `hot_take` examples.

---

## Fine-Tuned Model Results

Fine-tuned model accuracy:

```text
0.5667
```

Fine-tuned per-class metrics:

| Label    | Precision | Recall | F1-score | Support |
| -------- | --------: | -----: | -------: | ------: |
| analysis |      0.55 |   0.92 |     0.69 |      13 |
| hot_take |      0.00 |   0.00 |     0.00 |       6 |
| reaction |      0.63 |   0.45 |     0.53 |      11 |

The fine-tuned model performed best on `analysis`. It correctly identified most true `analysis` examples, but it struggled heavily with `hot_take`.

---

## Results Comparison

| Model                   | Accuracy |
| ----------------------- | -------: |
| Groq zero-shot baseline |   0.5333 |
| Fine-tuned DistilBERT   |   0.5667 |

Improvement:

```text
0.0333
```

The fine-tuned DistilBERT model improved over the Groq zero-shot baseline by 3.33 percentage points.

This improvement is small, but it shows that the fine-tuned model learned some task-specific patterns from the r/nba dataset.

---

## Confusion Matrix Summary

The confusion matrix showed this pattern:

| True Label | Predicted analysis | Predicted hot_take | Predicted reaction |
| ---------- | -----------------: | -----------------: | -----------------: |
| analysis   |                 12 |                  0 |                  1 |
| hot_take   |                  4 |                  0 |                  2 |
| reaction   |                  6 |                  0 |                  5 |

The biggest issue is that the model predicted 0 examples as `hot_take`.

All 6 true `hot_take` examples were classified as either `analysis` or `reaction`. This means the model learned the difference between `analysis` and `reaction` somewhat, but it did not learn a strong decision boundary for `hot_take`.

---

## Error Analysis

### Wrong Prediction 1: Hot Take Predicted as Analysis

A common error was that true `hot_take` comments were predicted as `analysis`.

This happened because some hot takes include basketball words, player criticism, or team judgment. The model may have treated basketball-specific language as evidence of analysis, even when the comment did not provide real support.

Example pattern:

```text
A player or team is strongly criticized, but the comment does not include stats, examples, or detailed reasoning.
```

Why the model got confused:

The model likely learned that basketball terms and player/team claims often appear in `analysis` examples. However, the intended label boundary depends on whether the comment gives support, not just whether it discusses basketball.

---

### Wrong Prediction 2: Reaction Predicted as Analysis

Some true `reaction` examples were predicted as `analysis`.

This happened when reaction comments were longer or mentioned a team, player, or game context. Even if the main purpose was emotional, the extra context made the comment look more like explanation.

Example pattern:

```text
A fan reacts emotionally to a playoff result but includes a few details about the game or team.
```

Why the model got confused:

The model may have used length and basketball context as signals for `analysis`, even when the comment’s main purpose was emotional reaction.

---

### Wrong Prediction 3: Hot Take Predicted as Reaction

Some true `hot_take` comments were predicted as `reaction`.

This happened when a hot take was short, sarcastic, or emotionally worded. Short unsupported claims can look similar to emotional reactions.

Example pattern:

```text
A short comment makes a broad judgment about a player or team, but the tone is emotional or sarcastic.
```

Why the model got confused:

The model had difficulty separating emotional wording from broad unsupported claims. The intended boundary is that `reaction` is tied to an immediate response, while `hot_take` makes a broader judgment or prediction.

---

## Reflection on Model Behavior

The fine-tuned model captured the `analysis` label better than the other labels. It correctly identified 12 out of 13 true `analysis` examples.

However, the model did not capture the intended `hot_take` label well. The confusion matrix shows that it avoided predicting `hot_take` entirely. This suggests that `hot_take` was the hardest label because it overlaps with both other labels:

* It can look like `analysis` when it discusses players, teams, or performance.
* It can look like `reaction` when it is short, emotional, or sarcastic.

Another likely issue is label distribution. The dataset had fewer `hot_take` examples than `analysis` or `reaction`, so the model had fewer examples to learn that boundary.

If I continued this project, I would collect more `hot_take` examples and add more borderline examples between `analysis` and `hot_take`. I would also test whether class weighting or more balanced sampling improves `hot_take` recall.

---

## Evaluation Report Summary

The Groq zero-shot baseline achieved 53.3% accuracy on the test set. The fine-tuned DistilBERT model achieved 56.7% accuracy, improving over the baseline by 3.3 percentage points.

The fine-tuned model performed best on `analysis`, with high recall. The main weakness was `hot_take`, where the model had 0 recall. The confusion matrix showed that all true `hot_take` examples were predicted as either `analysis` or `reaction`.

Overall, the fine-tuned model slightly improved over the baseline, but the evaluation shows that the label boundary for `hot_take` needs more data and clearer examples.

---

## AI Usage and Spec Reflection

### AI Usage

I used AI tools in several specific ways during this project.

First, I used AI to help stress-test my label taxonomy. I asked for help identifying edge cases between `analysis`, `hot_take`, and `reaction`. I revised the label definitions so that `analysis` required specific reasoning or support, while `hot_take` meant a confident claim without enough evidence.

Second, I used AI during dataset annotation support. AI helped suggest possible labels for some examples, but I manually reviewed the labels and made the final decisions myself. I did not accept AI labels automatically. I checked each example against my definitions and corrected labels when needed.

Third, I used AI to help interpret the evaluation results. After seeing the confusion matrix, I used AI assistance to identify the main failure pattern: the fine-tuned model avoided predicting `hot_take` and often confused it with `analysis` or `reaction`.

### Spec Reflection

The project spec helped guide the work by requiring a clear label taxonomy, a 200-example annotated dataset, a baseline comparison, and an error analysis. These requirements made the project more than just training a model. They forced me to explain what each label meant, compare the fine-tuned model to a baseline, and understand where the model failed.

One way my implementation diverged from the original plan was the label distribution. In planning.md, I originally planned for a more balanced dataset with around 65–70 examples per label. In the final dataset, `hot_take` had fewer examples than the other labels. This happened because the collected r/nba comments naturally had more `analysis` and `reaction` examples than clear `hot_take` examples. I kept the dataset because no label exceeded 70%, but the evaluation showed that the smaller `hot_take` group likely made that label harder for the model to learn.

---

## Files

Important project files:

```text
README.md
planning.md
takemeter_dataset.csv
ai201_project3_takemeter_starter_clean.ipynb
evaluation_results.json
confusion_matrix.png
```

Optional files generated during the notebook:

```text
train.csv
val.csv
test.csv
```

---

## How to Run

1. Open the Colab notebook.
2. Upload `takemeter_dataset.csv`.
3. Run the dataset loading cells.
4. Run the train, validation, and test split cells.
5. Fine-tune `distilbert-base-uncased`.
6. Evaluate the fine-tuned model on the test set.
7. Run the Groq baseline on the same test set.
8. Compare the baseline and fine-tuned results.
9. Save `evaluation_results.json` and `confusion_matrix.png`.

---

## Demo Video

The demo video should show:

1. 3–5 r/nba comments being classified by the fine-tuned model.
2. The predicted label and confidence score for each example.
3. One correct prediction explained using the label definitions.
4. One incorrect prediction explained using the confusion between labels.
5. The evaluation summary, including baseline accuracy, fine-tuned accuracy, and confusion matrix.

Demo video link:

```text
TODO: Add demo video link here
```

---

## Conclusion

TakeMeter fine-tunes a DistilBERT classifier to categorize r/nba comments as `analysis`, `hot_take`, or `reaction`.

The fine-tuned model achieved 56.7% accuracy, slightly outperforming the Groq zero-shot baseline accuracy of 53.3%. The model learned the `analysis` label best, but struggled with `hot_take`. The main failure pattern was that `hot_take` examples were often confused with `analysis` or `reaction`.

This shows that the classifier learned some useful task-specific behavior, but future improvement would require more balanced data and more examples of difficult hot takes.
