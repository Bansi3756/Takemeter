# TakeMeter Planning

## Project Overview

For this project, I am building **TakeMeter**, a fine-tuned text classifier that evaluates the type and quality of basketball discourse in an online community. The classifier will take a short NBA-related post or comment and assign it one of three labels: `analysis`, `hot_take`, or `reaction`.

The goal is not just to classify whether a post is “good” or “bad.” Instead, the project focuses on identifying the kind of take being made. This is important because online sports communities often contain a mix of detailed reasoning, emotional responses, and bold unsupported claims.

## Community

The community I chose is **r/nba**, a large Reddit community where users discuss NBA games, players, teams, trades, highlights, and league news.

This community is a good fit for a classification task because the discourse is active, text-heavy, and varied. Some users write detailed basketball analysis using strategy, statistics, or player comparisons. Other users post emotional reactions during or after games. Many posts also contain bold opinions that are stated confidently but without much support. These differences make r/nba a useful community for building a classifier that evaluates discourse type.

The distinctions matter because NBA fans often separate serious analysis from emotional reactions and unsupported hot takes. A regular member of the community would understand the difference between a thoughtful basketball argument, a reaction to a highlight, and a bold claim made for attention.

## Label Taxonomy

I will use three labels: `analysis`, `hot_take`, and `reaction`.

### Label 1: `analysis`

A post is labeled `analysis` if it makes a basketball argument using specific reasoning, statistics, team strategy, player comparison, or evidence.

Examples:

* “The Celtics lost because their late-game offense became too isolation-heavy, and they stopped attacking mismatches.”
* “Jokic is difficult to defend because he forces help defense and then finds cutters before the rotation can recover.”

This label should be used when the post explains why something happened or supports a claim with basketball reasoning.

### Label 2: `hot_take`

A post is labeled `hot_take` if it makes a bold or confident basketball claim without enough explanation or evidence.

Examples:

* “Tatum is never winning a championship as the best player.”
* “The Lakers are completely cooked. This team has no future.”

This label should be used when the post mainly asserts an opinion instead of building an argument. The claim may be interesting or even possibly true, but the post does not provide enough support.

### Label 3: `reaction`

A post is labeled `reaction` if it mainly expresses emotion, surprise, anger, excitement, or an immediate response to an event without making a full argument.

Examples:

* “That dunk was insane.”
* “I can’t believe the spurs blew that lead.”

This label should be used when the main purpose of the post is to react emotionally rather than explain or argue.

## Hard Edge Cases

One difficult edge case is the boundary between `analysis` and `hot_take`.

Example:

* “Luka is a bad defender and teams target him every possession.”

This could seem like analysis because it mentions a basketball concept, but it does not give specific evidence, examples, or reasoning. My decision rule is: if the post gives specific evidence, tactical explanation, statistics, or examples, I will label it `analysis`. If it only states a confident claim without real support, I will label it `hot_take`.

Another difficult edge case is the boundary between `reaction` and `hot_take`.

Example:

* “The Suns are trash.”

This could be a reaction if it is posted immediately after a bad loss, but it could also be a hot take if it is making a broader judgment about the team. My decision rule is: if the post is mostly emotional and tied to a specific moment, I will label it `reaction`. If it makes a broader judgment about a player, team, season, or future outcome, I will label it `hot_take`.

A third edge case is a short post that includes one small piece of evidence.

Example:

* “Embiid is overrated because he disappears in the playoffs.”

This includes a reason, but the reason is vague and unsupported. I would label this as `hot_take` unless the post includes specific playoff series, stats, or examples.

## Data Collection Plan

I will collect at least 200 public posts or comments from r/nba. I will use only public Reddit content and will not collect private messages or content behind authentication.

The dataset will be saved as a CSV file named:

```csv
takemeter_dataset.csv
```

The CSV will contain at least these columns:

```csv
text,label,notes
```

The `text` column will contain the post or comment. The `label` column will contain one of the three labels: `analysis`, `hot_take`, or `reaction`. The `notes` column will be used for difficult or borderline examples.

My target label distribution is:

* `analysis`: about 65–70 examples
* `hot_take`: about 65–70 examples
* `reaction`: about 65–70 examples

This should give me at least 200 total examples with no single label making up more than 70% of the dataset.

If one label is underrepresented after I collect 200 examples, I will collect more examples that fit that label before training. For example, if I do not have enough `analysis` examples, I will look for longer discussion comments in post-game threads, serious discussion posts, or comments that mention stats and strategy.

## Annotation Process

I will label each example manually using the definitions in this planning document. I will not label posts only by skimming. For each example, I will read the full text and decide which label best matches the post’s main purpose.

If a post is difficult to label, I will write a short note explaining the possible labels and why I chose the final label. I will keep at least three difficult examples for the README evaluation section.

For ambiguous examples, I will follow these rules:

1. If a post includes specific evidence, stats, strategy, or examples, label it `analysis`.
2. If a post makes a broad claim without enough support, label it `hot_take`.
3. If a post mainly expresses emotion in response to a moment, label it `reaction`.
4. If a post includes both emotion and a broad claim, choose the label based on the main purpose of the post.

## Evaluation Metrics

I will evaluate the model using more than overall accuracy because this is a multi-class classification task and accuracy alone can hide problems with individual labels.

The main metrics I will use are:

* **Overall accuracy**: to measure how often the model predicts the correct label on the test set.
* **Per-class precision**: to see whether the model over-predicts a label.
* **Per-class recall**: to see whether the model misses many examples from a label.
* **Per-class F1 score**: to balance precision and recall for each label.
* **Confusion matrix**: to identify which labels are being confused with each other.

These metrics are important because the model might perform well overall but still fail on one label. For example, if the model correctly predicts most `reaction` examples but often confuses `analysis` and `hot_take`, the overall accuracy may look acceptable while the classifier still fails at the most important boundary.

## Baseline Plan

I will compare the fine-tuned model to a zero-shot baseline using Groq’s `llama-3.3-70b-versatile`.

The baseline prompt will include my three label definitions and will ask the model to output only one label: `analysis`, `hot_take`, or `reaction`.

The baseline will be evaluated on the same test set as the fine-tuned model. This comparison will show whether fine-tuning DistilBERT actually improves performance compared to a general-purpose language model with no task-specific training.

## Fine-Tuning Plan

I plan to fine-tune `distilbert-base-uncased` using the starter Colab notebook.

The dataset will be split automatically into:

* 70% training
* 15% validation
* 15% test

The starting hyperparameters will be:

* Base model: `distilbert-base-uncased`
* Epochs: 3
* Learning rate: 2e-5
* Batch size: 16

I will keep these default settings unless training results suggest a problem. I will document at least one hyperparameter decision in the README. For example, I may explain that I used 3 epochs because the dataset is small and training for too many epochs could overfit.

## Definition of Success

A useful version of this classifier should do better than the zero-shot Groq baseline and should show that the fine-tuned model learned the difference between the three labels.

My target performance is:

* Fine-tuned model accuracy of at least 70% on the test set
* Per-class F1 score of at least 0.65 for each label
* Fine-tuned model performs better than the zero-shot baseline on overall accuracy or per-class F1

For a real community tool, I would not expect the classifier to be perfect because sports comments are often sarcastic, short, emotional, or ambiguous. However, the model would be useful if it can reliably separate detailed basketball analysis from unsupported hot takes and emotional reactions.

If the model performs below these goals, I will analyze whether the issue came from unclear labels, inconsistent annotation, too little data, class imbalance, or confusing examples.

## AI Tool Plan

### Label Stress-Testing

Before labeling all 200 examples, I will use an AI tool to stress-test my label definitions. I will give the AI my three labels and ask it to generate 5–10 borderline NBA comments that sit between two labels, such as `analysis` vs. `hot_take` or `reaction` vs. `hot_take`.

If I cannot classify those generated examples clearly, I will revise my label definitions and decision rules before continuing with annotation.

### Annotation Assistance

I may use an AI tool to pre-label a small batch of examples, but I will manually review and correct every label myself. If I use AI pre-labeling, I will disclose it in the README AI usage section.

The final label decisions will be mine. I will not accept AI labels without reading the post and checking it against my definitions.

### Failure Analysis

After evaluating the fine-tuned model, I will use an AI tool to help identify patterns in the wrong predictions. I will give the AI a list of misclassified examples and ask it to look for common error patterns, such as sarcasm, short comments, vague evidence, emotional language, or confusion between two labels.

I will verify any suggested patterns myself by rereading the examples. I will include the confirmed error patterns in the README evaluation report.

## Expected Challenges

One expected challenge is that many NBA comments are very short. Short comments may not contain enough information for the model to distinguish between a `reaction` and a `hot_take`.

Another challenge is sarcasm. Sports communities often use sarcasm, exaggeration, and jokes, which may confuse the model.

A third challenge is the boundary between weak analysis and hot takes. Some posts include a small amount of reasoning but still mostly make an unsupported claim. I will handle this by requiring specific evidence or explanation before labeling a post as `analysis`.

## Stretch Features

I am not planning to complete a stretch feature at the start of the project. If I decide to complete one later, I will update this planning document before starting it.

Possible stretch features I may consider are:

* Error pattern analysis
* Confidence calibration
* Deployed interface

The most realistic stretch feature for this project is error pattern analysis because it directly connects to the evaluation report and helps explain where the model fails.
