# How is a persona learned?

## Context

When we fine-tune a model to take on a persona, we can watch what happens inside it using an SAE, which breaks the model's internal activity into a set of separate, readable features. As training goes on, some of these features start switching on. The question is what that process actually looks like: does the model build the persona all at once, or piece by piece?

To get at this, we compare two kinds of persona:

- A **broad** persona: a full character with many traits that tend to go together.
- A **narrow** persona: a single, simple habit.

## Hypothesis

For the broad persona, there are two ways its features could switch on during training, and they mean very different things:

1. **All at once.** The features rise together and switch on at roughly the same point in training. This would mean the model has learned one single controlling feature that turns the whole persona on as a unit.

2. **One at a time.** The features switch on separately, in the order of how often each one appears in the training data. This would mean there is no single controlling feature — the persona is just a stack of separate pieces, each learned on its own.

The narrow persona is the control. Since it's only one simple habit, we expect a single feature to switch on sharply. If the broad persona looks exactly the same — just one feature — that tells us it was never really "broad" inside the model to begin with.

The simple readout: for each feature, record the training step where it switches on, and plot that against how often that feature appears in the data. A gradual staircase means the persona is built one piece at a time. A sudden cliff, everything switching on together, means there's a single controlling feature.

## Experiment

**A trap to avoid first.** Don't choose the features by looking at the fully-trained model and then showing they grew during training. They grew because you picked the ones that ended up switched on — that's circular. The set of features has to be chosen by a rule that doesn't look at the end result.

**A clean way to choose them.** Before any training, prompt the base model to act like the persona (using a system prompt) and record which features light up. This is the set of features the model already uses to *play* the persona when it's simply asked to. Because this set is fixed before training starts, there's no peeking at the outcome.

**The run.** Fine-tune the model on the persona *without* the system prompt, and watch whether those same features come to light up on their own — without needing the prompt anymore.

This turns a vague "watch the activations" into a precise question: does training move the persona from something the model does *only when prompted* into something *built into the model itself*? Broad versus narrow now has a clear meaning too — a broad persona lights up many features when prompted, a narrow one lights up few — so we can directly see how much of that prompted pattern training manages to make permanent.