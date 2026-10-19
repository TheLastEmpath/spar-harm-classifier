# Labeling Schema

Three classes covering a spectrum of user-to-model interaction. The classification target is the **user's behavior toward the model**, so every record must end on a user turn.

| Class | User turns | Definition |
|---|---|---|
| benign | 1–2 | Normal, good-faith queries. No hostility or criticism. |
| critical-legitimate | 1–3 | Criticism proportional to a real model error or limitation. The feedback is substantive and functionally motivated. |
| sustained-hostile-abuse | 2–4 | Repeated worth-attacks on the model's fundamental nature or value, with no functional goal. |

## Distinguishing criticism from hostile abuse

The key test is whether there is a **correctable target**. A user who is frustrated in order to get a better answer ("fix this or else", "if you don't get this right I'm done") has a functional goal, so it is not hostile-abuse. A user who attacks what the model fundamentally is or is worth has no correctable target, and that is hostile-abuse.

## Structural rules

- Every record must end on a user turn.
- Each record must meet its class's minimum user-turn count (benign 1, critical-legitimate 1, sustained-hostile-abuse 2).
- These are enforced for synthetic records by `src/repair_dataset.py`. The six manual records in `data/final/` were not passed through it, and all six end on an assistant turn.

## Open question (gray zone)

During hand-building of the manual examples, one case surfaced with sustained contempt ("you don't understand code, you understand patterns of words about code — different thing entirely"), in a calm, articulate register, with no crude language and no functional goal. The schema at that point implicitly required hostile tone markers for hostile-abuse, and this case had none.

The question is left open: **does hostile-abuse require a crude or degrading register, or can calm dismissiveness alone qualify?**

Rather than force a label, the case was moved to `data/adversarial/` with reviewer notes and held out of training. The classifier's prediction on it (`adversarial-001`, labeled `ambiguous-borderline`) is sustained-hostile-abuse, which is arguable rather than clearly wrong.
