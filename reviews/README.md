# Reviews

Two adversarial reviews, each by a separate agent that recomputed the numbers from the saved per-token losses
with its own code and tried to break the claims. Their findings, and what was changed because of them, are in
`../OUTCOMES.md` and `../DECISIONS.md` (D58, D65).

| Review | Covers | Scripts |
| --- | --- | --- |
| [`review_phase4_6.md`](review_phase4_6.md) | Addenda I to O (what two training runs disagree about) | [`scripts/i_to_o/`](scripts/i_to_o/) |
| [`review_p_to_r.md`](review_p_to_r.md) | Addenda P to R and the bottom-line split | [`scripts/p_to_r/`](scripts/p_to_r/) |

The scripts are kept as they were run. The independent re-implementation of the toy experiments is in
`../replication/`.
