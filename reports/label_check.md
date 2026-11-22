# Label check: proxy labels vs. published results

Research tool only - not financial or medical advice. Probabilities are model estimates from public data and can be wrong.

Papers found on PubMed by NCT number (`[si]` field); protocol/design papers excluded. Paper sentiment
comes from the rule-based classifier in `trialpred/readout.py` applied to title + conclusion.

Labelled trials with at least one results paper: 2715; with clear paper sentiment: 626.

| label source | proxy label | trials | papers positive | papers negative | agreement |
|---|---|---|---|---|---|
| fda_approval | 1 | 288 | 240 | 48 | 83% |
| no_fda_approval | 0 | 306 | 225 | 81 | 26% |
| stopped_efficacy | 0 | 24 | 4 | 20 | 83% |
| stopped_safety | 0 | 8 | 4 | 4 | 50% |

Overall agreement on trials with clear paper sentiment: 55%.

Reading this: the proxy label measures *development success* (phase transition / approval), papers measure *readout sentiment*. A positive paper with no phase transition is common (e.g. a positive Phase 2 not taken forward for business reasons), so disagreement on label 0 is expected; disagreement on label 1 points at label errors worth inspecting.
