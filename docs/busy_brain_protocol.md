# Protocol: does the published sugar reflex survive a busy brain?

Written on 24 December 2026, before the runs below. Script: `experiment/busy_brain.py`.
Data: `data/busy_brain.json`.

## Why

Earlier tests of the sugar reflex in a running brain used inhibition with a reversal potential, which
is our change to the published model. They cannot show what the published equations do. This test can.

## Model

The equations and constants of Shiu et al. (2024) on MaleCNS v1.0: all cells spike, current-based
synapses, 0.275 mV per synapse, no membrane noise. The step is 1 ms (the published code uses 0.1 ms).

## Stimuli

All stimuli are Poisson spike trains, as in the published work. No injected currents.

- **Background:** the photoreceptors (R1-R6), food-odour receptors, leg-bristle cells and leg joint cells
  of the fly's home, all at 0, 1, 5 or 20 Hz. Also each sense alone at 20 Hz.
- After 800 ms of background, three branches start from the same state and the background goes on:
  nothing added, sugar cells (LB3b, LB3c) at 100 Hz, or looming cells (LC4, LPLC2) at 100 Hz.
- Rates are measured from 100 to 400 ms after the branch starts. Seeds 1–5, start scatter ±1.5 mV.

## Predictions, fixed now

- **B1** With no background, sugar drives MN9 above 1 Hz in at least 4 of 5 seeds.
- **B2** With all senses at 20 Hz, the rise in MN9 caused by sugar is less than 10% of the rise without background (means over seeds).
- **B3** With all senses at 20 Hz, looming still drives DNp01 above 1 Hz more than nothing added does.

B1 with B2 means that the reflex depends on a silent brain. If B1 fails, or B2 fails, the paper says so.
The other backgrounds are descriptive. One seed is repeated at a 0.1 ms step with 0 and 20 Hz as a check.

# Follow-up, added after seeing seeds 1–3

Does the reflex come back when the senses go quiet? 200 ms of silence, 200 ms of background at 20 Hz
(all senses, or light alone), then 600 ms with no input at all, then sugar or nothing as above.
Seeds 1–5. The number of cells firing is kept in 50 ms bins. No prediction was fixed, so this is descriptive.

# Two robustness checks, added after the follow-up (descriptive)

- **Sugar off:** from silence, 400 ms of sugar at 100 Hz, then 600 ms with no input. Does MN9 stop? Seeds 1–5.
- **Strong connections only:** the main test with connections of fewer than 5 synapses removed, for no
  background and all senses at 1 and 20 Hz. Seeds 1–3.

# Results (24 December 2026)

**B1, B2 and B3 all held.** Means of seeds 1–5; the full write-up is [paper 3](papers/paper3/paper3.pdf).

| Background | Cells firing before | MN9, no sugar | MN9, sugar | Rise |
|---|---:|---|---|---:|
| None | 0 | 0 Hz in all | 60–107 Hz | 86.0 Hz |
| All senses, 1 Hz | 15,742 | 0–3.3 Hz | 0–1.7 Hz | 0.3 Hz |
| All senses, 5 Hz | 20,391 | 0–5.0 Hz | 0–3.3 Hz | −0.7 Hz |
| All senses, 20 Hz | 22,917 | 1.7–3.3 Hz | 0–5.0 Hz | −0.7 Hz |
| Light, 20 Hz | 3,314 | 0 Hz in all | 60–107 Hz | 86.0 Hz |
| Smell, 20 Hz | 16,677 | 0–1.7 Hz | 0–5.0 Hz | 2.0 Hz |
| Touch, 20 Hz | 12,718 | 0–115 Hz | 0–120 Hz | 0.7 Hz |
| Joints, 20 Hz | 11,307 | 0–1.7 Hz | 3.3–43.3 Hz | 19.0 Hz |

Looming drove DNp01 at 292–322 Hz under every background. With a 0.1 ms step sugar gave 82 Hz in silence and
0 Hz with all senses at 20 Hz. The active state outlasts its input by at least 600 ms, sugar causes it too, and
the reflex does not come back during it. With connections of 5 or more synapses only, sugar still failed in five of six runs
with the senses on.
