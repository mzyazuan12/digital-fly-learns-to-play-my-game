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
