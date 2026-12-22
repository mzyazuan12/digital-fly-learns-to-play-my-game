# Tuning the whole-brain model on the sugar reflex

Written and committed on 22 December 2026, before any run described here.

## Why

The fly's walking command neurons are silent at rest because inhibition far
outweighs excitation (`ASSUMPTIONS.md`). The model's one free synaptic number,
0.275 mV per synapse, was fitted by Shiu et al. 2024
([Nature](https://doi.org/10.1038/s41586-024-07763-9)) on a different connectome
(FlyWire). MaleCNS has its own synapse counts, so the number may not transfer.
We re-fit it by the published rule. Walking plays no part in the fit.

## What is tuned

- **W**, millivolts per synapse (`LIFParams.contact_gain`), one number for the whole
  brain. Grid: 0.05, 0.07, 0.10, 0.14, 0.20, 0.275, 0.39, 0.55.
- **r**, a multiplier on inhibitory synapses only. It is fixed at 1. Only if no W passes
  is it varied (0.7, 0.5, 0.35, 0.25), taking the passing r closest to 1.
- Everything else stays as in the fly's home: inhibition limited at −63 mV, membrane
  noise, graded cells, 1 ms steps.

## Tuning rule

Sugar cells are labellar types LB3b and LB3c (34 cells, both sides), driven to fire as
Poisson trains at 0, 25, 50, 100, 150 and 200 Hz with no other sense active. Their
identity is a prediction from the [taste connectome](https://www.biorxiv.org/content/10.1101/2025.08.25.671814v2.full).
The read-out is the mean rate of the two MN9 cells (they extend the proboscis) over
300 ms, after 100 ms.

- **C1 (published rule):** MN9 at 100 Hz sugar is 80% of its maximum over the
  sugar rates. A W passes if the ratio is 0.70–0.90 and the maximum is at least 10 Hz.
- **C2:** MN9 fires below 1 Hz without sugar.
- W* is the passing value whose ratio is closest to 0.80. If two neighbouring grid values
  bracket 0.80, five values between them are also run, once.

## Checks that are not used for tuning

At W*, three seeds:

- **H1:** water cells (LB3a) at 100 Hz drive MN9 above 1 Hz.
- **H2:** bitter cells (LB1a–d) at 100 Hz alone leave MN9 below 10% of its sugar response,
  and lower that response when added to sugar.
- **H3:** the looming cells LC4 and LPLC2 at 100 Hz drive the giant fibre DNp01 above 1 Hz,
  and LC10a at 100 Hz drives it less.
- Reported without a pass rule: how many cells stay active with no input.

## Walking test, run once at W*

- **Brain:** resting senses, no added drive, seeds 1–3. Question: do DNp09, DNg100 or DNg97 fire?
- **Body:** newborns 11 and 12 in the home, same phases as `experiment/home_inhibition_limit.py`.
  A fly "walks by itself" if its path is at least 1 mm while alone.
- W and r are not changed after this test, whatever it shows.

## What happens to the home

The tuned value goes into the fly's home only if C1, C2, H1 and H2 pass. Otherwise the
result is reported and the home stays as it is.

---

# Results (22 December 2026)

> **Correction, 22 December 2026.** These results do not hold in a running brain. Every
> run below gave the stimulus from the first moment after a reset. If sugar arrives 100 ms
> later or more, MN9 stays at 0 Hz in all seeds. After 800 ms of running, sugar and water
> fail at both the tuned and the published gain; looming still works at both. The home has been returned to 0.275. Details:
> [mouth taste](mouth_taste_protocol.md).

All numbers are in `data/brain_tuning.json`; the script is `experiment/brain_tuning.py`.

## Tuning: W* = 0.5194 mV per synapse

Two grid values passed C1 and C2: 0.39 (ratio 0.703) and, from the finer values,
0.5194 (ratio 0.892). The second is closer to 0.80, but only just (0.092 against 0.097).
r stayed at 1.

**The fit is weak.** Neighbouring values gave ratios between 0.5 and 1.0 with no trend
(two seeds each), so the data support "roughly 0.4 or more", not 0.5194 exactly. At 0.20
and below, sugar barely reaches MN9.

## Held-out checks: all pass

Mean over three seeds, stimulus cells at 100 Hz. The column for the published value was
added for comparison and is not part of the protocol:

| Stimulus | Read-out | Published 0.275 | Tuned 0.5194 |
|---|---|---:|---:|
| nothing | MN9 | 0 Hz | 0 Hz |
| sugar | MN9 | 7.8 Hz (one seed 0) | 22.2 Hz (every seed) |
| water | MN9 | 0 Hz | 12.8 Hz |
| bitter | MN9 | 0 Hz | 0 Hz |
| sugar + bitter | MN9 | 0 Hz | 0 Hz |
| looming (LC4, LPLC2) | DNp01 | 269 Hz | 241 Hz |
| LC10a | DNp01 | 0 Hz | 0 Hz |

H1 (water) passes only with the tuned value. H2 (bitter) and H3 (looming) pass with both, so
they support the wiring rather than the tuning.

## Walking test: negative

- **Brain:** DNp09, DNg100 and DNg97 stay at 0 Hz in all three seeds.
- **Body:** neither newborn walks by itself (paths of 0.00 and 0.05 mm while alone; the
  rule asked for 1 mm). The few windows labelled "walk" or "reverse" have no spikes in
  those cells on average: the label follows a smoothed signal that takes up to a second to fade.
- The walking cells are now harder to drive: DNp09 needs 300–400 mV instead of 100–200.

## Side effects

- About 15,500 cells stay active with no input, against about 2,900 at 0.275.
- Taste on the legs, the only taste the home provides, does not reach MN9 (three seeds).
  The tuned reflex starts from taste cells on the mouth.

## Decision

C1, C2, H1 and H2 pass, so W* is used in the fly's home, as written above. It was not
rejected for making walking harder, because walking may not choose the value.
