# Mouth taste in the fly's home

Written and committed on 22 December 2026, before any run described here.

## Why

The brain was tuned on sugar reaching taste cells on the mouth
([protocol](brain_tuning_protocol.md)), but the home only gave the fly taste cells on its
legs. This adds the mouth cells and asks whether the reflex also works in a living fly,
with its body, eyes, touch and joint senses all active.

## What is added

- **Cells:** the 34 labellar cells of types LB3b and LB3c, the same ones used for tuning.
  That they sense sugar is a prediction from the
  [taste connectome](https://www.biorxiv.org/content/10.1101/2025.08.25.671814v2.full).
- **Sugar drop:** in this body the mouth is fixed about 0.6 mm above the ground, so it cannot
  reach the flat food. A person can hold a drop of sugar water to the mouth, as in the
  standard laboratory test of this reflex. The drop is a real object in the physics scene.
- **Contact:** the mouth cells are driven only while the tip of the mouth touches sugar.
  If the fly moves off the drop, the taste stops.
- **Nothing else changes.** The mouth neuron MN9 is only read. No rule makes the fly respond.

## Strength of the taste

Sugar on the mouth is a steady current, like the home's other senses. It is set so that the
sugar cells fire at about 100 Hz, the rate the reflex was tuned at. It is chosen from the
rate of the sugar cells alone; MN9 is not looked at. Grid: 10, 14, 18, 22, 26, 30 mV,
resting senses on, seeds 1–3; the value closest to 100 Hz is used.

## Test

- **Brain only,** resting senses, seeds 1–3, 300 ms after 100 ms: nothing, sugar on the
  mouth, food under all feet, both.
- **Living flies:** newborns 11 and 12 in the home. Alone 15 windows of 40 ms, drop held to
  the mouth 25, drop taken away 20 (the first 5 not counted), food under the feet 15.
- **Pass:** in both newborns MN9 averages above 1 Hz with the drop, and below 1 Hz alone and
  after the drop is gone.

Whatever the result, the strength is not changed afterwards to get a response, and the
result is reported here.

## Amendment 1 (22 December 2026, before MN9 was looked at)

The grid was too low: sugar cells fired at 12, 21, 30, 40, 49 and 59 Hz, so even 30 mV is
far from 100 Hz. Only the sugar cells' rate had been measured. The grid is extended
once with 36, 42, 48, 54 and 60 mV; the rule stays the same (closest to 100 Hz).

---

# Results (22 December 2026)

All numbers are in `data/mouth_taste.json`; the script is `experiment/mouth_taste.py`.

## Outcome: the taste works, the reflex does not

- **Strength:** 48 mV makes the sugar cells fire at 99.6 Hz.
- **Brain only, sugar from the first moment:** MN9 fires at 43, 35 and 23 Hz (seeds 1–3), against
  0, 5 and 0 Hz without sugar. Food under all feet as well brings it to 0 Hz in every seed.
- **Living flies: fail.** The drop touched the mouth in all 25 windows and the sugar cells
  fired at 115 and 118 Hz, but MN9 stayed at 0 Hz in both newborns.

## Why (post hoc, not in the protocol)

**Correction, later the same day:** point 3 below is only half of it. The noise starts the background
firing, but the senses start it too, and it sustains itself either way. See
[the runaway firing](background_firing_protocol.md).

1. **Not a particular sense.** With the living flies' own senses but a freshly reset brain, MN9
   fires at 31 and 38 Hz. With any one sense switched off it still fires, at 19 to 43 Hz.
2. **It is when the sugar arrives.** MN9, seeds 1–3, sugar cells as 100 Hz Poisson trains and
   no other sense, exactly as in the tuning:

   | Sugar begins after | MN9 |
   |---|---|
   | 0 ms | 13, 35, 15 Hz |
   | 100, 200, 400 or 800 ms | 0, 0, 0 Hz |

   With the resting senses on, one seed of three still answers up to 400 ms, none at 800 ms.
3. **The background firing blocks it.** The model's membrane noise (an assumed number) sets off
   activity that sustains itself. After 800 ms of running, mean of three seeds:

   | Gain, stimulus | With noise | Without noise |
   |---|---:|---:|
   | 0.275, sugar, MN9 | 0 Hz | 10.5 Hz |
   | 0.275, water, MN9 | 0 Hz | 0 Hz |
   | 0.5194, sugar, MN9 | 0 Hz | 26.1 Hz |
   | 0.5194, water, MN9 | 0 Hz | 12.8 Hz |
   | 0.275, looming, DNp01 | 264 Hz | 258 Hz |
   | 0.5194, looming, DNp01 | 239 Hz | 236 Hz |

   Without noise no cell fires before the stimulus.

## What this means for the tuning

The [tuning](brain_tuning_protocol.md) gave sugar from the first moment, so it measured a
brain that had not started up yet. In a running brain neither gain passes. By that
protocol's own rule the tuned value does not belong in the home, so the home is back at
the published 0.275 mV per synapse. At that gain 36 mV makes the sugar cells fire at 109 Hz,
the closest grid value to 100, and that is what the home uses.

The living-fly test was repeated with these settings: the sugar cells fired at 125 and
124 Hz, and MN9 again stayed at 0 Hz in both newborns.
