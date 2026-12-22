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
