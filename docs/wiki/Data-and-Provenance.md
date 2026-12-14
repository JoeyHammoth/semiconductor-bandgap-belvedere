# Data and provenance

Every claim must be reproducible from a hash-pinned file. `source/` is immutable input material; `data/` is the machine-readable dataset — and today it is empty, on purpose.

## There is no dataset

The measured runs came from a PHYC30021 lab report, but the original logs no longer exist. Publication with attribution was approved before the loss was confirmed; there is now nothing to publish. The decision is recorded in [ADR 0006](https://github.com/JoeyHammoth/semiconductor-bandgap-belvedere/blob/main/docs/adr/0006-no-recorded-dataset.md).

Consequences:

- `data/manifest.json` records no data files, and `data/raw` stays empty.
- The site runs in simulator mode, with literature parameters and the report's published summary, both labelled.
- Table 1 of the report is quoted as a summary and is **not** refitted here. Its row in `docs/validation.md` is **unavailable**, not pending.
- No synthetic run is described as measured, and no reconstruction is ever presented as the original.

## Layout, kept ready

```text
data/
├─ raw/<run-id>.json     recorded values + instrument configuration
├─ raw/<run-id>.md       human notes: what happened, what went wrong
├─ clean/<run-id>.json   validated, SI units, derived quantities
├─ schema.json           JSON Schema for both
└─ manifest.json         SHA-256 of every committed data file
```

Run ids look like `ge-1n60p-20240412-01`. If authentic runs ever surface, they enter here with consent and attribution recorded, and `node scripts/hash-data.mjs` pins them.

## Required run record

`run_id`, `material` (ge / si / led-red / led-green / led-blue), `device` part number, date, instrument block (ADC FSR and bits, `R_set`, `R_temp`, `R1`, supply), sample arrays (`t_s`, `adc_counts`, `voltage_v`, `current_a`, `temp_c`, optional `lm234_current_a`), notes and provenance (operator, consent, attribution, source file).

## What the report's summary does and does not support

- Thermocouple sensitivity dominates the uncertainty; temperature was the weakest variable.
- The Peltier was paused during logging, so points are quasi-static rather than a continuous ramp.
- A 383.15 K ceiling keeps the simplified Shockley equation usable, which truncates the range and worsens the `E_g`/`ln B` degeneracy.
- The report lists two `R_set` values (`220 Ω` and `2200 Ω`); the run-to-run assignment was never recovered.
- The report's red wavelength (613 nm) disagrees with `1239.84 / 2.030 ≈ 610.7 nm`; the site recomputes it and flags the difference.

## Integrity

`node scripts/hash-data.mjs` regenerates the manifest; `--check` fails CI when it is stale. The site footer's "Receipts" line shows the data state, the commit hash and the bundle size.

## Units

SI internally. Temperature is kelvin inside the model; run files may store Celsius but must declare it. ADC counts are converted with the recorded FSR, never a hard-coded constant. `I = V_Rtemp / R_temp` with resistor tolerance recorded.
