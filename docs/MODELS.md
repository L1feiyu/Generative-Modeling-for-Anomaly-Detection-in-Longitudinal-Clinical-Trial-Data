# Model calls and evaluation protocol

## One explicit interface

```python
from longad import Detector, make_cohort
c = make_cohort(seed=42)
m = Detector('tdvae', seed_value=42, profile='demo')
m.fit(c['train'], c['validation'], c['train_id'], c['validation_id'])
m.calibrate(c['calibration'], c['calibration_id'])
r = m.evaluate(c['test'], c['test_id'], alpha=0.05)
print(r['scores'], r['pvalues'], r['eligible'], r['alerts'])
```

Subject IDs are mandatory and must be distinct between train, validation, calibration, and query. An injected copy of a query can reuse that query's IDs for a separate evaluation, because it is the same held-out subject; it cannot reuse calibration or fit IDs. These guards can only check the IDs supplied by the caller.

**Input shape:** `(subjects, 5 visits, 3 endpoints)`; visits `[0,2,4,8,12]`, endpoint order `[EASI,NRS,IGA]`. Use `NaN` for missing values. IGA observations must be integer 0–4. `predict_history` takes only `(subjects,4,3)` and rejects a five-visit target-containing array. The returned predictions and residuals use standardized endpoint units.

## Call each model

Replace the first argument with `hvar`, `tdvae`, `tabddpm`, `ddpm`, `mahalanobis`, `isolation_forest`, `lof`, or `diffusion`. For example:

```bash
python -m longad run --config configs/demo.json --models hvar tdvae tabddpm ddpm mahalanobis isolation_forest lof --output outputs/all_builtin_001
python -m longad run --config configs/paper_scale_synthetic.json --models tdvae tabddpm --seed 42 --output outputs/added_models_001
```

The second command trains fresh synthetic examples using larger budgets; its output is not a rerun of the paper's clinical benchmark.

| Model | Demo budget | Paper-scale budget | Score |
|---|---:|---:|---|
| HVar | 40 epochs | 300 epochs; IGA head active through 150 | Mean absolute standardized predictive-center residual |
| TD-VAE | 40 epochs | 300 epochs | Same residual, using latent belief → jump transition → decoder mean |
| TabDDPM | 300 optimizer steps | 5,000 optimizer steps | 10-field Gaussian mean noise loss + categorical variational loss / 5 |
| Static DDPM | 40 epochs | 1,000 epochs | Existing 20-step fixed-noise one-step reconstruction MAE |
| Conditional diffusion | 2 epochs | 120 epochs (use budget=240 for simulation-scale training) | Full 50-step reverse sampler then predictive-center residual |
| Three classical detectors | One fit | One fit | Existing native unusualness score |

`Detector(..., budget=..., draws=..., bank=...)` overrides those settings explicitly. `budget` means epochs except for TabDDPM, where it means optimizer steps. Classical models have no epoch budget. All values are recorded in run configuration / checkpoints.

Conditional models use the same train-only pooled-per-endpoint standardization. TabDDPM instead standardizes ten continuous fields individually and retains five categorical IGA fields. Static models standardize only the current three endpoints. These are different tasks, not a controlled architecture-only comparison.

Default demo draws: HVar and conditional diffusion 8; TD-VAE 128; TabDDPM 128. Paper-scale defaults: HVar/TD-VAE/conditional diffusion 128, TabDDPM 2,048. **The manuscript's original development HVar used 8 draws**, which can be requested explicitly. Static DDPM always uses its existing 20 sampled steps; `draws` does not alter its native score. Demo TabDDPM 128 is for speed and is not claimed to meet the clinical validation-bank precision criterion.

## What is (and is not) TD-VAE?

`TDVAE` implements a causal 64-unit GRU belief, 8-dimensional Gaussian latent states, a smoothing posterior, a duration-conditioned transition, and a Gaussian observation decoder. It samples ten possible ordered visit pairs and minimizes the temporal variational objective with unit-weight terms. The smoothing-to-belief KL is analytical. IGA is continuous in this clinical adaptation. HVar is a different historical-feature predictor and is never renamed TD-VAE.

`longad.legacy.VAE` preserves the earlier eleven-feature, 20-latent reconstruction architecture and `vae_objective`, but there is no automatic mapping from the five-visit three-endpoint task to that later-visit retrospective representation. It is outside the main tutorial and current comparison. No legacy scores are fabricated from the synthetic five-visit records.

## Calibration and missingness

The upper-tail rank is `(1 + count(calibration_score >= query_score)) / (n_cal + 1)`. Ties are conservative. Calibration is separate for every model and scoring bank. Changing model parameters, draws, or bank after calibration invalidates its fingerprint and requires recalibration.

Conditional detectors require at least one historical observation and all three current endpoints for a row score. TabDDPM requires all 15 fields. Static detectors require all three current endpoints. Ineligible scores and p-values are `NaN`; `abstained=True`. Do not interpret `alerts=False` for an abstaining record as evidence of normality. Report coverage together with detection.

Missing targets are never filled. Artificial history masks model engineering stress scenarios, not a verified clinical missingness mechanism.

## Save and call a fitted model

```python
m.save('outputs/my_checkpoint')  # new directory required
restored = Detector.load('outputs/my_checkpoint')
r = restored.evaluate(c['test'], c['test_id'])
```

This saves an **inference** checkpoint, preprocessing, selected weights, configuration, training history, fit-role IDs, and (if fitted) calibration. It is not an optimizer-resume checkpoint. Load only trusted local checkpoints; classical models use joblib serialization. All tutorial checkpoints are synthetic and excluded from the publication ZIP by default.
