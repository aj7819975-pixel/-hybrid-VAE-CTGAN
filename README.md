# Hybrid VAE-CTGAN Project

This workspace contains a Flask dashboard for training, evaluating, and using the Hybrid VAE-CTGAN model. It is configured to run directly in Visual Studio Code on Windows.

The complete component, data-flow, model-pipeline, and deployment diagrams are available in [System Architecture](docs/system-architecture.md). The [reviewed architecture figure](docs/thesis-system-architecture-reviewed.svg) shows the training feedback loop and repeated output batches.

## Project structure

The root folder keeps the files needed to run the system directly:

- `backend/`: dashboard backend and evaluation code
- `backend/train.py`: trains the hybrid model
- `backend/clean.py`: cleans the configured raw dataset and saves an audit report
- `backend/generate.py`: generates synthetic data from saved models
- `backend/evaluate.py`: evaluates the current synthetic dataset
- `config.yaml`: model, path, dashboard, and queue settings
- `pretrained_catalog.yaml`: separate registry of server-owned pretrained bundles

The supporting files are organized into folders:

- `src/`: main Python implementation
- `frontend/admin/`: administrator dashboard page
- `frontend/user/`: public user page
- `frontend/shared/`: shared styles and browser scripts
- `data/`: raw, uploaded, and synthetic datasets
- `models/`: saved model files and training history
- `pretrained_models/`: fixed, server-owned pretrained model bundles
- `training_datasets/`: saved 80% training rows shown only in the admin workflow
- `test_datasets/`: private 20% real holdouts used only for live TSTR
- `results/`: evaluation and runtime outputs
- `docs/`: readable guides, including the algorithm/formula guide
- `notebooks/`: complete and annotated notebooks
- `deliverables/`: thesis/report/presentation files
- `tools/`: helper scripts for building deliverables
- `tests/`: automated tests

The deployment-oriented part of the project is:

```text
hybrid_vae_ctgan_project2/
|-- backend/
|   |-- app.py
|   `-- evaluation.py
|-- frontend/
|-- pretrained_store.sqlite3  # all pretrained models and protected data
|-- pretrained_catalog.yaml
`-- requirements.txt
```

## Run in VS Code

1. Open this folder in Visual Studio Code.
2. Stop any existing dashboard with `Ctrl+C` in its terminal.
3. Open a PowerShell terminal in the project folder and run `./start_gpu.ps1`.

The dashboard opens automatically at <http://127.0.0.1:5000/>. The user-facing page is at <http://127.0.0.1:5000/user.html>.

The workspace already selects `.venv` as its Python environment. If VS Code asks you to choose an interpreter, select:

```text
.venv\Scripts\python.exe
```

## Other actions

The **Run and Debug** menu also includes:

- **Train Hybrid Model**: trains from `data/raw/dataset.csv`.
- **Generate Synthetic Data**: generates 1,000 rows with the saved model.
- **Evaluate Results**: evaluates the current synthetic dataset.

Model settings, paths, training epochs, and the dashboard port are controlled by `config.yaml`.

Routine training now fits one VAE/CTGAN generator. Decoder comparison,
calibration-strategy search, small-data cross-validation, and additional gain
confirmation are disabled by default. Earlier survey experiments repeated
generator fitting up to nine extra times without establishing a test TSTR gain.
These experiments remain available through their explicit configuration flags.
The model architecture, epoch budgets, class weighting and output calibration
are retained; disabling calibration *search* does not disable calibration itself.
Trial random states are reset before the final fit, so rejected experiments
cannot change the final model's initialization or minibatch order.

A CPU check on the saved 229-row survey (two PyTorch threads, 194 training rows,
35 unchanged private test rows) took 82.68 seconds to fit and 83.52 seconds for
fit, generation and CSV writing of 2,000 rows. The earlier logged app run took
494.79 seconds; that is a historical reference, not a matched timing rerun.
The same 1,150/850 generation batches, seeds 42/43 and evaluator scored the
active model and the single-fit checkpoint at 65.71% TSTR accuracy and 67.83%
weighted F1. This established a runtime improvement in that check, not a TSTR
increase. Details and the separate checkpoint are in
`models/checkpoints/routine_training_runtime_20261021_143319/`.

## Class-conditioned VAE decoding

The optional `model.hybrid_decoder_conditioning` mode passes the target-class
one-hot vector to the VAE decoder alongside the latent vector. During training,
that vector comes from the training row's categorical target. During generation,
it comes from CTGAN's generated class, mapped into the VAE encoder's class order
before decoding. All original fields still enter the VAE encoder, and the final
output keeps the original schema. This gives the decoder a direct class signal
instead of assigning the class only after decoding. It requires
`hybrid_target_conditioning: true` and a categorical target with at least two
training classes. Numeric targets continue to use the existing decoder.
Target reconstruction and CTGAN/decoder label agreement can improve simply
because the label is supplied to the decoder. Those checks are not TSTR gains;
the mode comparison still trains a classifier on generated features and scores
it on excluded real rows.

With `decoder_conditioning_validation: true`, small categorical tasks compare
the current mode and the other mode in three stratified training folds before
fitting the final generator. Each mode fits its own VAE, CTGAN, preprocessing
and calibration profiles without the rows it scores. The same real rows,
generation seeds, sample counts, features and Random Forest settings are used
for both modes. Target-proxy exclusions are learned within each training fold.
The alternative must pass the paired real-row accuracy bootstrap and improve
the existing utility criterion without exceeding the allowed class-recall drop.
The private test partition is never supplied to this comparison.

The comparison is disabled by default. When enabled, it uses up to 500 training
rows and two generation seeds per mode. It adds six generator fits and reports progress
in the dashboard and CLI. Unsupported tasks skip comparison and retain their
configured mode. Set `decoder_conditioning_validation: false` to fit the
explicitly configured decoder directly. The default incumbent is the plain
decoder; class conditioning is activated automatically only when the training
folds support it. Neither decoder is guaranteed to increase final test TSTR.
The explicit zero-validation final-refit mode also skips automatic comparison.

The model saves `decoder_conditioning_selection.json` with fold counts, class
support, per-class TP/FN/recall, confidence checks and the selected mode.
Conditioned models use checkpoint format 4. Existing formats 2 and 3 continue
to load with their original decoder. Reloading uses the saved class mapping and
architecture rather than an inference-time configuration change.

On the 229-row survey, a comparison used 194 non-test rows, three folds and
generation seeds 42 and 43. The 35 private test rows were excluded. Plain
decoding scored 62.63% mean training-fold TSTR accuracy and 65.65% weighted F1;
class-conditioned decoding scored 64.18% accuracy and 67.38% weighted F1.
However, Average recall decreased from 53.92% to 51.96% and At-Risk recall from
18.75% to 12.50%. Macro F1 also decreased, and the paired accuracy-gain lower
bound was -1.29 percentage points. The selector retained the plain decoder and
the active saved model was not replaced. This experiment did not establish a
final-test TSTR improvement. Full fold checkpoints and the comparison report
are in `models/checkpoints/decoder_conditioning_survey_20261021_140220/`.

## Validation of generation settings

With the optional `model.calibration_validation: true`, hybrid training compares fixed
calibration strategies on the real validation partition. Each strategy receives
the same CTGAN latent samples for the configured replication seeds. The selector uses the same
Random Forest settings, selected X features, and training-only target-proxy
exclusions as the final TSTR evaluation. It selects by the mean of validation
accuracy, weighted F1, macro F1, and macro recall. Macro scores give each class
equal importance. The incumbent stays unless that mean improves by more than
the configured minimum gain and none of these metrics decreases. By default, no class
may lose mean recall (TP / actual class count) across the fixed generation seeds;
`calibration_validation_max_class_recall_drop` controls the permitted decrease
in percentage points and defaults to zero.
An additional paired bootstrap check must support a positive accuracy gain,
corrected for the number of alternative strategies. It resamples real validation
rows within each target class, jointly across generation seeds, so repeated generation does not inflate
the apparent validation sample size.

The alternatives preserve decoder category confidence, numeric ranks, or joint
feature patterns instead of independently randomizing relationships. Two
alternatives also test balanced synthetic class counts, retaining them only
when the validation checks pass. Original real rows remain untouched. Frequencies
and dependency templates still come only from training rows. The final real test
partition is used after selection; its scores do not select settings. The model
folder's `calibration_selection.json` records the candidates, replication seeds,
scores, per-class TP/FN/recall, rejection reasons, and selected settings. Mean TP
and FN are averages across generation seeds; they are not extra test records.
The saved bundle restores that choice when loaded.
Each training class must have at least five real validation rows for holdout
selection. Otherwise, the incumbent stays active unless the training-fold
fallback below independently confirms an improvement.
Candidates include the decoded output without distribution calibration and the
former random calibration strategy as well as gentler corrections.

For small imbalanced datasets, the optional `small_data_cross_validation` provides a fallback
when the holdout cannot support those class checks. Up to 500 training rows can
be checked in three stratified folds. Each scored real row is excluded from
that fold's VAE, CTGAN, scalers, category frequencies, and dependency templates.
Two generation seeds replicate predictions for the same real rows; they do not
increase the bootstrap sample size. Four fixed generation strategies use the
same accuracy, weighted/macro F1, class-recall and bootstrap acceptance guards.
The report uses `reference: training_out_of_fold` and records each fold's counts.
It also reports the same classifier trained on each real training fold and a
training-fold majority-class predictor, scored on the same excluded real rows.
These reference scores do not select generation settings. Compare class recall
and macro F1 as well as accuracy: the majority predictor misses every minority
class even when its accuracy looks high.

With `small_data_cv_confirm_gain: true`, this check also runs when a completed
holdout comparison keeps the incumbent despite an alternative improving accuracy
on every generation seed and by at least `small_data_cv_min_practical_gain`
(five percentage points) on average, with no aggregate or class-recall loss. The
training-fold comparison must independently pass the original acceptance guards;
the holdout screen does not relax the bootstrap confidence requirement. Its
original report is retained under `validation_screen`. This adds training time
only for supported small-data tasks that need confirmation.

Routine training keeps a separate validation partition, including small datasets
(`small_data_use_training_pool: false`). The VAE selects its best checkpoint and
stops early using validation loss. Dropout and weight decay remain enabled by the
adaptive training profile. The final test partition is reserved for evaluation.
These controls reduce overfitting risk; they cannot guarantee it is absent.

With an explicit `small_data_use_training_pool: true`, a small dataset whose proposed
validation partition has too few minority examples instead uses all non-test
rows for the final generator fit. This does not require repeated tuning fits.
Routine runs record `validation_mode: training_pool` and use the configured
generation settings without searching. If cross-validation is explicitly
enabled, those folds can check generation settings.
For example, a 229-row dataset keeps the same 35-row private test split and can
fit on 194 development rows, rather than withholding another 50 rows from
training. Explicitly setting `validation_fraction: 0` still means a final refit
without automatic tuning. Optional calibration cross-validation adds three
generator fits and reports progress in the dashboard. Pooling improves
data use; it does not guarantee a higher final TSTR on every small sample.

The fit panel does not treat 100% TSTR as proof of overfitting. It distinguishes
prediction gaps, statistical fidelity gaps, memorization review, and GWA-to-target
relationships. A large fidelity gap needs copying or distance evidence before it
is labeled possible overfitting; distance alone remains a memorization review.
Perfect measured scores are kept unchanged.

In the 229-row survey check, cross-validation retained the incumbent calibration.
Training used 194 development rows instead of 144. On the same 35 private test
rows, with the same classifier, features, generation batches (1,150 and 850),
and seeds (42 and 43), both models scored 65.71% TSTR accuracy and 67.83% TSTR
F1. Category-distribution similarity increased from 85.24% to 86.16%, and numeric
correlation similarity from 93.37% to 93.73%. These checks did not establish a
TSTR improvement for this dataset; increasing capacity or using the optional
decoder consistency loss also did not establish a validation TSTR gain.

In the separate 395-row student-data run with `romantic` as the target, the saved
60-row test results were 56.67% TSTR accuracy and 53.33% real-trained accuracy.
A training-only three-fold check scored the current generation strategy at
59.30% accuracy versus 55.44% with distribution calibration disabled; the same
classifier trained on real folds scored 60.70%. Disabling calibration looked
better on the 50-row validation partition but did not generalize across folds,
so the incumbent was retained. These results do not establish a TSTR increase;
they indicate that this classifier also struggles with the selected target when
trained directly on real examples.

The CLI pipeline applies an explicit `target_column` before cleaning, splitting,
and training, so those stages learn the same prediction task as evaluation.
Validation improvement does not guarantee a higher score on a small final test
set. Existing saved bundles keep their settings until retrained or explicitly
passed to `engine.select_calibration(training_df, validation_df)` and saved again.

## Pretrained live evaluation (Paraan 1)

### Combined fields from different pretrained datasets

Inside **Generate with no data**, the **Combine datasets** choice in the admin
and public portals lets you filter by domain and dataset type. Choose **All
domains** and **All dataset types** to see the full pretrained catalog, then
choose an outcome dataset and any source features. The same feature name can be
selected from multiple datasets; colliding CSV column names gain the source
dataset name. Domain and dataset type only filter the visible list.

Each model generates its own synthetic rows. A source with at least two shared
numerical or categorical fields in the same domain can be matched to the outcome
dataset. Before a run starts, the system checks numerical ranges and categorical
values in the private training data. Incompatible shared fields are excluded;
matching proceeds when at least two compatible fields remain. Compatible
synthetic rows are matched with
distance-weighted sampling, exact shared categories, and the outcome class when
both datasets describe the same outcome. Other sources are sampled as whole
rows independently of the outcome; their selected fields remain related to one
another within that source, but no cross-source relationship is inferred. The
independent option must be selected explicitly. By default, the API rejects
sources that fail the real-data compatibility check, and generation stops if
the synthetic rows cannot be matched instead of silently switching to an
independent join. This prevents an unrelated source from appearing to have a
learned relationship with the outcome.

For student performance datasets, reviewed field equivalents such as
`gender`/`sex`, `internet_access`/`internet`, and attendance percentages can
serve as bridges. `F`/`M` and `Female`/`Male` are compared as equivalent values.
If generated rows lack a combination of optional shared categories, matching
can drop those optional bridge fields while retaining checked categorical
features and at least two usable shared fields. The report records which
synthetic bridges were used or dropped. Selected `age` fields are matched
exactly when the generated donor rows cover
the outcome values, so repeated age columns agree within each output row.

The download is one CSV with the selected X fields and the target. A
`composition_report.json` beside the result records source provenance, bridge
checks, match diagnostics, per-column fidelity, and `unverified_target_fields`.
Loaded models recover integer column types from their training CSV before
generation, so counts such as `Tutoring_Sessions` remain whole numbers.
Matched relationships between fields never observed together are estimates,
and independent sources have no inferred cross-source relationship. Full TSTR is unavailable
for a combined run because no real holdout contains its entire schema and
target. For a directly observed joint relationship, supply linked real records
or one dataset that contains the selected fields together.

The admin dashboard lets the administrator choose between uploading a new CSV
for training or filtering the shared pretrained catalog by domain and minimum
field counts. **Generate & Evaluate** loads the selected fixed model, generates a new synthetic dataset,
and trains a Random Forest classifier on those synthetic rows. The classifier is
then tested live against the private 20% holdout held in the SQLite store. The
admin preview comes from the separate training data in that same store.

Catalog bundles are registered under `pretrained_catalog.datasets` in the
separate `pretrained_catalog.yaml` during bundle preparation and are consolidated
into `pretrained_store.sqlite3` for deployment; the main `config.yaml` remains dedicated to
model, path, server, and queue settings. Run `python backend/prepare_pretrained_bundle.py --template-id student-performance`
before deployment to rebuild both server-owned assets from the configured raw dataset. The holdout CSV stays
outside public and per-user job folders, and the live evaluation action is only
available through the administrator dashboard and protected admin API.

`frontend/shared/pretrained_dataset_metadata.json` stores the reviewed dataset descriptions and
rural/urban labels shown in **Generate with no data**. It maps source records to
pretrained template IDs so identically named CSV files are not confused. The
catalog API and browser use this metadata in summary and detail views; the model
and private training assets remain in the SQLite store.

To train a different CSV as a no-data template interactively, open
`notebooks/train_pretrained_template.ipynb`, edit its dataset settings, and run
the cells from top to bottom. The notebook creates the 80/20 assets, trains and
checks the model bundle, and runs TSTR. Add its generated paths and metadata as a
new catalog entry to make it searchable in both portals.

For **Generate with no data**, the domain and numerical/categorical/target
counts are minimum search requirements. They also set the maximum number of
numerical and categorical fields that can be selected. After choosing a
matching template, checked X fields and the required target are included in
the generated and downloadable synthetic dataset; unchecked X fields are
removed. The same selected X fields are used for TSTR, while the target is
always excluded from the Random Forest feature matrix.
Checkboxes for equivalent feature names in the search results stay in sync
across dataset cards. Matching ignores capitalization and separators, handles
common singular/plural forms, and includes reviewed aliases such as
`TransactionNo`/`Transaction` and `Daypart`/`period_day`. Distinct measures and
identifiers are not grouped from loose text similarity alone.

## Dataset cleaning

Public dashboard uploads are cleaned before they enter the queue. The admin
dashboard can use cleaned or original preparation before training. Command-line
runs use their configured preparation before splitting, fitting, or evaluating.
The raw upload is preserved as an audit/source copy.
Cleaning trims column names and text, recognizes common missing markers,
converts numeric text, removes duplicates and unusable columns, imputes missing
values, and reports extreme numeric outliers. Optional IQR clipping is disabled
by default so mixed measurement scales are not silently rewritten.

The dashboard saves the exact data used by the model as
`results/cleaned_dataset.csv` and mirrors admin uploads to
`data/processed/cleaned_dataset.csv`. Cleaning audit details are written beside
both copies as `cleaning_report.json`. Public user jobs keep their cleaned files
inside their isolated job folders. The standalone cleaning command also writes
under `data/processed/`.

## Adaptive Hybrid profile

New training runs use `model.adaptive_training: true`. Training row count,
numerical width, categorical cardinality, class counts, and the selected device
choose starting network sizes, latent dimensions, batches, dropout, weight
decay, and epoch limits. Small tables (under 1,000 training rows) get smaller
networks; medium tables have 1,000–19,999 rows; larger tables can use more
capacity. Tables with little support per feature and GPUs with at most 4 GB
of memory retain smaller networks. These heuristics are starting settings,
not a search for the best possible model or a guaranteed TSTR gain.

Replace a hybrid setting marked `auto` in `config.yaml` with a number or list
to override it. `hybrid_batch_size` controls hybrid training independently of
the baseline `batch_size`. To disable adaptation, set `adaptive_training: false`;
remaining `auto` entries then fall back to the engine's fixed defaults.
The shared `epochs` setting remains available to the baseline models.

For small datasets, `adaptive_validation` reserves up to 30% of the development
pool to approach 50 validation rows, without changing the final test split.
For rare classes that cannot support that holdout, the cross-validation mode
above takes precedence when enabled.
It respects an explicitly zero validation fraction. Class-stratified bootstrap
checks measure uncertainty; repeating synthetic draws does not create more real
validation evidence. The fallback above fits three fold-specific generators;
generation repetitions do not refit them.

Each bundle saves resolved settings and training-only counts in
`training_profile.json`, also shown in the admin Report Center and CLI summary.
VAE validation, latent encoding, reconstruction, and decoding use bounded GPU
batches. Relationship-loss matrices are limited to 256 encoded features with
target positions retained; dependency templates are capped per class. The full
encoded training table and CTGAN transformations still need CPU RAM, so very
wide/high-cardinality tables are not an out-of-core training workflow.

Models saved before the mixed-feature latent format must be retrained; their
numeric-only VAE weights cannot reconstruct categorical fields.

Memory shown by the dashboard combines the peak CPU process-memory increase
with the peak CUDA allocation increase during the same fit-generate-write
benchmark scope for every model.

## Mixed-type statistical fidelity

Mean, variance, and correlation similarity are evaluated over both numerical
and categorical fields. Categorical values remain unchanged in generated CSV
files; the evaluator creates only a temporary, aligned one-hot representation.
For each categorical field, dummy means represent category proportions and
dummy variances represent Bernoulli diversity. Correlation includes
numeric-to-numeric, numeric-to-category (point-biserial), and cross-category
(phi) relationships. Scores are averaged by original source field rather than
by expanded dummy column, so high-cardinality fields do not dominate. Dummy
correlations within the same original field are excluded because those
negative relationships are an automatic consequence of one-hot encoding.

Fidelity is computed against the private real holdout. TSTR remains a separate
downstream classification-utility test; it is not used as a substitute for the
mixed-type statistical comparisons.

The dashboard shows the measured held-out TSTR accuracy, precision, recall, and
F1 scores using selected prediction fields after detected numeric target
proxies are excluded. When selected GWA directly maps to the target in training
data, both the primary TSTR and TRTR exclude that shortcut. A separate
GWA-assisted comparison uses the same real test rows and retains its measured
scores, including 100% when every prediction is correct. These are different
prediction tasks. GWA remains in the synthetic dataset and full-schema fidelity
checks. GWA that is not a detected target proxy remains a primary input.
GWA is recognized by its abbreviation or the full General Weighted Average
survey field name. The target itself is always excluded from X. Code calling
`evaluate_tstr(..., include_gwa_target_proxies=True)` explicitly requests the
assisted task as primary. Training calibration and the default evaluator use
the same strict proxy exclusion policy. Evaluation reports record policy
version 2; older reports need reevaluation before comparison with these scores.
The evaluation CSV also provides
conservative estimates for finite holdouts:
accuracy uses the lower end of a 95% Wilson interval; precision and recall use
per-class Wilson lower bounds, and F1 is derived from those bounds. These
estimates remain below 100% even when every observed prediction is correct.
The CSV also records the holdout row count and any numeric target proxies
excluded from TSTR using training data only. For an uploaded dataset, the
dashboard, command-line evaluator, and baseline comparison use the same
held-out split and proxy check. Excluded columns remain in the generated dataset.

Baseline VAE/GAN training standardizes numerical fields using training rows only,
uses 128/64-unit VAE layers and 128-unit GAN layers, and reads epochs, latent/noise
dimensions and learning rates from the shared model configuration. The VAE uses
per-field numerical MSE and categorical cross-entropy with `baseline_vae_beta`
controlling its KL penalty. Categorical outputs are sampled from learned
probabilities; GAN training uses differentiable one-hot categorical samples.
Baselines match the Hybrid sample count when runtime telemetry is available.

TSTR fits one classifier on synthetic data and computes metrics on the entire
real test set, without averaging separate test chunks. Skipped evaluations have
`TSTR Available = 0`, blank CSV scores, JSON nulls, and an explanation rather
than a fabricated zero. `backend/evaluate_baselines.py` recomputes all comparisons
on the same split, saves individual comparison reports, and adds a real-training-data
classifier reference to `dashboard_data.json` and `real_data_reference_report.csv`.
This reference uses the same classifier and proxy exclusion to distinguish
generator limitations from difficulty predicting the target using real records.

A synthetic target containing a single class is evaluated as a constant-class
predictor, with a class-collapse explanation in the report and comparison view.
Its measured accuracy and F1 remain visible. Missing scores retain the model's
chart label and display N/A, so a failed evaluation cannot hide a comparator.
Dependency calibration applies categorical donor fields together and preserves
the numeric marginal values while reordering their ranks.

`model.hybrid_target_conditioning` optionally adds a discrete target condition
to CTGAN's latent training table. Every source field still enters the VAE;
CTGAN learns the joint distribution of encoded records and their class labels.
Generated labels come from CTGAN's sampled class field. This option defaults
to false and should be enabled only when validation TSTR improves. Existing
unconditional bundles remain supported. Model loading honors the engine's
requested device for both the VAE and CTGAN.

`model.synthetic_target_distribution` controls generated class counts when
target-aware calibration is enabled. `observed` preserves the training target
proportions; `balanced` generates approximately equal counts per target class.
This option does not add real minority-class observations or alter the validation
and test partitions. With very few real examples in a class, balancing synthetic
counts alone cannot establish reliable predictive performance for that class.
The default dependency-template blend is `0.30`; this was chosen using the
student dataset's validation split and should be rechecked for other datasets.

## Terminal commands

After opening a new VS Code terminal, the local environment should activate automatically. You can also run:

```powershell
python backend/app.py
python backend/clean.py
python backend/train.py
python backend/generate.py --samples 1000
python backend/evaluate.py
```

This machine now uses `model.hybrid_device: cuda:0`, which requires a working
GPU instead of silently falling back to CPU. The CLI and dashboard both honor
this setting. Launch with `./start_gpu.ps1` to use the project's Python,
clear inherited CUDA masks, and pass an actual CUDA matrix check before the
dashboard starts. Startup prints `Hybrid training device: NVIDIA GeForce 920MX
(CUDA)`. Stop the old dashboard with `Ctrl+C` first: editing source files or
refreshing the browser does not restart its Python process.

Use `./start_gpu.ps1 -CheckOnly` to run the CUDA check without starting a server.
If an old server still handles requests, use `./start_gpu.ps1 -Restart`. After
the CUDA check passes, it verifies that the configured port belongs to this
project's Python dashboard, stops that process, and launches the updated app.
It refuses to stop an unrelated or unidentifiable process. The launcher also
uses CUDA runtime detection instead of the weaker NVML-only availability check.
Startup prints the new process ID, Python executable, and backend source path
so the running server can be identified.
For another machine, `model.hybrid_device: auto` selects CUDA when available;
`cpu` explicitly selects CPU. Preprocessing and scikit-learn TSTR evaluation
still use CPU while the VAE and CTGAN train on CUDA. Existing saved profiles
describe the device used for their original training run.

Training can take several minutes depending on the configured epoch count and your computer's hardware. Stop the dashboard with `Ctrl+C` in its terminal.

## Concurrent public users

The user page now places every upload into a durable, first-in/first-out job
queue. Each job has its own input, model, metrics, progress state, and generated
CSV under `data/job_store/jobs/<job-id>/`. A signed browser session can only
read or download jobs created by that session.

Only one model-training job runs at a time. Additional users see their queue
position and can leave or reload the page while they wait. The queue is stored
in SQLite, interrupted jobs return to the queue after the worker lease expires,
and completed/failed job files are removed after 72 hours by default.

Queue limits and retention are configured in the `job_queue` section of
`config.yaml`. The defaults are:

- 32 MB maximum public CSV upload
- 3 outstanding jobs per browser session
- 50 outstanding jobs for the server
- 10 submissions per browser session per hour
- 72-hour result retention

These controls isolate concurrent users on one machine. Browser-session
ownership is not a replacement for account authentication; add your identity
provider before accepting confidential datasets from named users.

## Internet deployment on one machine

Install the requirements and use the included production HTTP server:

```powershell
python -m pip install -r requirements.txt
$env:FLASK_SECRET_KEY = "replace-with-a-long-random-secret"
$env:SESSION_COOKIE_SECURE = "true"
$env:JOB_STORAGE_ROOT = "D:\persistent-data\hybrid-jobs"
$env:ADMIN_USERNAME = "admin"
$env:ADMIN_PASSWORD = "replace-with-a-long-random-admin-password"
python backend/serve.py
```

`JOB_STORAGE_ROOT` must point to a persistent disk supplied by the hosting
provider. Put the app behind an HTTPS reverse proxy and expose the proxy—not
Flask's development server—to the internet. The service listens on `0.0.0.0`
port `5000` by default; `HOST`, `PORT`, and `WEB_THREADS` can override these
values.

`backend/serve.py` enables public-deployment mode automatically. `/` redirects visitors
to the user client, while `/index.html` and the non-user APIs require the
administrator username and password through HTTP Basic authentication. Use
these credentials only over HTTPS.

The included SQLite queue is intended for one deployed machine. If the service
later expands to several machines or containers, move job metadata/queuing to
PostgreSQL plus Redis/Celery and generated files to object storage such as S3
or R2. The job-specific API and frontend flow can remain the same.

## NVIDIA GPU setup

This project uses the CUDA 11.8 build of PyTorch for compatibility with the
GeForce 920MX. After installing a current NVIDIA notebook driver and restarting
Windows, install the project requirements and run the GPU check:

```powershell
python -m pip install -r requirements.txt
python backend/check_gpu.py
```

The GPU launcher requires the check to report `CUDA available: True` and pass
its matrix operation. The 920MX has approximately 2 GB of VRAM. Automatic
settings limit hybrid batches on small GPUs; `model.hybrid_batch_size` can
reduce them further.

## Information preservation

The optional `hybrid_latent_dim` overrides adaptive sizing independently of
baseline model sizes. `hybrid_relationship_loss_weight` adds a mixed-feature
relationship penalty alongside numerical MSE and categorical cross-entropy.
VAE early stopping still uses validation loss.

Set `category_calibration_mode: confidence` to correct frequencies using the
decoder's probabilities and change the least supported labels. Set
`correlation_calibration_mode: preserve` to adjust existing rank scores, retain
each column's values, and accept a correction only when it reduces numeric
correlation error. Setting `calibration_noise_scale: 0.0` removes independent
quantile noise. `dependency_donor_sampling: nearest` optionally matches donor
templates within the target class rather than choosing unrelated rows.

New training defaults enable a small target-aware relationship loss, moderate
target reconstruction emphasis, and training-derived class weighting when
classes are imbalanced. Confidence-based category corrections and rank-preserving
correlation adjustments are the initial calibration choices. Donor blending
starts disabled; validation can select it when the existing accuracy, F1, and
class-recall checks support the change. Cleaning preserves correlated features
and detects numeric outliers without clipping them by default. Both operations
can still be explicitly enabled in the cleaning settings.

Earlier experiments showed that improving VAE reconstruction alone did not
guarantee higher final TSTR. Existing saved bundles keep their settings until
retrained; the active saved model is not replaced by changing these defaults.

Each newly trained model saves `information_diagnostics.json` beside its weights.
It compares VAE reconstruction, raw decoded generation, and calibrated generation.
The admin Report Center also includes an Information Retention Report. Paired
reconstruction accuracy measures VAE recovery of categorical values, separately
from TSTR classifier accuracy. Relationship MAE is an error, not a percentage of
information retained. Reports identify whether their reference is validation or
training data and how many rows were inspected. Generation diagnostics describe
the most recent batch when generation runs in several batches.

Use training rows to fit the models and calibration profiles, validation rows to
choose settings, and one untouched real test set for the final TSTR comparison.
Higher reconstruction accuracy does not guarantee higher TSTR on every target.

`information_diagnostics.json` also reports agreement between CTGAN's emitted
class and the VAE decoder's class before calibration. This is a consistency
diagnostic, not TSTR accuracy. The optional `hybrid_semantic_loss_weight` adds
a frozen-decoder class loss to CTGAN's generator updates. It backpropagates
through inverse latent normalization and the training-fitted VAE, without
updating that VAE or using real test rows. The adapter targets the pinned CTGAN
0.12.1/RDT transformer format. This objective defaults to zero: experiments on
the small survey improved class consistency but did not establish a TSTR gain.


### Validation selection without waiting for full comparisons

`background_full_analysis: true` keeps full tuning and automatic VAE/CTGAN
baseline comparison enabled without waiting for them before returning generated
data. The foreground run fits one hybrid and performs holdout calibration with
1,000 trial samples and two seeds. Extra decoder/fold fits run in an isolated,
low-priority CPU process; the GPU remains available for foreground generation.
Classifiers and numerical libraries in that process use one worker/thread.
Background work still consumes resources; zero effect on responsiveness is not
guaranteed.

The full analysis writes a tuning cache keyed by training/validation contents,
column types, selected features, model configuration, and cache version. A later
matching training run uses the selected settings. Full tuning never retroactively
changes the first generated dataset. Cached tuning is not retrained, but baseline
comparison uses the current run's synthetic output. The frontend polls for the
comparison every ten seconds and displays it when complete. Results and failures
are recorded under the run's background folder. If the worker is terminated,
its pending run must be retried with a new generation run.

All model comparisons use the same training partition, final test rows, selected
features, and synthetic row count. Background baseline timing uses CPU and is
not directly comparable to foreground GPU runtime. Calibration and decoder
selection never use final test rows. Fold searches retain the existing
500-training-row and minimum-class-support limits, with skipped searches noted
in the tuning report. This is calibration/decoder selection, not exhaustive
epoch or latent-size optimization.

Set `background_full_analysis: false` for synchronous full analysis. The three
comparison/fold flags can also be individually disabled for foreground-only use.
Restart the backend and start a new run after code changes. Pretrained-only
sampling does not launch training analysis.

### Optional minority-class VAE sampling

`hybrid_vae_sampling_power` controls how often complete rare-class training
records enter VAE updates. Zero preserves ordinary shuffling. A value of `0.5`
uses inverse-square-root class frequencies, capped at five times the majority
row weight. Each epoch still processes the same number of rows; validation and
test rows are never sampled for training. Existing target-label loss weights
remain active, so compare this option against zero before enabling it.

The training profile records class counts and expected sampling probabilities.
This option requires retraining; loading a pretrained model cannot change its
VAE training. It stays disabled by default until validation supports a gain in
accuracy and minority recall. Repeating seven rare records does not create seven
new independent examples, and better validation results do not guarantee higher
final test TSTR.

On the current survey split (143 training and 50 validation rows), one paired
training experiment with three generation seeds gave 64% mean validation TSTR
accuracy with ordinary shuffling and 60% with power `0.5`. Mean At-Risk recall
fell from 50% to 33.3% (only two real At-Risk validation rows). The candidate was
therefore rejected and the default remains zero. These are validation results,
not the dashboard's final test score; production checkpoints were not replaced.

## Separate study results website

Run `./start_results.ps1` from the project folder, then open
<http://127.0.0.1:5001/study-results>. It reads saved reports without loading
neural models, retraining, or recomputing evaluation. The same page is also
available through the **Study Results** link in the training studio after
restarting its server, at <http://127.0.0.1:5000/study-results>.

Objective 2 shows the latest saved hybrid evaluation. Objective 3 shows the
hybrid, standard VAE, GAN, and CTGAN from the same saved comparison snapshot.
It follows the current background-analysis folder and does not substitute older
baseline results while that comparison is pending. Generate/evaluate data and run
baselines in the training studio to produce missing reports.

Each of the eleven metrics has a separate graph with **PNG** (3x resolution) and
**SVG** downloads. **Download CSV** exports the selected category's exact values;
**Print / PDF** prints the current view. The page and exports work without CDN
access. Missing scores remain unavailable; measured zero scores remain zero.

Mean, variance and correlation are the saved similarity percentages. Latency is
fit/generate/write time per generated row, not inference-only response time.
Memory is the measured peak CPU/GPU increase. Background CPU-versus-foreground
GPU timing limitations are displayed alongside computational comparisons.

The hybrid results view also includes the 11 evaluation cards and blue/purple
real-versus-synthetic grouped plots for numeric means, population variances,
and correlations. Plots show three features per page with full wrapped labels.
The descriptive plots use the cleaned source dataset; TSTR still uses held-out
real test rows. PNG/SVG exports are returned as HTTP file attachments through
`/api/study-results/export`. Restart the server after installing this update.
