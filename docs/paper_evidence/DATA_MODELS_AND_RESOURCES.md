# Data, models, and resources

## FEMNIST

Flower FEMNIST revision `df739a2b09df2b5cc1ec93107659b9a9a8566487` supplied
50 natural writers selected with seed `20261205` (minimum 100, cap 300). Deterministic
70/10/20 writer-level splitting produced 10,886 examples: 7,600 train, 1,070
validation and 2,216 test; images are 28x28 grayscale values mapped to `[0,1]`, with
62 classes. Every training example was assigned once to 50 synthetic clients by
classwise shuffle and Dirichlet-multinomial partitioning: alpha 0.1/seed 41001
(31--428/client), and alpha 0.5/seed 41002 (71--225/client). Writer validation/test
identity is preserved and never enters scheduling.

The CNN is Conv(1,16,5,pad2)-ReLU-MaxPool, Conv(16,32,5,pad2)-ReLU-MaxPool,
Linear(1568,128)-ReLU-Linear(128,62): 222,078 parameters. Full state/update payload is
888,312 bytes. The final-head probe is 7,998 float32 values (31,992 bytes).

## Shakespeare

Flower Shakespeare revision `ebff01653848dd49e292f18e7f9ffbb21dd49b00` supplied
50 roles selected with seed `20261207`, each having at least 900 source rows. An
example is an 80-character context predicting the next character. The train-derived
vocabulary has 66 IDs including unknown ID 0. Chronological role-level 70/15/15
splits use an 80-row embargo at both boundaries and exclude later-split contexts
duplicated earlier. Caps of 240/36/48 produce 12,000 train, 1,800 validation and 2,400
test examples. Training examples are reassigned once to 50 synthetic clients:
alpha 0.1/seed 58101 (25--1,533/client), alpha 0.5/seed 58102 (113--514/client).

The text classifier is Embedding(66,32), Conv1d 32-to-64 and 64-to-64 (kernel 5,
padding 2) with ReLU, concatenated last-step and temporal-max features, and
Linear(128,66). Its payload is 165,896 bytes; its final-head probe is 8,514 floats
(34,056 bytes).

For both datasets, scheduling/fairness concerns synthetic training clients, while
macro validation/test accuracy is the unweighted mean across natural writers/roles.
These populations and meanings must not be conflated.

## Training and calibrated resource model

Both use cross-entropy, SGD learning rate 0.1, momentum 0, one local epoch, batch 32,
sequential CPU execution, two intra-op threads, one inter-op thread and zero workers.
All paired arms share initialization and exogenous state. Accepted finite on-time
updates are aggregated by genuine local-example count; an empty accepted set leaves
the model unchanged.

|Calibration|FEMNIST|Shakespeare|
|---|---:|---:|
|Full train batch|0.0072935560 s|0.0037751245 s|
|Forward/report batch|0.0024311853 s|0.0010049420 s|
|Probe batch|0.0021208990 s|0.0008031730 s|

The environment is a **published processed** FLHetBench availability replay with
empirical upload profiles and calibrated relative computation. It is not the raw
136,000-device event stream. Upload is client-to-server, serial within a group, in the
benchmark's KiB/s interpretation; serialization/container overhead and downstream
transfer are excluded. Traces are finite and do not wrap.

Full-update bytes are every state tensor's `numel*element_size`; probe bytes are the
flattened final-head report. Every opportunity is one hour apart; each run has 48
opportunities. Controlled dropout is hidden until after dispatch.

## Leakage checks

Only training examples form probes and local reports. Labels affect the frozen
partition construction but not scheduling thereafter. Natural writer/role IDs and
validation/test observations are unavailable to every policy. Intermediate test
evaluation is disabled; test is evaluated once per completed run. Shakespeare's
chronological embargo and duplicate-context exclusion protect its split boundary.
