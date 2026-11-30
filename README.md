# Day-ahead PV power forecasting with LSTM

*Short technical report — one of 17 models (7 machine-learning, 10 deep-learning) evaluated in the same benchmark.*

## Abstract

This report evaluates **LSTM** for day-ahead forecasting of the hourly AC power of the `power_cittadella` PV plant from numerical weather prediction (NWP) inputs. Four input-feature scenarios (F0–F3) and up to three experiment variants were tested with the same data split, grid search and metrics as the other 16 models of the benchmark. In the main 24-hour setting, the scenario selected on the validation set (**F3**) reaches a test nRMSE of **8.18 %** (R² = 0.849) and **6.09 %** on the external 2026 test. This places LSTM **11 of 17** on the test set and **10 of 17** on the 2026 test.

## 1. Introduction

Accurate day-ahead forecasts of PV power are needed for scheduling, energy trading and grid operation. The forecast has to be made from weather forecasts only, since measured irradiance of the next day is not available. This benchmark compares classical regression, tree ensembles and modern sequence models under identical conditions, so that differences in error can be attributed to the model rather than to the data or the tuning procedure. This report covers **LSTM**.

## 2. Model

Stacked Long Short-Term Memory network (`torch.nn.LSTM`, batch-first) followed by a linear layer that maps the hidden state of every time step to one power value. Dropout is applied between LSTM layers when there is more than one layer.

One sample is one complete day, given as a sequence of hourly feature vectors; the network outputs one power value per hour (sequence-to-sequence).

## 3. Experimental setup

**Data.** Hourly measurements of the plant and NWP forecasts, October 2022 – December 2025 for development, plus 1 Jan – 5 Feb 2026 (35 days) as an external temporal test that is never used for training or model selection. Quality control removes days with more than 2 missing daylight hours, interpolates short gaps, clips negative physical values and sets night-time power to zero.

**Split.** Inside every month the days are randomly divided (seed 42) into 80 % training (861 days), 10 % validation (97 days) and 10 % test (135 days). Inputs and target are standardised with statistics of the training set only.

**Input scenarios.**

| Scenario | Inputs |
|---|---|
| F0 | forecast plane-of-array irradiance (`G_tilted_HDKR_forecast`), forecast temperature (`temp_fore`) |
| F1 | F0 + sun elevation and azimuth |
| F2 | F0 + total, low, medium and high cloud cover |
| F3 | F0 + sun position + cloud cover |

**Variants.** *24-hour*: the full day is the input and output sequence, night predictions are set to zero. *16-hour*: only 05:00–20:00 UTC is modelled. *Historical irradiance*: training and validation use the measured plane-of-array irradiance instead of the forecast one, while the test uses the forecast (real day-ahead conditions).

**Training.** Huber loss, NAdam optimiser, gradient clipping (max-norm 1), `ReduceLROnPlateau` (factor 0.5, patience 4), early stopping (patience 15, max 2000 epochs). Exhaustive grid search on the validation set, selection by lowest validation RMSE, then retraining on the training set with seed 42. Grid (180 configurations per scenario): `Hidden_Size` [32, 64]; `Num_Layers` [1, 2]; `Dropout` [0.0, 0.1, 0.2]; `LR` [0.05, 0.01, 0.005, 0.001, 0.0005]; `Batch_Size` [64, 32, 16].

**Metrics.** RMSE, MAE and MBE are normalised by the nominal power (605) and reported as nRMSE, nMAE and nMBE in %. R² and MASE (MAE relative to one-step persistence) are also given. All metrics are computed on daylight hours 05:00–20:00 UTC.

## 4. Results

### 4.1 Main results (24-hour variant)

| Scenario | Val nRMSE | Test nRMSE | Test nMAE | Test nMBE | Test R² | Test MASE | 2026 nRMSE | 2026 nMAE | 2026 R² |
|---|---|---|---|---|---|---|---|---|---|
| F0 | 7.60 | 8.03 | 4.56 | 0.77 | 0.855 | 0.696 | 5.87 | 2.81 | 0.790 |
| F1 | 7.57 | 7.93 | 4.47 | 0.89 | 0.858 | 0.682 | 6.07 | 2.92 | 0.775 |
| F2 | 7.47 | 8.21 | 4.60 | 1.09 | 0.848 | 0.701 | 5.82 | 2.71 | 0.794 |
| **F3** | 7.35 | 8.18 | 4.58 | 0.97 | 0.849 | 0.699 | 6.09 | 2.81 | 0.774 |

*Errors in % of nominal power. Bold: scenario selected on the validation set.*

Selected hyperparameters: **F0** Batch_Size=64, Dropout=0.0, Hidden_Size=32, LR=0.05, Num_Layers=2; **F1** Batch_Size=16, Dropout=0.0, Hidden_Size=32, LR=0.01, Num_Layers=2; **F2** Batch_Size=32, Dropout=0.2, Hidden_Size=32, LR=0.01, Num_Layers=2; **F3** Batch_Size=16, Dropout=0.2, Hidden_Size=64, LR=0.005, Num_Layers=2.

### 4.2 Effect of the input features

Compared with F0, adding the sun position (F1) gives an improvement of 0.09 percentage points (pp) on the test set, adding cloud cover (F2) gives a deterioration of 0.18 percentage points (pp), and adding both (F3) gives a deterioration of 0.15 percentage points (pp). The four scenarios lie within 0.27 pp of each other, so the forecast irradiance and temperature already carry most of the information. The best test scenario is **F1** and the best 2026 scenario is **F2**, which shows that the ranking of the scenarios is not stable across test periods.

### 4.3 Comparison of the variants

| Variant | Scenario (selected on validation) | Val nRMSE | Test nRMSE | Test R² | 2026 nRMSE |
|---|---|---|---|---|---|
| 24-hour | F3 | 7.35 | 8.18 | 0.849 | 6.09 |
| 16-hour (daylight only) | F3 | 7.27 | 8.13 | 0.851 | 5.78 |
| Historical irradiance | F1 | 2.94 | 11.51 | 0.701 | 7.07 |

Restricting the model to daylight hours (16-hour variant) changes the test nRMSE by -0.05 pp, i.e. modelling the night hours is neither a help nor a burden. Training on measured irradiance gives a much lower validation error (2.94 %) but a higher test error (11.51 %, +3.33 pp versus the 24-hour variant). The model learns the relation between *measured* irradiance and power, and does not learn to correct the errors of the irradiance forecast that it receives at test time. Training on forecast inputs is therefore the better choice for day-ahead use.

### 4.4 Robustness to the training seed (Monte Carlo, 1000 seeds)

Split, features and hyperparameters are fixed; only the random seed of the training changes.

| Scenario | Runs | Test nRMSE mean ± std | min – max | 2026 nRMSE mean ± std |
|---|---|---|---|---|
| F0 | 1000 | 8.04 ± 0.08 | 7.86 – 8.32 | 5.77 ± 0.17 |
| F1 | 1000 | 7.92 ± 0.07 | 7.73 – 8.22 | 5.74 ± 0.11 |
| F2 | 1000 | 8.23 ± 0.10 | 7.96 – 8.79 | 5.83 ± 0.22 |
| F3 | 1000 | 8.11 ± 0.14 | 7.84 – 8.71 | 5.89 ± 0.26 |

The standard deviation across seeds is at most 0.14 pp. Differences between scenarios that are smaller than about two standard deviations should therefore not be over-interpreted. The seed-42 results of Table 4.1 lie inside the range of the 1000 runs.

### 4.5 Comparison with the other models

For every model, the scenario with the lowest validation nRMSE is taken (24-hour variant), so the comparison does not use test information. Models are sorted by test nRMSE.

| Rank | Model | Type | Scenario | Test nRMSE | Test R² | 2026 nRMSE | 2026 rank | Grid-search time |
|---|---|---|---|---|---|---|---|---|
| 1 | Ridge Regression | ML | F0 | 7.93 | 0.858 | 6.28 | 12 | 109 s |
| 2 | Lasso | ML | F0 | 7.93 | 0.858 | 6.48 | 14 | 29 min |
| 3 | LightGBM | ML | F3 | 7.94 | 0.858 | 5.66 | 3 | 3 min |
| 4 | Random Forest | ML | F3 | 7.96 | 0.857 | 5.91 | 7 | 26 s |
| 5 | GRU | DL | F3 | 8.00 | 0.855 | 5.62 | 2 | 24 min |
| 6 | XGBoost | ML | F3 | 8.01 | 0.855 | 5.75 | 5 | 15 min |
| 7 | Mamba | DL | F3 | 8.02 | 0.855 | 5.60 | 1 | 2.2 h |
| 8 | Linear Regression | ML | F0 | 8.03 | 0.855 | 6.62 | 16 | 4 s |
| 9 | PatchTST | DL | F0 | 8.14 | 0.850 | 5.75 | 6 | 87 min |
| 10 | minLSTM | DL | F2 | 8.15 | 0.850 | 5.68 | 4 | 58 min |
| **11** | **LSTM** | DL | F3 | **8.18** | 0.849 | **6.09** | 10 | 32 min |
| 12 | Support Vector Regression (SVR) | ML | F0 | 8.20 | 0.848 | 6.61 | 15 | 10 s |
| 13 | Transformer | DL | F3 | 8.23 | 0.847 | 6.39 | 13 | 64 min |
| 14 | minGRU | DL | F3 | 8.32 | 0.844 | 6.00 | 9 | 37 min |
| 15 | Temporal CNN | DL | F3 | 8.34 | 0.843 | 6.19 | 11 | 55 min |
| 16 | Autoformer | DL | F3 | 8.35 | 0.843 | 6.00 | 8 | 96 min |
| 17 | TimesNet | DL | F3 | 8.51 | 0.837 | 6.76 | 17 | 2.7 h |

All 17 models lie within 0.58 pp of each other on the test set. The mean test nRMSE is 8.00 % for the machine-learning models and 8.22 % for the deep-learning models. LSTM is 0.24 pp behind the best model (Ridge Regression, 7.93 %). Note that the 2026 test covers only 35 winter days with low production, which most likely explains why its nRMSE is lower than that of the test set; it is a check of generalisation to a new period rather than a full-year evaluation.

## 5. Conclusions

- With the scenario selected on validation (F3), LSTM reaches a test nRMSE of 8.18 % (R² = 0.849) and 6.09 % on the 2026 test, rank 11/17 and 10/17 respectively.
- The choice of input scenario has a small effect (0.27 pp between the best and the worst scenario): forecast irradiance and temperature are the dominant inputs.
- Training on measured instead of forecast irradiance increases the day-ahead error, so the model should be trained on forecast inputs.
- Modelling only daylight hours gives practically the same error as the full day.
- Over 1000 training seeds the test nRMSE varies by at most ±0.14 pp (1 std), so the reported results are stable.
- The full grid search for one scenario took about 32 min (GPU).
