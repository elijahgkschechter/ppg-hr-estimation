# Wrist PPG heart-rate estimation during daily life

[![tests](https://github.com/elijahgkschechter/ppg-hr-estimation/actions/workflows/tests.yml/badge.svg)](https://github.com/elijahgkschechter/ppg-hr-estimation/actions/workflows/tests.yml)

Estimates heart rate from a wrist optical sensor (photoplethysmography, PPG) and an accelerometer during everyday activities, and compares it with a chest ECG. The data is [PPG-DaLiA](https://doi.org/10.24432/C53890), a public dataset of 15 people recorded for about 2.5 hours each.


## Results

All results are leave-one-subject-out: each person is tested with a model trained only on the other 14. MAE is the mean absolute error against ECG, averaged over the 15 people. The last column is the share of all windows with an error of 5 bpm or less.

| Method | MAE (bpm) | Within 5 bpm |
|---|---:|---:|
| FFT: tallest spectral peak, no motion correction | 17.9 | 53.6% |
| k-nearest neighbors on spectra | 13.1 | 41.6% |
| Gradient boosting | 7.54 | 61.5% |
| CNN, single network (mean of three runs) | 6.04 | 73.5% |
| **CNN, average of three networks (final model)** | **5.64** | **73.6%** |
| Published: SpaMaPlus, signal processing ([2019](https://doi.org/10.3390/s19143079)) | 11.06 | |
| Published: Deep PPG, CNN ensemble ([2019](https://doi.org/10.3390/s19143079)) | 7.65 | |
| Published: BeliefPPG, neural network ([2023](https://arxiv.org/abs/2306.07730)) | 3.57 | |

The final model's error ranges from 2.5 to 9.8 bpm across the 15 people.

### Motion locking and data leakage

- **Locking onto motion.** When the arm moves, the strongest rhythm in the PPG can be the arm and not the pulse. Errors over 20 bpm fell from 32.7% of windows with the FFT to 7.1% with the final model. The ones near an arm-motion frequency fell from 13.7% to 1.8%, counting estimates within 5 bpm of one of the three tallest accelerometer peaks. Most of these matches could be coincidence: compared with the motion of a different window from the same person and activity, 10.2% and 1.5% still match.
- **Leakage from a random split.** Consecutive windows share 6 of their 8 seconds, so a random split puts near-copies of the test windows, and other windows of the same people, into the training set. With a random split, k-nearest neighbors appears to reach 8.1 bpm. On people it has not seen, the same model has an error of 13.1 bpm.
- **Leakage from early stopping.** By default, scikit-learn's gradient boosting decides when to stop on a random 10% of the training windows, which overlap the windows it is fitting. I turned this off, chose the number of trees with folds grouped by person, and added a test that checks it stays off.

![Spectra of one window: the tallest PPG peak matches the accelerometer, and the second peak matches the ECG heart rate](figures/motion_artifact.png)

*One 8-second window on the stairs. The FFT picks the tallest PPG peak, which is the arm motion at 101 bpm. The pulse is the second peak. The ECG gives 144 bpm and the final model 143 bpm.*

## Run it

Python 3.12. The tests run without the dataset:

```bash
git clone https://github.com/elijahgkschechter/ppg-hr-estimation.git
cd ppg-hr-estimation
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e .
pytest
```

To rebuild every number and figure, download [PPG-DaLiA](https://doi.org/10.24432/C53890) and unpack it next to this folder, so that the first person's file is at `../ppg+dalia/PPG_FieldStudy/S1/S1.pkl`. Then run:

```bash
bash scripts/reproduce.sh    # 1.5 to 2 hours on an Apple-silicon Mac
```

## Repository layout

```
src/ppghr/      Python package
  data.py         load the raw files, check them, save the wrist signals
  windows.py      cut 8-second windows aligned with the ECG labels
  baseline.py     band-pass filter, spectrum, FFT estimate
  features.py     inputs for gradient boosting
  models.py       gradient boosting, snapping to PPG peaks
  deep.py         CNN (PyTorch)
  evaluate.py     leave-one-subject-out and nested evaluation
  metrics.py      MAE and share of windows within 5 bpm
  validation.py   agreement with ECG, types of large errors
scripts/        dataset preparation, one script per model, figures, reproduce.sh
notebooks/      01 to 07, from the raw signals to the error analysis
results/        JSON files with the numbers in this README
tests/          32 tests: 30 use synthetic data, 2 need the dataset
```

## Data

PPG-DaLiA covers eight activities: sitting, stairs, table soccer, cycling, driving, lunch, walking and desk work. The transitions between them make up 27% of the windows and are included in all results. The wrist device is an Empatica E4 with PPG at 64 Hz and a 3-axis accelerometer at 32 Hz. The device has already processed its PPG signal, so this project does not use raw optical channels. The dataset provides an ECG heart rate for every 8-second window, with a new window every 2 seconds, for 64,697 windows in total.

## Method

1. **FFT.** Band-pass from 0.5 to 4 Hz (30 to 240 bpm), then the tallest peak of the spectrum.
2. **Gradient boosting.** The inputs are the PPG and accelerometer spectra, their tallest peaks, the amount of motion, and the peaks of the previous 30 seconds. The estimate then moves to the nearest PPG peak within 10 bpm.
3. **CNN.** Five 1-D convolution layers (36,466 parameters) read the PPG and accelerometer spectra of the current window and the seven before it. The output is a probability for each heart rate between 30 and 240 bpm. The final model averages three networks trained with different random seeds.

Both models use only the current and past windows.

## Agreement with chest ECG

| All 64,697 windows | FFT | Final model |
|---|---:|---:|
| Bias (mean of estimate minus ECG) | −15.0 bpm | −0.3 bpm |
| 95% limits of agreement | −66.1 to 36.1 bpm | −22.6 to 21.9 bpm |
| Mean absolute percentage error | 18.0% | 6.3% |
| Pearson correlation | 0.40 | 0.87 |
| Within 5 bpm or 10% of ECG, whichever is larger | 57.6% | 82.5% |
| More than 20 bpm off | 32.7% | 7.1% |

The windows overlap and come from 15 people, so this table describes the sample and does not predict the agreement for other people.

![Bland-Altman plots for the FFT and the final model](figures/bland_altman.png)

The final model beats the FFT for all 15 people (Wilcoxon signed-rank test, p < 0.001) and gradient boosting for 13 of 15 (p = 0.003).

![Mean absolute error of the FFT, gradient boosting and the final model for each activity](figures/error_by_activity.png)

## Where it fails

- **Very low and very high heart rates.** The small overall bias hides a trend. The final model reads 6.4 bpm too high on average when the ECG rate is 50 bpm or less, and 10.3 bpm too low when it is above 130 bpm. Over 40% of the windows in each group come from one person (S12 and S5). Without them, the averages are 1.3 bpm too high and 6.3 bpm too low.
- **Motion.** The error is 2.1 bpm in the stillest fifth of the windows and 9.3 bpm in the fifth with the most motion. Table soccer (13.4 bpm) and stairs (10.8 bpm) are the hardest activities.
- **Sitting.** The final model is no better than the FFT here (2.9 and 2.7 bpm).
- **Two people at rest.** S12 has the lowest resting heart rate in the dataset, about 45 bpm. While S12 sits, the final model is off by 13.8 bpm and the FFT by only 2.5 bpm. More than half of the model's large errors there are close to double the true rate. For S8, both methods are off by about 7 bpm while sitting. A weak optical signal could explain that, but I have not confirmed it.

![Heart rate of subject S1 over the whole recording: FFT, final model and chest ECG](figures/tracking_S1.png)

*One whole recording (subject S1). Gray bands mark stairs, table soccer, cycling and walking.*

## How the models were chosen

- The feature set, the number of trees and the snapping step of the gradient-boosting model were chosen by cross-validation inside the 14 training people (nested cross-validation).
- The CNN has one fixed configuration. Three training runs gave 6.02, 6.04 and 6.06 bpm.
- The final model I planned first was an average of the CNN and gradient boosting. It scored 6.53 bpm, worse than the CNN alone, so I dropped it and later averaged three CNNs instead. I made both choices after seeing results on the same 15 people, so 5.64 bpm may be slightly optimistic.

## Limitations

- **Skin tone cannot be assessed.** Eleven of the 15 people have Fitzpatrick skin type 3 and none have type 5 or 6. I found no relationship between skin type and error (Spearman ρ = 0.24, p = 0.38), but a sample like this cannot show that the method works equally well for everyone.
- **Small sample.** The data covers 15 people, one wrist device and one protocol.
- **Large errors remain.** The limits of agreement are about ±22 bpm, mostly because of windows with strong motion.
- **The comparison with Deep PPG is close but not exact.** The CNN here sees 22 seconds of signal and averages three networks. Deep PPG sees 20 seconds and averages seven.

## References

- Reiss, A., Indlekofer, I., & Schmidt, P. (2019). *PPG-DaLiA* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C53890 (CC BY 4.0, not included in this repository)
- Reiss, A., Indlekofer, I., Schmidt, P., & Van Laerhoven, K. (2019). Deep PPG: Large-scale heart rate estimation with convolutional neural networks. *Sensors*, 19(14), 3079. https://doi.org/10.3390/s19143079
- Bieri, V., Streli, P., Demirel, B. U., & Holz, C. (2023). BeliefPPG: Uncertainty-aware heart rate estimation from PPG signals via belief propagation. *Conference on Uncertainty in Artificial Intelligence (UAI)*. https://arxiv.org/abs/2306.07730

MIT License. Elijah Schechter.

I built this with an AI coding assistant (Claude/Antigravity). I ran every experiment myself and can walk through every design decision.
