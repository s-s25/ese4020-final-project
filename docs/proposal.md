# How much do later information and boosting improve flight-delay prediction?

## Group
MHC

## Topic
own

## Question
For 2025 flights between the FAA Core 30 airports, how much does test ROC AUC for a 15+ minute arrival delay rise from a week out (schedule) to the morning of departure (plus weather) to two hours out (plus inbound-aircraft status), and does gradient boosting's lead over logistic regression grow as information is added?

## Why it matters
Travelers choosing connection buffers and airlines planning crews need to know when a delay warning becomes reliable. Separating the value of information from that of model flexibility tells forecasters whether to invest in data or in models.

## Data
BTS Reporting Carrier On-Time Performance (https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ&QO_fu146_anzr=b0-gvzr): one row per domestic flight, with times, delays, cancellations and tail number. US government work, public domain (17 U.S.C. 105); we cite BTS.

NOAA NCEI Local Climatological Data v2 (https://www.ncei.noaa.gov/products/land-based-station/local-climatological-data): hourly airport weather observations. US government data, no stated use restrictions; we cite it. Version 1 stopped updating on 29 August 2025, so we use v2.

Both permit publishing derived figures. Neither holds personal data; tail numbers identify aircraft.

Loaded: 2,349,446 Core 30 flights in 2024 and 2,319,320 in 2025, after removing cancelled (1.5%, 1.4%) and diverted (0.3%) flights; 22.7% and 23.9% arrive 15+ minutes late; none lack a tail number. LCDv2 has all 30 stations for both years.

Inputs: 7 a week out (carrier, origin, destination, departure hour, weekday, month, distance); 19 on the morning of (6 weather variables per airport); 23 two hours out (weather refreshed, plus scheduled turn time and the inbound leg's status and delay so far). Inbound legs come from the full BTS file, so planes arriving from outside the Core 30 count.

## Baseline
Logistic regression with one-hot inputs and a ridge or lasso penalty (Sections 3C, 5B), tuned by 5-fold cross-validation on 2024 with folds grouped by calendar week. Sanity floors: always "on time", and each route and hour's 2024 delay rate.

## Comparison
Random forest and gradient boosting (Section 7B) on identical features and folds. Every model, baseline included, gets 20 random-search trials on a fixed 1-million-flight 2024 subsample, then is refit on all of 2024.

## Evaluation
ROC AUC on 2025, the test set, used once after every choice is fixed; average precision alongside, since under a quarter of flights are late. Error bars: 95% intervals from a bootstrap that resamples whole test days, since same-day flights share weather and cascading delays. Model gaps use a paired bootstrap; a gap whose interval covers zero is a tie. Every step learned from data (encodings, route rates, scaling) is fit inside the training folds.

## Key figure
x-axis: prediction point (week out, morning of, two hours out). y-axis: 2025 test AUC with 95% bootstrap intervals. One line each for logistic regression, random forest and boosting, plus a dashed line for the route-and-hour floor. The rise left to right is the value of information; whether the gap between lines widens is the value of flexibility.

## Risks and fallback
Leakage: two hours out, the inbound plane may still be airborne, so features use only events time-stamped before the prediction time, checked in code. If the weather join runs long, the fallback compares week out with two hours out using BTS alone, still answering both halves of the question.

## Who does what
Danny: BTS cleaning, schedule and inbound-aircraft features, baseline and floors.
Stephen: weather join, random forest and boosting, tuning, bootstrap and key figure.
Both: paper, AI log and video.

## AI plan
Claude for code (data loading, joins, pipelines, bootstrap), reviewing our features and folds for leakage, and editing prose. We read every line we keep, rerun results with fixed seeds, open every reference, and log use.