# Verification guide — WT literature update 2026-11

Checklist for manually verifying every analysis cell of the 11 rows added to `literature_review_wt.csv` on 2026-11-25 (data rows 129–139, in the order below). PDFs are in `pdfs_2026-11/`.

**How to read the tables**
- *Where*: the page number is the PDF page as your viewer shows it (not the journal's printed page number), plus the section, table, figure or equation.
- *What to look for*: a short verbatim quote you can search for with Ctrl+F (ligatures and line breaks may stop an exact match, so search for a distinctive part of it), or `inferred: …` / `not stated` where the value isn't in the paper verbatim.
- Multi-valued cells (features, models, metrics) have one line per item.
- All 216 quotes were checked automatically against the extracted PDF text and the cited page; 214 matched. Two didn't match the text exactly, both harmless: one is a label ("Case 1/2") and one contains an X̄ glyph.
- The bibliographic columns (Authors through bibtex) come from Crossref and are not covered here; it's enough to check them against each PDF's first page. Note: Crossref gives renene.2025.124008 the year **2026**, because it is the January 2026 issue (vol. 256).

**Suspected errors found while writing this guide. Please decide on these first:**
1. **Gonzalez 2024 (Wind Eng.)**
   - *Used Features*: Turbulence Intensity and Wind Shear only colour the scatter plots (Figs 7–8). They are not inputs to the binned power curves, so consider removing them.
   - *Number of Turbines*: the KIYU count (~16) is inferred from farm capacity divided by turbine rating and is shaky.
   - *Time period*: the abstract says 5 years, but the dates give 4.
2. **Rodríguez-López 2020 (Energies)**, *Used Features*: Air Pressure is only used to build the training target (p.12–13), so consider removing it.
3. **Michalakopoulos 2025 (Renew. Energy)**
   - *Available Features* "(1) 5": the paper names only 4 columns; the 5 comes from outside knowledge of the Kaggle dataset. Suggest "(1) 4" or empty.
   - *Power per WT*: Table 1 says 850 kW, but the text says 852 kW. Minor.
4. **Dhungana 2025 (Energy Informatics)**
   - *Location / Onshore-Offshore / Power per WT* were copied from the existing EDP row; the paper doesn't state them. "Offshore" may be wrong in **both** this row and the old EDP row.
   - *Available Features* is 124 here (83 turbine signals + 41 meteo), but the old EDP row says 121.
5. **Inconsistencies within the papers themselves** (the table follows the main text):
   - Mushtaq 2024: the abstract says "Turkey and China", but Sec. 4.1 puts DS2 in the North Sea.
   - Mehmood 2025: the Fig. 15 caption calls wind farm 3 offshore, but Sec. 3 says onshore.

---

## 1. Comparison of power curve monitoring methods (Cambron 2017), `10.1051_e3sconf_20172200024.pdf`
Conference paper comparing power-curve *monitoring* methods (bins/RF models + Shewhart/EWMA control charts, copula monitoring, Performance Index) on two industrial case studies. Note: the PDF repeats content: pages 2/3, 4/5 and 6/7 are near-duplicates, so either page of a pair works.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p.1–2, Abstract & §1 | "objective of this actual work is to compare some of the proposed PCM methods using common data sets" |
| Contains Experiments and Results for WTPC | True | p.6–8, §4 Results, Fig. 3–6 | "both power curve model-based PCM could easily detect the shift"; inferred: monitoring experiments with PC models, coded like the 2016 Cambron EWMA row |
| Full Text Available | True | whole PDF (8 pages) | open access (CC BY 4.0), p.1 footer |
| Used Features: Air Density | Air Density | p.4 (=p.5), §3.1.2 Random Forest; p.3 §2.2 | "random forest … will have the wind speed and the air density as inputs factors" / "corrected for the effect of air density" |
| Used Models: IEC Standard | IEC Standard | p.3, §3.1.1 Bins Model | "splitting wind speed data by an interval of 0.5 m.s-1 … recommended by the IEC standard" |
| Used Models: RF | RF | p.4 (=p.5), §3.1.2 | "a model using a random forest is use to predict the WT power" |
| Used Models: EWMA | EWMA | p.4 (=p.5), §3.1.3; p.7 §4.1.2 Fig. 4 | "a EWMA chart is use in [5]" |
| Used Models: Shewhart Control Chart | Shewhart Control Chart (new category) | p.4 (=p.5), §3.1.3; p.6 §4.1.2 Fig. 3 | "A X̄ Shewhart chart is use in [4]" |
| Used Evaluation Metrics | (empty) | p.1 Abstract; p.3 §3 intro | "The metric used to compare the PCM methods is the time needed to detect a change"; no error metric (RMSE etc.) anywhere, results only as detection dates in §4 / Fig. 3–6 |
| Dataset Description | Industrial wind farm in Canada (in service since 2005), two case studies: (A) erroneous curtailment activation, (B) blade leading-edge erosion | p.3, §2.2 Case Studies | "industrial wind farm located in Canada … in service since 2005" |
| Dataset From Date | (empty) | p.3 §2.2 | not stated; inferred from p.6–7 result dates (false positive 2010-02-14, detections 2012-04…2012-08) that the data spans ≈2010–2012 |
| Dataset To Date | (empty) | p.3 §2.2 | not stated (see above) |
| Time period | (empty) | p.3 §2.2 | not stated |
| Granularity | 10 min | p.3, §2.2 | "10-minute averages are use rather than the high frequency data" |
| Number of Turbines | 2 | p.3, §2.2 | "met masts are not available for these two WTs"; inferred: one WT per case study |
| Location | Canada | p.3, §2.2 | "industrial wind farm located in Canada" |
| Available Features | (empty) | p.3 §2.2 | not stated (only 1 Hz archive mentioned) |
| Power per WT | (empty) | p.3, §2.2 | "The WTs are MW class and pitch regulated" (no exact rating) |
| Onshore/Offshore? | Onshore | p.3, §2.2 | not stated; inferred: Canadian industrial farm, nacelle anemometer, icing filter |
| Observed Failures | 2 (erroneous curtailment activation; progressive blade leading-edge erosion) | p.3, §2.2 | "erroneous activation of a curtailment algorithm" / "performance degradation caused by blade leading edge erosion" |
| Dataset Availability | No | p.8, Acknowledgements | "Special thanks go to the participating industrial partner."; no data link |
| Source Code Availability | No | whole PDF | not stated (no code link) |

*CSV data row 129 · DOI 10.1051/e3sconf/20172200024*

---

## 2. Wind speed vector–wind power curve with improved Transformer (Zha 2023), `10.1016_j.epsr.2022.108838.pdf`
Original research paper: wind-farm-level power curve from multi-height wind speed/direction with a CEEMDAN-denoised "improved Transformer", compared against SVR/CNN/BPNN/LSTM.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p.1, Abstract | "this paper presents a high-precision wind power curve modeling method" |
| Contains Experiments and Results for WTPC | True | p.8, Sec. 4.3, Table 3 | "Comparison of accuracy metrics for different methods." |
| Full Text Available | True | whole PDF (10 pages + refs) | full text present |
| Used Features: Wind Direction | wd10–wd80 | p.6, Sec. 4.1, Table 1 | "(ws10, wd10) wind speed and direction at 10 m height" |
| Used Features: Wind Speed at Multiple Heights (new) | ws10/30/50/70/80 | p.6, Table 1; p.4 (end of Sec. 3) | "The time series of wind speed vectors containing different heights are used as input" |
| (Used Features: lag window, not a separate entry) | 32-step history | p.6, Sec. 4.2.1; p.7, Table 2 | "is set to be 32, the RMSE is 14.856 MW" |
| Used Models: Transformer (new) | improved Transformer | p.1, Abstract; p.8, Table 3 | "the improved Transformer network is proposed with two convolutional layers" |
| Used Models: CNN | CNN (benchmark) | p.8, Sec. 4.3, Table 3 | "some methods, such as SVR, CNN, BPNN, and LSTM are introduced" |
| Used Models: LSTM | LSTM (benchmark) | p.8, Sec. 4.3, Table 3 | same quote as above |
| Used Models: SVR | SVR (benchmark) | p.8, Sec. 4.3, Table 3 | same quote as above |
| Used Models: Feed forward NN | BPNN (benchmark) | p.8, Sec. 4.3, Table 3 | same quote as above (BPNN = backprop feed-forward NN) |
| Used Evaluation Metrics: MAE | MAE | p.5, Sec. 3.4, Eq. 9; p.8, Table 3 | "the mean absolute error (MAE), root mean square error (RMSE)" |
| Used Evaluation Metrics: RMSE | RMSE | p.5, Sec. 3.4, Eq. 10; p.8, Table 3 | same quote as above |
| Used Evaluation Metrics: sMAPE | sMAPE | p.5, Sec. 3.4, Eq. 11; p.8, Table 3 | "symmetric mean absolute percentage error (sMAPE)" |
| Used Evaluation Metrics: Pass Rate (new) | PR | p.5, Sec. 3.4, Eq. 12; p.8, Table 3 | "and pass rate (PR) are chosen to measure the model" |
| Used Evaluation Metrics: Mean error | μ | p.5, Sec. 3.4; p.9, Table 4 | "the mean error (μ), standard deviation (σ), and the goodness-of-fit (R2)" |
| Used Evaluation Metrics: R^2 | R2 of normal fit to errors | p.5, Sec. 3.4; p.9, Table 4 | "The closer R2 is to 1, the closer the error is to the normal distribution." |
| Dataset Description | China wind farm, met tower ws/wd at 5 heights + farm power, SCADA | p.5–6, Sec. 4.1, Table 1 | "Wind information data are measured by sensors placed at different heights of the wind tower" |
| Dataset From Date | 01.06.2019 | p.5, Sec. 4.1 | "from June 1, 2019 to December 30, 2019" |
| Dataset To Date | 30.12.2019 | p.5, Sec. 4.1 | same quote as above |
| Time period | 7 months | p.5, Sec. 4.1 | inferred: June 1 – Dec 30, 2019 |
| Granularity | 15 min | p.6, Sec. 4.1 | "The sampling interval is 15 min" |
| Number of Turbines | (empty) | p.5, Sec. 4.1 | not stated: only "a certain wind farm in China"; power is farm output in MW |
| Location | China | p.5, Sec. 4.1 | "of a certain wind farm in China" (p.1 affiliation: State Grid Gansu) |
| Available Features | 11 | p.6, Table 1 | inferred: 5 wind speeds + 5 wind directions + power |
| Power per WT | (empty) | p.5, Sec. 3.4 / 4.1 | not stated: only "Pmax is the maximum wind power output of the wind farm" |
| Onshore/Offshore? | (empty) | p.5, Sec. 4.1 | not stated (met tower suggests onshore) |
| Observed Failures | (empty) | whole paper | not stated: denoising via CEEMDAN only, no fault/outlier counts |
| Dataset Availability | No | p.10, "Data Availability" | "The data that has been used is confidential." |
| Source Code Availability | No | whole PDF | not stated (no code/GitHub link) |

⚠ suspected error: none found.

*CSV data row 130 · DOI 10.1016/j.epsr.2022.108838*

---

## 3. Hybrid iForest-DBSCAN for anomaly detection and WPC modelling (Mehmood 2025), `10.1016_j.eswa.2025.128381.pdf`
Original research paper, mainly anomaly detection on SCADA data; the normal-behaviour power curve is fitted with LOESS on wind speed and shown only as figures (no accuracy metrics).

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p.1, Abstract | "introduces a novel strategy that combines the strengths of Isolation Forest (iForest)" |
| Contains Experiments and Results for WTPC | True (borderline) | p.6, Sec. 2.4; p.7–11, Figs. 7–12 (b)/(d)/(e) | "Smooth power curve with normal data with upper and lower limits" – figures only, no PC error table |
| Full Text Available | True | whole PDF (14 pages incl. refs) | full text present |
| Used Features: Wind Speed Only | Wind Speed Only | p.5, Figs. 3–5; p.7–11, Figs. 7–12 | inferred: all power curves are plotted as power vs. wind speed; LOESS has one predictor x (p.6, Eq. 3) |
| Used Models: LOESS (new) | LOESS | p.6, Sec. 2.4 | "a locally weighted regression method was applied" / "LOESS combines the simplicity of linear least-squares regression" |
| (Not listed: iForest, DBSCAN, SVM, k-NN, PCHIP) | anomaly detection / imputation only | p.4, Sec. 2.1–2.3; p.12, Fig. 16; p.13 | "The SVM requires the highest processing time, with K-NN as the second" |
| Used Evaluation Metrics | (empty) | p.13, Table 3; p.12, Figs. 13–16 | only anomaly-detection metrics: "Accuracy Precision F1-score Recall" + computation time; no power-curve error metric |
| Dataset Description | three Chinese wind farms (2 offshore 4 MW, 1 onshore 1.5 MW) | p.7, Sec. 3 | "two offshore wind farms with capacities of 4 MW, located in the East China Sea" |
| Dataset From Date | (empty) | p.7, Sec. 3 | not stated: only "for one year" |
| Dataset To Date | (empty) | p.7, Sec. 3 | not stated |
| Time period | 1 year | p.7, Sec. 3 | "collected from three wind farms for one year at ten-minute time intervals" |
| Granularity | 10 min | p.7, Sec. 3 | same quote as above |
| Number of Turbines | 3; ?; ? | p.8, Sec. 3.2 / 4.1 | "wind turbines T1, T2, and T3 in offshore wind farm 1"; WF2 = "Case 1/2", WF3: not stated |
| Location | East China Sea, Jiangsu; Yumen City, Gansu | p.7, Sec. 3 | "East China Sea, Jiangsu Province, China" / "Yumen City, Gansu Province, China" |
| Available Features | 7 | p.7, Sec. 3.1 | "wind speed, wind direction, rotor speed, temperature, yaw error, blade pitch angle, and power" |
| Power per WT | 4/1.5 | p.7, Sec. 3 | "A three-bladed wind turbine with a rated power capacity of 4 MW and 1.5 MW" |
| Onshore/Offshore? | Beides | p.7, Sec. 3 | "two offshore wind farms" / "One onshore wind farm" |
| Observed Failures | (empty) | p.8–13, Sec. 4 | not stated: anomalies shown in figures/confusion matrices but never counted |
| Dataset Availability | On Request | p.14, "Data availability" | "Data will be made available on request." |
| Source Code Availability | No | whole PDF | not stated (no code/GitHub link) |

⚠ suspected error: none in the CSV row. In the paper, the Fig. 15 caption on p.12 says "dataset 3 (offshore wind farm 3)", which contradicts Sec. 3/4.3, where wind farm 3 is onshore. I kept onshore.

*CSV data row 131 · DOI 10.1016/j.eswa.2025.128381*

---

## 4. Hybrid short-term wind power forecasting with theoretical power curves and TFT (Michalakopoulos 2025), `10.1016_j.renene.2025.124008.pdf`
Day-ahead wind power *forecasting* paper (Temporal Fusion Transformer vs. stacked LSTM, each with/without the theoretical power curve as a physics-informed input) on two single-turbine datasets. Borderline for WTPC.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p.1, Abstract | "This study proposes a novel hybrid WPF model" |
| Contains Experiments and Results for WTPC | True | p.8–10, §4.4 Results, Table 4 (p.10) | inferred: forecasting experiments using theoretical PC as input; borderline, coded like existing forecasting rows |
| Full Text Available | True | whole PDF (11 pages) | open access CC BY, p.1 footer |
| Used Features: Wind Direction | Wind Direction | p.5, §4.1; p.7, §4.2 | "date/time, active power output (kW), wind speed (m/s) and wind direction" / "sine and cosine components of the wind direction" |
| Used Features: Datetime | Datetime | p.7, §4.2 | "time step feature is decomposed into month, week, day, hour, minute and season" |
| Used Features: Ambient Temperature | Ambient Temperature | p.7, §4.1 & §4.2 | "hourly values of air temperature, dew point temperature, and sea-level pressure" |
| Used Features: Air Pressure | Air Pressure | p.7, §4.1/§4.2; p.4 Eq. (4) | "the temperature, dew point, pressure and relative humidity are also included" |
| Used Features: Humidity | Humidity | p.7, §4.2; p.4 Eq. (3a) | "relative humidity"; inferred: dew point also mapped here (no own category) |
| Used Features: Air Density | Air Density | p.4, §3.1 Eq. (6) | "the missing air density variable can be calculated"; inferred: used inside theoretical power, unclear if a separate input column |
| Used Features: Theoretical_Power_Curve | Theoretical_Power_Curve | p.7, §4.2 | "the new theoretical power data column is added to each respective dataset as an input feature" |
| Used Models: Temporal Fusion Transformer | Temporal Fusion Transformer (new category) | p.4–5, §3.2; Table 2 (p.7) | "The TFT is a transformer-based DL model introduced by Lim et al." |
| Used Models: LSTM | LSTM | p.7, §4.2; Table 3 (p.8) | "It incorporates three consecutive LSTM layers for feature extraction" |
| Used Models: Power-coefficient based model | Power-coefficient based model | p.3, §3.1 Eq. (1) | "𝑃𝑡ℎ = 1/2 𝐴𝜌𝑣³𝐶𝑝"; inferred: theoretical PC used as input + FSI reference, not trained |
| Used Evaluation Metrics: MAE | MAE | p.8, §4.3 Eq. (14); Table 4 (p.10) | "the metrics used were the Mean Absolute Error (MAE)" |
| Used Evaluation Metrics: MAPE | MAPE | p.8, §4.3 Eq. (15); Table 4 | "the Mean Absolute Percentage Error (MAPE)" |
| Used Evaluation Metrics: RMSE | RMSE | p.8, §4.3 Eq. (16); Table 4 | "the Root Mean Squared Error (RMSE)" |
| Used Evaluation Metrics: R^2 | R^2 | p.8, §4.3 Eq. (17); Table 4 | "the Coefficient of Determination (𝑅2)" |
| Used Evaluation Metrics: Forecast Skill Index | Forecast Skill Index (new category) | p.8, §4.3 Eq. (18)–(19); Table 4 | "a modified version of FSI is introduced, named FSI-WPF" |
| Dataset Description | (1) Kaggle 'Wind Turbine Scada Dataset' (Nordex N117, Yalova, Turkey); (2) Byrne & MacArtain Vestas V52 … (Ireland); plus Open-Meteo weather with ±3% noise | p.5 §4.1 (Kaggle), p.6 (Vestas), p.7 (Open-Meteo); refs [48]–[50] p.11 | "The first dataset is the Wind Turbine Scada Dataset from Kaggle [48]" / "multiplied each weather variable by a small random error in the ±3% range" |
| Dataset From Date | (1) 01.01.2018 (2) 2016 | p.5 §4.1; p.6 | "at ten minute intervals throughout the year 2018" / "nearly four years, from 2016 to 2020"; inferred: exact day 01.01. not stated |
| Dataset To Date | (1) 31.12.2018 (2) 2020 | p.5 §4.1; p.6 | same quotes; inferred: 31.12. not stated |
| Time period | (1) 1 year (2) ~4 years | p.5; p.6 | "over the course of nearly four years" |
| Granularity | 10 min | p.5 §4.1; p.6; p.7 | "Since the meter readings were recorded at 10-min intervals" |
| Number of Turbines | 2 | p.1 Abstract; Table 1 (p.5) | "real-world datasets from two distinct wind turbines" |
| Location | Yalova Province, Turkey; Dundalk, Ireland | p.5 §4.1; p.6 | "near the town of Esenkoy in the Yalova Province, Turkey" / "campus of the Dundalk Institute of Technology in Ireland" |
| Available Features | (1) 5; (2) ? | p.5 §4.1; p.7 §4.2 | inferred: paper lists only the 4 used columns ("date/time, active power output (kW), wind speed (m/s) and wind direction"); "5" comes from external knowledge of the Kaggle dataset (incl. Theoretical_Power_Curve column) — not stated in paper |
| Power per WT | 3.6; 0.85 | Table 1 (p.5); p.6 | "Rated power [kW] 3600.0 850.0" (text p.6 says "852 kW") |
| Onshore/Offshore? | Onshore | p.5; p.6; ref [49] p.11 | not stated explicitly; inferred: "mountainous region" / "urban setting" / "coastal peri-urban environment in Ireland" |
| Observed Failures | (empty) | p.7 §4.2; p.10 §4.5 | not stated; outliers only filled with neighbour means ("identified and filled with the neighboring mean values") |
| Dataset Availability | Yes | refs [48] Kaggle URL and [49] Data in Brief 48 (2023) 109227, p.11 | "https://www.kaggle.com/datasets/berkerisen/wind-turbine-scada-dataset/" |
| Source Code Availability | No | whole PDF | not stated (only MetPy library link, footnote p.7) |

⚠ suspected error: Available Features "(1) 5" is not supported by the paper text (paper names only 4 used columns); consider "(1) 4 used; (2) ?" or leaving it empty.
⚠ suspected error (minor): Power per WT 0.85 follows Table 1 (850 kW), but text on p.6 says 852 kW — paper is internally inconsistent; value is fine either way.

*CSV data row 132 · DOI 10.1016/j.renene.2025.124008*

---

## 5. Wind Power Curve Data Cleaning by Image Thresholding (Liang 2021), `10.1109_TSTE.2020.3045782.pdf`
Data-cleaning / outlier-detection paper (MDUE image thresholding) for wind power curve scatter data; evaluated as a classification task, no power curve model fitted.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p.1, Abstract | "This paper proposes a new algorithm of WPC abnormal data detection and cleaning" |
| Contains Experiments and Results for WTPC | False | p.7, §IV.B Metrics; p.8 Table II | "precision rate P, recall rate R and F1-score are defined as"; inferred: only cleaning performance vs. expert labels is evaluated, no PC model; consistent with existing Long et al. (image-based cleaning) row = False |
| Full Text Available | True | whole PDF (11 pages) | IEEE Xplore download via Uni Würzburg licence (page footers) |
| Used Features … Source Code Availability (all analysis columns) | (empty) | p.7 §IV, p.8 Table II | empty because Contains Experiments = False (table convention). For reference, if recoded True: data p.7 §IV.A + Table I ("37 wind turbine SCADA data in Gaojiagou and Matang wind farm"; 10 min; 1500 kW; 17 + 20 WT; Shanxi/Jiangsu, China; 2015/04/01–2016/12/31 and 2016/01/01–2016/08/31); compared methods p.7 §IV.C "K-means [5], LOF [4], CA [3] and ACBM [20]" + IDCA; metrics p.7 §IV.B + p.8 Table II (P, R, F1, accuracy, time, deletion rate) |

*CSV data row 133 · DOI 10.1109/TSTE.2020.3045782*

---

## 6. Modeling WT power curves: effects of environmental temperature (Rodríguez-López 2020), `10.3390_en13184941.pdf`

Methodological paper: a fuzzy-logic expert system that selects per-zone sub-models, with two cascaded MLPs for the ramp zone, applied to simulate global-warming losses on a Spanish wind farm.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p1, Abstract | "A novel methodology to model the power curves of wind turbines ... is proposed" |
| Contains Experiments and Results for WTPC | True | p13, Sec. 3.1 | "The goodness of fit of the model (zone 2) is very good (R2 = 0.9935" |
| Full Text Available | True | whole PDF (21 pages) | inferred: full PDF provided |
| Used Features: Ambient Temperature | Ambient Temperature | p13, Sec. 2.3.2 end | "considering wsreal and Treal as inputs and the objective variable wsref" |
| Used Features: Air Pressure | Air Pressure | p10, Sec. 2.3.1 list; p12–13 | "Barometric Pressure [bar]"; "measured barometric pressure (Preal) and measured temperature (Treal)" — used only to build the training target |
| Used Models: MLP | MLP | p12, Sec. 2.3.2 | "two neural networks of the MLP type were used" |
| Used Models: Fuzzy Logic Expert System | Fuzzy Logic Expert System (new category) | p11, Sec. 2.3.2; p11 Fig. 5; p12 Fig. 6 | "The module of Fuzzy logic rules is responsible for the selection of the submodel" |
| Used Evaluation Metrics: R^2 | R^2 | p13, Sec. 3.1; p14 Fig. 8 | "(R2 = 0.9935 in Figure 8)" |
| Used Evaluation Metrics: Percentage Error | Percentage Error | p13, Sec. 3.1 | "The average percentage error obtained with the validation data set was −0.39%" |
| Used Evaluation Metrics: Mean error | Mean error | p13, Sec. 3.1 | "and the average error was −8.69 kW" |
| Dataset Description | SCADA of a Spanish wind farm, 20 WTs (~4.2M 10-min records) | p9, Sec. 2.3.1 | "approximately 4,204,800 ten-minute time records" |
| Dataset From Date | 01.01.2008 | p9–10, Sec. 2.3.1 | "corresponds to the entire period of 4 years (2008–2011)" — inferred: only years given, day/month assumed |
| Dataset To Date | 31.12.2011 | p10, Sec. 2.3.1 | same quote; day/month assumed |
| Time period | 4 years | p9, Sec. 2.3.1 | "with 1.5 MW of unit power for a period of 4 years" |
| Granularity | 10 min | p9, Sec. 2.3.1 | "ten-minute time records" |
| Number of Turbines | 20 | p9, Sec. 2.3.1 | "come from 20 wind turbines located in Spain" |
| Location | Spain | p9, Sec. 2.3.1 | "20 wind turbines located in Spain" — exact farm not named |
| Available Features | 4 | p10, Sec. 2.3.1 list | "Air Temperature", "Barometric Pressure", "Wind speed", "Power" — selected variables; total SCADA variables not stated |
| Power per WT | 1.5 | p9, Sec. 2.3.1 | "with 1.5 MW of unit power" |
| Onshore/Offshore? | Onshore | whole PDF | not stated; inferred: Spanish wind farm, no offshore mention |
| Observed Failures | (empty) | p10, Sec. 2.3.1 filter list | not stated: only filter rules for "turbine is damaged or stopped"; no failure count |
| Dataset Availability | No | p19, end matter | not stated: end matter has Author Contributions / Conflicts of Interest but no Data Availability Statement |
| Source Code Availability | No | whole PDF | not stated: no code link or statement |

⚠ suspected error: "Air Pressure" as a Used Feature is questionable. The deployed model's inputs are only wind speed and temperature (p13). Pressure only enters Eq. (13) to compute the wsref training target.

*CSV data row 134 · DOI 10.3390/en13184941*

---

## 7. Comprehensive approach to WTPC modeling (Mushtaq 2024), `10.1016_j.energy.2024.131981.pdf`
Original research paper: wind-speed-only power curve modelling with quantile-regression trees/NN after outlier filtering, benchmarked against 10 models on two SCADA datasets.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p.1, Abstract | "this study implements a dual-pronged refinement of WTPC modeling" |
| Contains Experiments and Results for WTPC | True | p.11, Table 8 | "The results of univariate power curve modeling for different models." |
| Full Text Available | True | whole PDF (12 pages + refs) | full text present |
| Used Features: Wind Speed Only | Wind Speed Only | p.6, Sec. 3.4; p.11, Table 8 caption | "The inputs are the wind speed data." / "univariate power curve modeling" |
| Used Models: Quantile Regression | DTQR, GBQR | p.5, Sec. 3.1; p.6, Sec. 3.3 | "Decision tree quantile regression (DTQR)" / "Gradient boosted decision tree quantile regression" |
| Used Models: QRF | RFQR | p.6, Sec. 3.2 | "Random forest quantile regression (RFQR)" |
| Used Models: NN with Quantile Loss | QRNN | p.6, Sec. 3.4 | "Quantile regression neural network (QRNN)" |
| Used Models: Decision Tree | DTR (benchmark) | p.8, Sec. 4.3; p.11, Table 8 | "Decision Tree Regression (DTR), Random Forest Regression (RFR) and Gradient Boosting" |
| Used Models: RF | RFR (benchmark) | p.8, Sec. 4.3; p.11, Table 8 | same quote as above |
| Used Models: Gradient Boosting Regression | GBR (benchmark) | p.8, Sec. 4.3; p.11, Table 8 | same quote as above |
| Used Models: k-NN | KNN (benchmark; also outlier filter) | p.8, Sec. 4.3; p.7, Sec. 4.2 Step 3 | "K-Nearest Neighbor (KNN), Support Vector Machine (SVM)" / "KNN is used to fit a curve" |
| Used Models: SVR | "SVM" (benchmark) | p.8, Sec. 4.3; p.11, Table 8 | inferred: "Support Vector Machine (SVM)" applied to regression → SVR |
| Used Models: Feed forward NN | BPNN (benchmark) | p.8, Sec. 4.3 | "backpropagation neural network (BPNN)" |
| Used Models: Logistic Function | 4-PLM, 5-PLM | p.8, Sec. 4.3 | "4 and 5 Parameter Logistic Models" |
| Used Models: Polynomial regression | 6-PRM, 9-PRM | p.8, Sec. 4.3 | "6-th and 9-th degree polynomial regression models" |
| Used Evaluation Metrics: MAE | MAE | p.8, Sec. 4.4, Eq. 7 | "Mean Absolute Error (MAE), Root Mean Square Error (RMSE)" |
| Used Evaluation Metrics: RMSE | RMSE | p.8, Sec. 4.4, Eq. 8 | same quote as above |
| Used Evaluation Metrics: R^2 | R2 | p.8, Sec. 4.4, Eq. 9 | "R-squared Error (R2) or the coefficient of determination" |
| Used Evaluation Metrics: Duration | Time (s) | p.11, Table 8 | column "Ave. Time (s)" |
| Dataset Description | DS1 Turkey 2 MW onshore; DS2 North Sea 2.5 MW offshore + met mast/LiDAR | p.7, Sec. 4.1 | "Dataset 1 encompassed 50,530 samples recorded at 10-min intervals from a 2 MW onshore" |
| Dataset From Date | 01.01.2018; 01.01.2018 | p.7, Sec. 4.1 | inferred: DS1 "throughout 2018"; DS2 "from January 2018 to March 2020" |
| Dataset To Date | 31.12.2018; 31.03.2020 | p.7, Sec. 4.1 | inferred from the same quotes (day not stated) |
| Time period | 1 year; ~2.25 years | p.7, Sec. 4.1 | inferred from the dates above |
| Granularity | 10 min | p.7, Sec. 4.1 | "recorded at 10-min intervals" / "at 10-min resolution" |
| Number of Turbines | 1; 1 | p.7, Sec. 4.1 | "from a 2 MW onshore turbine" / "for a 2.5 MW offshore turbine" |
| Location | Turkey; North Sea | p.7, Sec. 4.1 (vs. p.1 Abstract) | "located in Turkey" / "situated in the North Sea"; abstract: "operational wind turbines in Turkey and China" |
| Available Features | (empty) | p.7, Sec. 4.1 | not stated: "rection, ambient temperature, active power output, reactive power" (no count) |
| Power per WT | 2/2.5 | p.7, Sec. 4.1 | "2 MW onshore turbine" / "2.5 MW offshore turbine" |
| Onshore/Offshore? | Beides | p.7, Sec. 4.1 | "onshore turbine" (DS1), "offshore turbine" (DS2) |
| Observed Failures | 2098 / 13986 outliers removed | p.8, Table 1 | column "Total Outliers": DS1 2098, DS2 13986 |
| Dataset Availability | On Request | p.12, "Data availability" | "Data will be made available on request." |
| Source Code Availability | No | whole PDF | not stated (no code/GitHub link anywhere) |

⚠ suspected error: none in the CSV row. The paper itself contradicts itself on DS2's location (p.1 says China, p.7 says North Sea).

*CSV data row 135 · DOI 10.1016/j.energy.2024.131981*

---

## 8. Power curve modelling and scaling of fixed-wing ground-gen AWE systems (Joshi 2024), `10.5194_wes-9-2195-2024.pdf`
Original physics-based (quasi-steady) simulation of airborne-wind-energy kite power curves; not wind turbines, no SCADA data, so likely out of scope.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p1 abstract | "This work presents a fast model for estimating the net power output" |
| Contains Experiments and Results for WTPC | False | p1 abstract + Introduction; p11 Sect. 3.1 | "fixed-wing ground-generation airborne wind energy systems"; "the kite is represented as a point mass"; "inaccessible to conventional towered" wind turbines; "3.1 Simulation results of a 150 kW system" |
| Full Text Available | True | whole PDF (21 pages) | inferred: full PDF provided |
| analysis columns | empty | n/a | empty because it covers AWE kites, not WTs (physics-based simulation, no WT dataset). If kept: code is public (p19 "Code availability": "github.com/awegroup/AWE-Power"); data is not (p19: "company-specific data sets are not publicly") |

*CSV data row 136 · DOI 10.5194/wes-9-2195-2024*

---

## 9. ML approach for WT power forecasting for maintenance planning (Dhungana 2025), `10.1186_s42162-024-00459-4.pdf`
Original experimental study (labelled "REVIEW" by the journal): 9 ML forecasters on EDP SCADA data, horizons 10 min to 1 day.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p1 header; p1 abstract; p13 "Data description" | Header says "REVIEW Open Access", but abstract: "This study presents and compares nine machine learning (ML) methods" |
| Contains Experiments and Results for WTPC | True | p18 Table 4; p17–18 results text | "Table 4 Twenty minute forecasting performance of various machine learning models"; inferred: forecasting, not classic PC modelling, so check scope |
| Full Text Available | True | whole PDF (25 pages) | inferred: full PDF provided |
| Used Features: Datetime | Datetime | p9, Table 3 | "Timeline Timestamp Time resolution Day of Year / Hour of Day" |
| Used Features: Wind Direction | Wind Direction | p9, Table 3 | "Amb_WindDir_Relative_Avg Average wind direction" (relative, so arguably Yaw Misalignment) |
| Used Features: Ambient Temperature | Ambient Temperature | p9, Table 3 | "Avg_AmbientTemp Average temperature" |
| Used Features: Humidity | Humidity | p9, Table 3 | "Avg_Humidity Average humidity" |
| Used Features: Air Pressure | Air Pressure | p9, Table 3 | "Avg_Pressure Average pressure Pressure millibar" |
| Used Features: Blade Pitch Angle | Blade Pitch Angle | p9, Table 3 | "Blds_PitchAngle_Avg Average blade pitch angle" |
| Used Features: Rotor RPM | Rotor RPM | p9, Table 3 + text above it | "we use rotor RPM for power forecasting instead of tip speed ratio" |
| Used Models: Linear model | Linear model | p10, "Interpretable ML models", Eq. (4) | "LR is a basic machine learning technique"; "estimated using the ordinary least squares method" |
| Used Models: k-NN | k-NN | p11; p22 Appendix A | "KNN is a straightforward and intuitive algorithm for regression tasks" |
| Used Models: XGBoost | XGBoost | p1 abstract; p18 Table 4 | "eXtreme Gradient Boosting (XGBoost)" |
| Used Models: RF | RF | p1 abstract; p22 Appendix A | "the model consists of 50 decision trees, each with a maximum depth of 16" |
| Used Models: MLP | MLP | p12 | "MLP is a basic neural network with one hidden" |
| Used Models: Recurrent Neural Network (RNN) | RNN | p12 | "RNN :" model description paragraph |
| Used Models: GRU | GRU | p12 | "GRU is a simplified version of LSTM networks" |
| Used Models: LSTM | LSTM | p1 abstract; p12 | "Long Short-Term Memory (LSTM)" |
| Used Models: StemGNN (new) | StemGNN | p12 | "Spectral Temporal Graph Neural Network (StemGNN)" |
| Used Evaluation Metrics: MSE | MSE | p14, "Evaluation metrics" | "mean square error (MSE)" |
| Used Evaluation Metrics: RMSE | RMSE | p14 | "root mean square error (RMSE)" |
| Used Evaluation Metrics: MAE | MAE | p14 | "mean absolute error (MAE)" |
| Used Evaluation Metrics: MAPE | MAPE | p14 | "mean absolute percentage error (MAPE)" |
| Used Evaluation Metrics: Mean error | Mean error | p14 | "mean bias error (MBE)" (mapped MBE → Mean error) |
| Used Evaluation Metrics: RMBE | RMBE | p14 | "relative mean bias error (RMBE)" |
| Used Evaluation Metrics: R^2 | R^2 | p14 | "coefficient of determination (R2)" |
| Used Evaluation Metrics: Duration | Duration | p18, Table 4 column | "Model Forecast time (sec) MAE MAPE MBE RMBE MSE RMSE R2" |
| Dataset Description | EDP | p1 abstract; p13 | "These methods are applied to the EDP datasets" |
| Dataset From Date | 01.01.2016 | p13, "Data description" | "collected over two years (2016 and 2017)"; inferred: day not stated, timestamp example "2016-01-01 00:00:00" |
| Dataset To Date | 31.12.2017 | p13 | inferred: end of 2017; note "meteorological variables for the first five months were missing" |
| Time period | 2 years | p13 | "data were collected over two years (2016 and 2017)" |
| Granularity | 10 min; 1h | p13; p14 | "at 10-minute intervals"; "resampled from 10-minute intervals to one-hour intervals" |
| Number of Turbines | 4 | p13 | "four turbines signal measurements with IDs T01, T06, T07, and T11" |
| Location | Gulf of Guinea | not stated | not stated: copied from existing EDP row (anonymised coordinates); p13 Fig. 7 shows only relative location |
| Available Features | 124 | p13 | "turbine signal consists of 83 different parameters"; "meteorological file consists of 41 different parameters" |
| Power per WT | 2 | not stated | not stated: copied from existing EDP row |
| Onshore/Offshore? | Offshore | not stated | not stated: copied from existing EDP row |
| Observed Failures | (empty) | p13 | "turbine log, failure log, turbine signal, and meteorological data": failure log exists, but no failure count used/reported |
| Dataset Availability | Yes | p13; p23 "Data Availability" | "The datasets used in this work are publicly available." |
| Source Code Availability | No | p23 declarations | not stated: no code link/repository anywhere in text |

⚠ suspected error: "Onshore/Offshore? = Offshore" and "Location = Gulf of Guinea" are inherited from the existing EDP row and are not stated in this paper. The EDP coordinates are anonymised, and the EDP turbines are commonly described as onshore, so "Offshore" may be wrong both here and in the old EDP row (index 4). Worth checking against the EDP open-data documentation.
⚠ suspected inconsistency: Available Features is 124 here (83+41, as stated in the paper) vs 121 in the existing EDP row.

*CSV data row 137 · DOI 10.1186/s42162-024-00459-4*

---

## 10. A Review on Wind Turbine Deterministic Power Curve Models (Villanueva 2020), `10.3390_app10124186.pdf`
Literature review of parametric deterministic WTPC models (linear, quadratic, cubic, exponential, logistic, …); no own experiments.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | False | p1 (article type label + abstract); p2 Introduction | "Review"; "a review on the formulation of wind turbine deterministic power curve models"; "This paper focuses on reviewing" |
| Contains Experiments and Results for WTPC | False | p11, Sect. 5, Table 7 | "Table 7. Assessment of the WT power curves models."; "MAPE values are estimated to range from 0.025 to 0.1 by comparison" (qualitative ratings from the literature, no own data) |
| Full Text Available | True | whole PDF (15 pages) | inferred: full PDF provided |
| analysis columns | empty | n/a | empty because it is a review without own experiments/dataset (table convention) |

*CSV data row 138 · DOI 10.3390/app10124186*

---

## 11. Wind farm power curve under atmospheric stability regimes (Gonzalez 2024), `10.1177_0309524X241254473.pdf`

Descriptive observational study: wind *farm* power curves (IEC binning) of 3 Uruguayan wind farms, split by atmospheric stability; no predictive model, no error metrics.

| Column | Value | Where | What to look for |
|---|---|---|---|
| No Survey / Literature Review | True | p1, Abstract | "Analysis was performed considering 5 years of data from three wind farms" |
| Contains Experiments and Results for WTPC | True | p7, "Normalized wind farm power curves"; p9–10, Figs 9–11 | "Normalized wind power curves are computed for stable and unstable atmospheric conditions" — inferred: farm-level, descriptive only (borderline) |
| Full Text Available | True | whole PDF (12 pages) | inferred: full PDF provided |
| Used Features: Atmospheric Stability | Atmospheric Stability | p4, "Wind power farm analysis" | "regimes were determined by the vertical gradient of potential temperature" |
| Used Features: Turbulence Intensity | Turbulence Intensity | p8–9, Fig. 8 + text p9 | "for the same wind velocity, the wind power increases with increasing TI" — only scatter colouring, not a curve input |
| Used Features: Wind Shear | Wind Shear | p8, Fig. 7 | "wind power production decreases with increasing vertical gradient of velocity" — only scatter colouring |
| Used Features: Air Density | Air Density | p6–7, Eq. (1)–(2) | "for normalization, it is necessary to compute the air density using equation (1)" |
| Used Models: IEC Standard | IEC Standard | p7, Eq. (3)–(4) | "using the IEC 64100-12-1 standard binning method ... 0.5 m/s bins" |
| Used Evaluation Metrics | (empty) | p9–10, Figs 9–11 | not stated: results only shown as power-curve plots, no metric table anywhere |
| Dataset Description | UTE data, 3 wind farms (KIYU, PAMP, JPTE), towers MCME/PSOL/CTER; RH & pressure from CFSv2 | p2 "Wind farms"; p5 Table 3; p6 | "we consider data from three wind farms, namely, Kiyu, Pampa, and JPTE"; "NCEP Climate Forecast System Version 2 (CFSv2)" |
| Dataset From Date | 16.02.2017 | p3, top | "The time period analyzed in this work was 16/02/2017–16/02/2021" |
| Dataset To Date | 16.02.2021 | p3, top | same quote |
| Time period | 4 years | p3 vs p1 | inferred from dates; ⚠ abstract (p1) says "5 years of data" |
| Granularity | 1h | p3, top | "samples averaged over 1-hour intervals" |
| Number of Turbines | 3 wind farms (approx. 16 + 59 + 28 turbines) | p3, Table 1 | inferred: capacity ÷ rating (49.2/3.0, 141.6/2.4, 67.2/2.4); turbine counts not stated |
| Location | Uruguay | p2, "Wind farms"; p3, Fig. 1 | "Figure 1. Wind farms and tower measurement locations in Uruguay." |
| Available Features | 7 | p3 Table 2; p6 | inferred: wind speed (2 heights), direction, temperature (2 heights), farm power, + RH/pressure from reanalysis; not stated |
| Power per WT | 3.0/2.4 | p3, Table 1 | "Vestas V112/3.0" (KIYU), "Nordex N117/2.4" (PAMP, JPTE) |
| Onshore/Offshore? | Onshore | p2 "Wind farms"; p9 | "located on the shore of the La Plata River" — inferred onshore, not stated explicitly |
| Observed Failures | (empty) | p4, top | not stated; only curtailment filtered: "wind power data with imposed limitations in generation are filtered" |
| Dataset Availability | No | p11, Acknowledgements | "acknowledge ... (UTE) for providing access to wind and power data" — no data availability statement |
| Source Code Availability | No | whole PDF | not stated: no code link or statement |

⚠ suspected error: "Turbulence Intensity" and "Wind Shear" as *Used Features* are debatable. They only colour the scatter plots (Figs 7–8) and are not inputs to the binned power curves. Only Atmospheric Stability (used to split the data) and Air Density (normalization) actually shape the curves.
⚠ suspected error: "approx. 16" turbines at KIYU is uncertain. 49.2 / 3.0 = 16.4, which suggests the turbines are rated ≈3.075 MW (V112-3.075). The paper gives no count.

*CSV data row 139 · DOI 10.1177/0309524X241254473*

---
