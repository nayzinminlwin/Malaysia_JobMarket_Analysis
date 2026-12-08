# CSC4600 Pair Assignment: Execution Plan

**Project:** Is AI replacing Malaysian talent and cutting salaries? A neutral, evidence-based test using OpenDOSM labour data, supported by JobStreet postings.
**Environment:** VS Code Jupyter notebook using the configured local IPython kernel (primary); Google Colab is optional. Dashboard in Looker Studio.
**Status of this document:** Phases A-D and E1-E3 are implemented and execution-verified against the project data. E4's H2-H5 outputs, F1-F2 employment projections and robustness checks, F3 occupation wage trends, and F4 plain-language results are verified. E5's block-weighted clustering is execution-verified against the project data. Follow-up code for E3 within-year seasonal anomalies and E4 H5 salary eligibility sensitivities has been added; project-data execution is pending. F2 shows that the H1 range result is sensitive to omitting COVID months, with all below-range months occurring after the January 2025 census-base change.

Tag legend used throughout:
- **[VERIFIED]** read directly from a source page or from your sample records.
- **[ASSUMPTION]** a modelling or design choice we make and must state in the report.
- **[TO VERIFY]** I have not confirmed this. Check it in code or on the source page before relying on it.

---

## 1. Project snapshot

### 1.1 The question and our stance

We are **testing a claim, not defending it**. The claim: *"AI is replacing Malaysian talent and cutting salaries."*

The claim is split into five sub-claims (section 3). For each one we write down, **before looking at any chart**, what would support it and what would refute it. The dashboard ends with a scorecard (supported / not supported / inconclusive) for each sub-claim.

Hard limits we state openly in the report:
- National aggregate tables cannot prove cause. COVID recovery, minimum wage changes, inflation and the 2025 census-base break all affect the series.
- Evidence that employment *kept following its pre-AI trend* is real evidence against the claim. Evidence that it *departed* is only consistent with the claim.
- JobStreet starts in March 2023, after the AI era began, so it cannot show job losses or pay cuts. It can only show demand for AI skills and how AI-related postings pay.

### 1.2 Who does what

| Person | Responsibilities |
|---|---|
| **Partner** | Stakeholder and business questions, attribute table, data quality report, Looker Studio dashboard, slides |
| **You** | Notebook cleaning, DOSM join, PCA, charts, model |

Dependencies between you: the partner's data quality report needs counts your notebook produces (section 12), and the dashboard needs the export files you produce (section 12).

### 1.3 Datasets

| Dataset | Grain | Period | Rows | Role |
|---|---|---|---|---|
| `lfs_month` | national, monthly | Jan 2010 - Sep 2026 | 201 | Employment, unemployment, participation (monthly backbone) |
| `lfs_month_status` | national, monthly, two rows per month (persons and share) | Jan 2016 - Sep 2026 | 258 (129 months) | Employment mix: employers, employees, own-account, unpaid family |
| `wages_occupation` | annual, by sex and MASCO occupation group | 2010 - 2025 | 480 | Wages and headcount by occupation |
| `wages_skill` | annual, by sex and skill category | 2010 - 2025 | 192 | Roll-up of occupation |
| `wages_sector` | annual, by sex and sector | 2010 - 2025 | 288 | Roll-up of industry |
| `wages_industry` | annual, by sex and MSIC section | 2010 - 2025 | 960 | Wages and headcount by industry |
| JobStreet postings | one row per posting | 23 Mar 2023 - 19 Jun 2024 (from your test run) | 59,306 | Supporting evidence: pre-processing showcase, AI-demand signal, asking salaries |

Sources and licences:
- OpenDOSM tables: Department of Statistics Malaysia, CC BY 4.0 **[VERIFIED]**.
- JobStreet: `azrai99/job-dataset` on Hugging Face. **[VERIFIED]** The page header says Apache-2.0 while the dataset card says CC BY 4.0. Cite the card and mention the discrepancy in the data card section of the report.

Column definitions **[VERIFIED]** from the OpenDOSM pages:

- `lfs_month`: `date` (YYYY-MM-01), `lf` (labour force, '000), `lf_employed`, `lf_unemployed`, `lf_outside` (persons outside the labour force), all '000; `u_rate` (unemployed / labour force), `p_rate` (labour force / working-age 15-64 population), `ep_ratio` (employed / working-age 15-64 population).
- `lfs_month_status`: `variable` ("persons" in '000 or "share" of employed), `date`, `employed`, `employed_employer`, `employed_employee`, `employed_own_account`, `employed_unpaid_family`.
- Wage tables: `date` (YYYY-01-01, annual), `sex` (both / male / female), one category column (`occupation`, `skill`, `sector`, or `section`), `recipients` ('000), `wages_median` (RM per month), `wages_mean` (RM per month).

Wage survey coverage **[VERIFIED]**: employees who are Malaysian citizens, aged 15-64. Employers, own-account workers, unpaid family workers, domestic workers and casual workers are excluded. Wages exclude bonuses, gratuities, family allowances and employer social security payments.

Category structure **[VERIFIED]**:
- Skill is a roll-up of occupation: skilled = MASCO groups 1-3, semi-skilled = groups 4-8, low-skilled = group 9.
- Sector is a roll-up of industry: agriculture, mining, manufacturing, construction, services (MSIC sections D, E, G-U).
- There is no occupation-by-industry cross-table, so the four wage tables are parallel views of the same workers, not independent data.

---

## 2. Decisions log

### 2.1 Decided

| # | Decision | Notes |
|---|---|---|
| D1 | The question is framed as a claim to be tested, with sub-claims and pre-set support/refute rules | Section 3 |
| D2 | OpenDOSM tables are the analytical core. JobStreet is cleaned first and joined back later as supporting evidence | In the submitted records JobStreet is still listed as primary. Keep the lecturer informed of the role split |
| D3 | The monthly outcome comes from `lfs_month`. Annual wages are carried across the 12 months of a year as context, flagged as carried forward | Never forward-fill 2026 |
| D4 | Task 4 is a counterfactual employment projection: train on data up to late 2022, project forward, compare with actuals | Section 10 |
| D5 | The wage tables are combined in a **stacked long** table with a `dimension` column | Section 6.5 |
| D6 | Unemployment rate is one panel among several, not the focus | |
| D7 | Treat JobStreet as a Malaysia-market dataset; salary currency and company suffix alone do not establish where the advertised job is located | Keep conflicting signals as flags; exclude only postings confirmed to target work outside Malaysia. Non-MYR salaries are not compared as MYR unless reliably converted |
| D8 | Use a broad, task-exposure proxy for occupation groups, plus a narrower sensitivity split | For this split, AI means generative-AI task exposure, not every AI or automation technology. Main exposed proxy: managers, professionals, technicians, clerical support, service and sales, and elementary occupations. Comparator: agriculture, craft and related trades, and plant/machine operators. Narrow sensitivity: professionals, technicians, and clerical support versus the other groups. Neither group is labelled immune to AI |
| D9 | Use a minimum of 200 postings per Malaysia-local month when interpreting monthly JobStreet AI-share comparisons | Retain and report all postings and monthly counts; flag lower-volume months rather than deleting them. A1's UTC counts are preliminary; recalculate after A3 converts timestamps. Flag partial months separately (A3) |
| D10 | For exact title/company/description/location reposts under different IDs, retain the earliest listing within each advertised location | The base title/company/description key spans multiple locations often enough to risk collapsing separate vacancies; earliest valid `listingDate` measures first-seen demand within location. When dates tie or are unparseable, stable source order determines the retained row |
| D11 | Treat nonblank salary strings without explicit currency markers as MYR for the primary salary analysis | Preserve observed currency as `unspecified`, flag the MYR assumption, keep missing salaries missing, and compare the salary results with an explicit-MYR-only sensitivity at A6 after pay-period normalization |

### 2.2 Remaining decisions (defaults accepted)

The defaults below are accepted. Set data-dependent thresholds at the stated profiling or modelling stage.

| # | Question | Accepted default | Resolve by |
|---|---|---|---|
| O4 | Cut date for the "AI era" | 30 Nov 2022 (public release of ChatGPT), so the test period starts Dec 2022 | Before modelling |
| O5 | How COVID months are handled in the training window | Keep and flag; run the model with and without as a sensitivity check | At modelling |
| O6 | Real vs nominal wages (needs a CPI table) | Nominal first. Real wages only if CPI is found and verified **[TO VERIFY]** | After the DOSM load |
| O7 | Dimension used for the main wage analysis | Industry (960 rows, linkable to JobStreet categories) plus occupation | After the JobStreet crosswalk draft |

---

## 3. Hypotheses to register BEFORE looking at charts

Create a notebook cell near the top titled "Pre-registered hypotheses", and keep a copy in the report appendix. Fill the support/refute criteria **before** plotting.

| ID | Sub-claim | Data | Counts as support | Counts as refutation |
|---|---|---|---|---|
| H1 | Fewer people are employed than the pre-AI trend implies | `lf_employed` (2010+), `employed_employee` (2016+) | Actual falls below the projection range after Dec 2022 | Actual stays inside the range or above |
| H2 | Exposed occupations shrink more than others | `recipients` by occupation and industry (annual) | Headcount falls in exposed groups while others hold or grow | No difference, or exposed groups grow as fast |
| H3 | Pay is cut in exposed groups | `wages_median`, `wages_mean` by occupation and industry; CPI if available | Real wages fall in exposed groups relative to the rest | Wages rise, or rise at a similar pace to other groups |
| H4 | Unemployment is rising | `u_rate`, optionally the youth series | A persistent post-2022 rise beyond the earlier pattern | Flat or falling |
| H5 | AI-skill demand is growing and pays differently | JobStreet AI flags, monthly counts, salary | Rising AI share of postings, and a pay gap within the same category | Flat share, or no pay gap |

For H2 and H3, use the primary and narrow occupation splits in D8. These are broad-group proxies, not measurements of each worker's task exposure; report the sensitivity result and avoid interpreting "lower exposure" as "unaffected."

Rules we commit to:
1. Write the criteria in plain words before plotting.
2. Report results for every hypothesis, including the ones that go against our expectations.
3. Run each key comparison with at least one alternative setting (alternative exposure split, with and without COVID) and report whether the verdict changes.
4. Verdict scale: Supported / Not supported / Inconclusive. "Inconclusive" is a valid answer.

---

## 4. Rubric map (what earns marks and where it lives)

| Rubric item | Marks | Where it lives in this plan | Evidence to show |
|---|---|---|---|
| 1 Problem and data understanding | 10 | Partner (questions, attribute table, quality report); your count outputs | Stakeholder, 3-5 questions, attribute table with % missing, quality problems with counts |
| 2.1 Cleaning and filling | 10 | Phases A and B | Before/after counts for each problem, method justified per attribute |
| 2.2 Transformation | 5 | Phases A, B, C | Types, derived attributes, encoding, scaling, binning |
| 2.3 Filtering | 7 | Phases A, B, D | Row and attribute rules, removal table |
| 2.4 PCA | 10 | Phase D | Scree, cumulative variance, chosen k, loadings in plain words, honest conclusion |
| 3 Descriptive analytics | 15 | Phase E | Uni-, bi- and multivariate, trends, each question answered with a number and a chart |
| 4 Modelling | 12 | Phase F | Baseline vs model, MAE/MAPE, range, one limitation |
| 5 Dashboard and story | 18 | Partner, with your exports | Headline, KPIs, 4+ charts, filter, predictive panel, action |
| 6 Report and reproducibility | 7 | Whole notebook | Runs top to bottom without errors |
| 7 Demonstration | 6 | Both | Both present, run live, within 10 minutes |
| Bonus | +3 / +2 | Phase C (integration), optional k-means | Documented integration problems; clustering |

Bonus note: DOSM-to-DOSM joins may not read as "two sources". The genuine cross-source integration is JobStreet to DOSM, so the crosswalk, key mismatches and unmatched rows must be documented thoroughly (Phase G).

---

## 5. Notebook architecture (VS Code Jupyter; Colab optional)

### 5.1 Section layout (one heading per rubric item)

0. Setup and configuration
1. Hypotheses (pre-registered)
2. Load raw data
3. Task 1 support: profiling and data quality counts
4. Task 2.1 Cleaning, JobStreet (Phase A)
5. Task 2.1 Cleaning, DOSM, plus reconciliation (Phase B)
6. Task 2.2 Transformation
7. Task 2.3 Filtering (with removal table)
8. Integration (Phase C)
9. Task 2.4 PCA (Phase D)
10. Task 3 Descriptive analytics (Phase E)
11. Task 4 Model (Phase F)
12. JobStreet supporting integration (Phase G)
13. Exports for the dashboard
14. Pre-processing summary table (raw -> cleaned -> transformed -> filtered -> reduced)

### 5.2 Conventions

- **Run top to bottom.** A marker is deducted if the notebook fails. Test with "Restart session and run all" before every milestone.
- **No manual uploads.** Load all data by URL in the first cells. Pin library versions in a requirements cell.
- **Keep an untouched raw copy** of each dataset in memory, and never edit it in place.
- **Pipeline log table.** After every cleaning step, append a row: step name, rows before, rows after, rows removed, columns before, columns after, reason. This becomes the removal table (2.3) and the summary table (2.5), and gives you the before/after evidence for 2.1.
- **Random seeds** set once in the setup cell.
- **Configuration cell** holds every threshold (missing-value limit, variance threshold, correlation limit, outlier multiplier, AI-era cut date, tolerance for reconciliation) so they are visible and changeable in one place.
- **Markdown cell after every step** with a one or two sentence justification (the brief requires each step to be justified).
- **Save intermediate outputs** to Drive in clearly named files, but never depend on them to run the notebook from scratch.
- **Memory.** The JobStreet file is about 123 MB with a long text column. Check RAM use after loading, and drop the description text once features are derived.
- **AI-use log.** Keep a running list of where AI tools helped (what, why, how you verified). The brief requires this declaration in the report appendix.

---

## 6. PHASE A: JobStreet pre-processing

**Output of Phase A:** a clean postings table plus a monthly summary table keyed for the later join (A13).

### A0. Load and freeze
- Load the CSV directly from the Hugging Face path. Save a raw copy.
- Record shape, column dtypes and memory use. Expected: 59,306 rows, 11 columns **[VERIFIED]**: `job_id, job_title, company, descriptions, location, category, subcategory, role, type, salary, listingDate`.

### A1. Profile (feeds the partner's quality report)
Produce and save these tables:
- Nulls and percent missing per column.
- Distinct counts: location (204 expected), category (30), subcategory (305), type (4) **[VERIFIED from the dataset page]**.
- Postings per month in the raw `listingDate`. **[ASSUMPTION to test]** Postings are probably concentrated in recent months with a thin 2023 tail, since live ads expire. Count it.
- Salary **pattern census**: replace every digit with a placeholder and count the resulting shapes. This reveals every format before any parser is written.
- Count of "$" salaries, "RM" salaries, "MYR" salaries, other currencies, and null salaries.
- Count of postings whose company name contains a Singapore-style suffix ("Pte Ltd") versus Malaysian suffixes ("Sdn Bhd", "Bhd").
- Count of descriptions containing email-like or phone-like text (privacy check).
- Duplicate counts (see A2).

Use A1's raw UTC counts to check posting volume and location/currency/company signals. Apply D9 after A3 converts timestamps to Malaysia time; flag months with fewer than 200 postings for monthly AI-share interpretation without removing their postings.

### A2. Duplicates
1. **Exact duplicate rows:** count and drop.
2. **Same `job_id` repeated:** count. Keep one copy (rule: the latest `listingDate`).
3. **Near-duplicates under different IDs:** same title, company, description, and advertised location (reposts). First count how often the title/company/description-only groups span multiple locations; then retain the earliest valid listing within each full-key group to measure first-seen demand (D10). For ties or unparseable dates, stable source order decides.
4. Check `job_id` for nulls and for leading-zero or type issues (read as string).

Do not treat missing or blank IDs or repost-key fields (including location) as evidence that two postings are duplicates. Log counts at each sub-step and preserve the untouched raw table.

**A2 location-aware result [VERIFIED]:** after exact-row and repeated-ID checks (0 rows removed by either), the title/company/description-only key formed 2,880 repost groups. Of those, 344 groups (11.9%), containing 862 rows, spanned multiple locations. Including exact advertised location in the key reduces near-duplicate removals from 3,438 to 3,010, preserving 428 additional postings. The location-aware key yields 2,607 groups with multiple IDs (5,617 rows in those groups); 56,296 rows remain after A2.

### A3. Timestamps and timezone
- `listingDate` has a "Z" suffix, so it is UTC **[VERIFIED from your sample]**. Parse it as UTC, then convert to Malaysia time (UTC+8, no daylight saving).
- Derive `listing_date_my`, `year`, `month`, `month_start` (first day of month, matching how DOSM stores monthly dates), and Monday-based `week_start`.
- **Why it matters:** a posting at 17:00 UTC on the 31st becomes the 1st of the next month in Malaysia and moves between monthly counts. Report how many postings change month because of the conversion.
- Check unparseable dates and dates outside the stated 23 Mar 2023 - 19 Jun 2024 range.
- Mark the first and last months as partial (23 Mar 2023 start, 19 Jun 2024 end) and flag them.

### A4. Posting location and salary currency (before touching salary)
The dataset is intended for Malaysian job postings, and the sampled records have Malaysian `location` values **[USER-REPORTED; verify the full column in A1/A11]**. A Singapore company suffix or non-RM salary can still appear on a Malaysia-located posting, so neither signal alone establishes where the advertised job is located.
- Build separate fields for the advertised work location and salary currency. Use location/place-name evidence for posting scope; use currency symbols/codes only to identify the denomination.
- Flag and count conflicts (for example, Malaysian location with a Singapore company suffix or SGD/USD salary). Do not recast these as non-Malaysian postings solely because of the employer suffix or currency.
- Exclude a posting from Malaysia-scope analyses only when its advertised work location is confirmed to be outside Malaysia. Keep non-MYR postings in non-salary analyses; exclude them from MYR salary comparisons unless a documented, date-appropriate conversion is verified.
- Never convert "$" to RM blindly; first determine whether it means SGD, USD, or another currency.

**A4 run result [VERIFIED]:** the post-A2 table retained all 56,296 postings. Its 204 distinct nonblank location values produced no recognized foreign-place matches; 56,109 were classified as within Malaysia scope and 187 `Others` values as unknown, with both groups retained. The corrected currency classifier recognizes codes adjacent to digits (for example, `RM84k` and `THB1000`) and classifies the Thai-baht symbol as THB. Observed currency counts were 24,554 MYR, 7 THB, 2 SGD, 399 ambiguous bare-dollar, and 31,334 unspecified. Of the unspecified records, 31,242 had missing/blank salary values and remain missing; 92 had nonblank unmarked salary text and are flagged as `MYR_assumed` under D11. A4 did not convert currencies; conversion is handled in A5.5. The Singapore-style `Pte Ltd` suffix appeared on 1,039 postings, including 1,037 with a recognized Malaysian location, and was not used to exclude rows. A4 primary MYR-comparison eligibility is 24,646; explicit-MYR-only sensitivity is 24,554. The 7 THB postings are retained and converted in A5.5.

### A5. Salary parsing
Work from the pattern census in A1, not from guesses.
1. Normalise the text: strip spaces, unify dashes (the sample uses an en dash), remove thousands separators.
2. Reuse A4's observed `salary_currency` and analysis-currency fields. Extract `salary_min`, `salary_max`, and `salary_period` (month / year / day / hour / week, whichever exist); do not convert currency or pay period here.
3. Single-value postings: `min = max`. "Up to X" is max-only; "From X" is min-only. Keep and flag these one-sided bounds.
4. Validate positive values and `min <= max`. Keep invalid records flagged; count nonblank unparseable strings separately instead of silently turning them into nulls.
5. Compute `salary_mid = (min + max) / 2` only when both bounds are present and valid; one-sided records have no midpoint.
6. Preserve the exact original salary string in an audit column.

**A5 run result [VERIFIED]:** all 56,296 rows were retained and the raw table remained unchanged. The original salary string is preserved and normalized text is stored separately. Of the postings, 31,242 have missing/blank salaries, 24,983 parsed (24,606 ranges, 371 single values, and 6 max-only; no observed `From`-only records), 71 nonblank strings across 30 distinct values are unparseable, and none have invalid numeric bounds. The parsed set includes month, year, and hour periods; 743 parsed postings have no explicit period and remain unnormalized. Numeric values in 10 qualifier suffixes were counted separately rather than treated as salary bounds. A4 currency classifications and D11 assumption flags were preserved.

### A5.5. Currency normalization to MYR
- Use BNM's [monthly exchange-rates dataset](https://data.bnm.gov.my/data-catalogue/exchangerates) through the [data.gov.my CSV mirror](https://storage.data.gov.my/finsector/exr/monthly.csv), selecting `indicator = avg`. The BNM download returned HTTP 403 from the notebook kernel, so use the BNM-sourced mirror. It reports MYR per unit of foreign currency; multiply foreign-currency salary bounds by the matching rate.
- Match the rate month to A3's `month_start` Malaysia-local calendar month. Do not substitute a neighboring month's rate if a month or rate is missing.
- Explicit MYR and D11-assumed MYR use an identity rate of 1. Convert other currencies only when A4 identified an unambiguous currency code and BNM provides that month's rate.
- Leave bare `$`/`¥` and other ambiguous denominations unconverted. Preserve original amounts and currencies; create separate MYR amount columns and record the rate month, rate, source, and conversion status.
- Keep A4's pre-conversion eligibility and explicit-MYR-only sensitivity fields intact. A5.5 adds an after-FX primary eligibility field for A6.

**A5.5 run result [VERIFIED]:** the BNM-sourced mirror provided 359 monthly observations (1997-01 through 2026-11) across 27 currency columns. All 56,296 postings were retained, the raw table was unchanged, and the working table grew from 42 to 51 columns. No posting lacked a usable month/rate, and no currency was unsupported. The FX status profile contains 24,554 explicit-MYR, 92 D11-assumed-MYR, 9 converted-foreign (7 THB and 2 SGD), 399 ambiguous-currency (left unconverted), and 31,242 missing-salary postings. The two SGD conversions used the Malaysia-local posting month: SGD 2,500–3,100 at 3.5126 in April 2024 became RM 8,781.50–10,889.06 (midpoint RM 9,835.28); SGD 5,700 at 3.4919 in May 2024 became RM 19,903.83. The seven THB postings were converted with their corresponding Malaysia-local monthly rates. After-FX MYR eligibility is 24,655, versus 24,554 for the preserved explicit-MYR-only sensitivity. These are currency-eligibility counts; pay-period normalization remains for A6.

### A6. Pay period to monthly
- Convert A5.5 MYR bounds to monthly values: month x 1; year / 12; week x 52 / 12; day x 22 workdays; hour x 8 hours/day x 22 workdays **[ASSUMPTION]**. The 8-hour, 5-day schedule (176 hours/month) is a standardized analysis convention, not a claim about each contract. For context, the Ministry of Human Resources describes the 45-hour normal workweek limit [here](https://jpp.mohr.gov.my/wp-content/uploads/2024/10/PELAKSANAAN-WAKTU-KERJA-45-JAM-SEMINGGU-DALAM-ASPEK-KEHARMONIAN-PERUSAHAAN.pdf).
- Preserve `salary_period_original` and add a flag for assumed periods. **[USER DECISION]** Treat parsed salaries with no explicit period as monthly in the primary analysis; compare against a sensitivity excluding these postings.
- The A5 profile contains only 35 hourly and 0 daily parsed postings. Keep their normalized values for audit, but exclude them from the primary comparison as rare periods; include them in sensitivities using both 22 and 20 workdays per month.
- Limit salary comparison eligibility to rows with a valid monthly midpoint and eligible MYR currency; preserve the explicit-MYR-only sensitivity.

**A6 run result [VERIFIED]:** all 56,296 rows were retained, the raw table was unchanged, and the working table grew from 51 to 64 columns. A6 flagged all 743 parsed postings with no explicit period as assumed-monthly. The period profile contains 24,085 monthly, 119 yearly, and 36 hourly parsed postings; no daily or weekly postings were observed. The primary comparison has 24,543 eligible monthly midpoints with a median of RM 3,750; excluding assumed-period postings leaves 23,808 with the same median. The explicit-MYR-only sensitivity has 24,513 eligible midpoints, also with a median of RM 3,750. Including the 36 hourly postings in the sensitivity gives 24,579 eligible midpoints under both 22-day and 20-day assumptions, with the median unchanged at RM 3,750.

### A7. Salary outliers and plausibility
- Compute the 1.5 x IQR rule on **log monthly salary**, by country/currency group.
- Review the extremes by hand. Decide error (fix or remove) versus real high pay (keep) and write the reason (a yearly figure mislabelled as monthly is an error; a senior executive role may be real).
- Plausibility floor: compare with RM 1,500/month under the [Minimum Wages Order 2022](https://jtksm.gov.my/ms/borang/perintah-gaji-minimum-2022-pu-1402022) and its [2022 amendment](https://gajiminimum.mohr.gov.my/wp-content/uploads/PUA400.pdf). The Order applied to employers with five or more employees (and specified professional activity) from 1 May 2022; the amendment deferred the date for other employers with fewer than five employees to 1 July 2023. Since employer size and statutory coverage are absent, below-benchmark flags are review signals, not legal findings.
- Salary missingness: do **not** impute. Non-disclosure is informative. Analyse disclosed salaries only and state the selection bias in the limitations.

**A7 run result [VERIFIED]:** the primary Malaysia/MYR group contains 24,543 positive monthly midpoints. The 1.5 x IQR fences on natural-log salaries correspond to RM 1,394.27–RM 10,758.29/month; 773 low and 871 high postings were flagged (1,644 total). The median remains RM 3,750 with or without flagged records. Against the RM 1,500 benchmark, 784 midpoints and 716 upper bounds are below the benchmark; all 24,543 eligible postings are dated on or after 1 July 2023. The dataset does not identify employer size or all statutory coverage, so these are not findings of noncompliance. Manual review surfaced implausibly low strings (for example, RM 1/month and MYR 1–2) and high values, including some executive postings and some salaries with no explicit period. Since the strings do not establish intended units or whether a value is erroneous, all postings and original amounts remain unchanged; flags are review-only. Seven Thai-baht postings were classified and converted using the monthly BNM rates. No positive midpoint was non-positive or excluded from the log calculation.

### A8. Text and categorical cleaning
- Preserve `jobstreet_raw`. In the working table, trim and collapse whitespace in `role`, `type`, `category`, and `subcategory`; normalize `role` to lowercase. For the other labels, reconcile only case/whitespace variants using the most frequent observed spelling. Do not invent semantic label mappings.
- Count null and blank values. Audit subcategories that occur under multiple categories and report them for review; do not automatically reassign shared labels such as `Other` or `Management`.
- Strip HTML and collapse whitespace in `job_title` and `descriptions`; decode HTML entities and ignore script/style content. Preserve nulls and do not remove postings.
- Review the 20 longest cleaned titles for promotional or other noise. Mask email- and phone-like strings in the displayed title sample; review flags do not trigger automatic deletion.
- Log the step and assert that row count, row order, identifiers, and the untouched raw table are unchanged.

**A8 run result [VERIFIED]:** all 56,296 post-A2 postings remained, with the working table at 73 columns and no rows removed. The raw table was unchanged. Lowercasing changed 5,077 `role` values; its 1,838 nulls were preserved, while `type`, `category`, and `subcategory` had no case/whitespace variants to reconcile. The taxonomy audit found 14 subcategory labels shared across multiple categories (including broad labels such as `Other` and `Management`); source assignments were preserved rather than guessed. HTML tags were present in 3 titles and 61 descriptions; cleaning changed 444 titles and 56,174 descriptions, with no new blank or null text. The 20 longest cleaned titles were displayed for manual review (p95 length 58 characters, maximum 80); no semantic title edits or row removals were made automatically.

### A9. Privacy scrub
- The brief bans personal identifiers. Remove email-like and phone-like strings from `job_title` and `descriptions`, preserving clearly formatted dates and salary amounts that match the same numeric heuristic.
- Redact personal names following explicit recruiter/contact/sign-off labels. Keep company names and report redaction counts only; do not display matched identifiers. This conservative pattern is not a general named-entity recognizer, so manually review the count and any remaining contact-like signals.
- Preserve `jobstreet_raw` for local audit, but do not upload raw or unsanitized text to public dashboards. Keep the scrubbed working text for later text analysis.

**A9 run result [VERIFIED]:** all 56,296 postings were retained, no columns were added or removed, and the raw table was unchanged. No email-like strings were found in titles or descriptions. The phone heuristic redacted 4 title and 1,993 description candidates; it preserved 1 title and 59 description date-like values plus 36 description salary-like values, which account for all 96 residual phone-pattern matches. Explicit recruiter/contact/sign-off name patterns produced 18 title and 472 description candidates; 10 and 436 respectively were redacted, while generic/non-person labels were preserved. No matched text was displayed, and no nulls or rows were introduced or removed.

### A10. AI flags (feature derivation)
Create two separate flags so the analysis can distinguish "AI is the job" from "AI is a tool mentioned":
- `ai_title`: the job title signals an AI-focused role.
- `ai_mention`: the description mentions AI-related terms.
- Add `ai_mention_count` for the number of distinct strict terms in a description. Keep broad terms in separate title/description flags and never include them in the strict flags.

Keyword approach:
- Use **word-boundary** matching so "AI" does not match inside other words or company names (for example insurers with "AI" in their name).
- Standalone "AI" matched **case-sensitively** as an uppercase token only.
- Candidate terms **[ASSUMPTION; refine after reading matches]**: artificial intelligence, machine learning, deep learning, generative AI, GenAI, LLM, large language model, ChatGPT, NLP, natural language processing, computer vision, neural network, prompt engineering.
- Remove exact company-name matches from temporary description matching text before applying strict or broad terms; do not modify the cleaned working text. Match titles directly because they are the role signal.
- Ambiguous terms (for example "copilot", "automation") go in a separate "broad" tier, reported separately, never mixed into the strict flag.
- **Validate:** manually read a deterministic sample of up to 100 `ai_mention`-matched and 100 unmatched postings. The notebook creates a blinded local `a10_manual_validation_review.csv` with shuffled opaque IDs, titles, descriptions, and a blank `manual_ai_relevant` column; it does not display review text in notebook output. Review the description (title is context only), label `TRUE` for a clear, job-related AI/ML concept and `FALSE` for incidental acronyms or broad automation without explicit AI context, then rerun the review cell. The cell validates the saved sample text and IDs, imports only `TRUE`/`FALSE`/blank labels, and reports precision plus the population-weighted rough miss rate when all labels are complete.
- Optional: `ai_mention_count` (number of distinct AI terms matched).

**A10 integration result [AI-ASSISTED REVIEW; INDEPENDENT MANUAL VALIDATION PENDING]:** executing the complete notebook pipeline on the source data retained 56,296 post-A2 rows and added all five AI flag/count columns without removing rows. Strict flags matched 88 titles (0.16%) and 979 descriptions (1.74%), with 83 postings matching both. Broad-term flags matched 191 titles and 2,205 descriptions. Exact company-name matches were removed from temporary description matching text for 5,015 rows; cleaned working text was unchanged. The deterministic review sample contains 100 strict matches and 100 non-matches. An AI-assisted first pass labeled 96/200 postings as relevant; using the deterministic shuffled sample mapping gives 95 true positives, 5 false positives, 1 false negative, and 99 true negatives (95.00% estimated precision, 1.00% rough unflagged relevance, 37.30% population-weighted rough miss rate). These estimates are exploratory AI judgments, not independent human annotations, and do not satisfy the planned manual validation. The local CSV retains the labels; the remote `/content` copy remains separate from the repository file.

### A11. Location roll-up
- Priority is low for the claim test, since the chosen DOSM tables have no state dimension. Do it for descriptive charts and the dashboard filter.
- Build an **exact hand-made lookup** for the 204 observed raw `location` values, producing `location_state`, `location_level` (state / district / neighbourhood), and `location_rollup_status`. Do not guess from free text at run time; neighbourhood also represents named urban/locality labels below state level.
- Keep ambiguous labels (`Ampang`, `Cheras`, `Malaysia`, and `Others`) without a state assignment. Add a value to the non-Malaysian list only when the advertised location is confirmed outside Malaysia; a new unreviewed label is `unmapped`.
- Count distinct raw labels and postings by `mapped`, `ambiguous`, `non_malaysian`, and `unmapped` status. This roll-up is descriptive only: retain every row and do not alter A4's Malaysia-scope decisions based on the roll-up or salary currency.

**A11 source-data result [VERIFIED]:** after A2, all 56,296 postings were retained. The exact lookup covers all 204 distinct observed labels: 200 map to a Malaysian state (55,742 postings) and 4 remain ambiguous (554 postings: Cheras 293, Others 187, Ampang 43, Malaysia 31). No confirmed non-Malaysian or unmapped values were observed. A11 added three roll-up columns and the `A11 exact advertised-location state roll-up` pipeline-log entry; no A4 scope decisions were changed.

### A12. Row and attribute filtering for JobStreet
Create a separate `jobstreet_analysis` copy; retain the complete, privacy-scrubbed `jobstreet_working` for audit. Row rules (each with a count in the removal table):
- Include upstream A2 duplicate removals in the removal table; A2 remains the only deduplication pass.
- Exclude only postings confirmed outside Malaysia by A4/D7. A non-MYR salary by itself is not a row-removal rule; it is excluded only from MYR salary comparisons unless reliably converted.
- Treat an unparseable Malaysia-local posting date as unusable. Retain parseable dates even if A3 marks them outside the expected source interval, so they can be reviewed separately.
- For H5 monthly AI-share interpretation, flag months below D9's 200-posting threshold; retain their otherwise eligible postings and report their counts.
- Invalid and unparseable salaries are **not** row-removal rules. Their normalized numeric salary fields remain missing and their parse status/invalid flag stays available, so non-salary analyses keep those rows.

Attribute rules:
- Drop `job_id`, raw listing text, and unneeded free text (title, company, description, salary text, and raw location) from `jobstreet_analysis` after deriving features; keep them only in `jobstreet_working`.
- **[ASSUMPTION]** Remove optional attributes with more than 80% missingness and optional constant attributes (numeric variance <= 0). Protect the core time fields (including A3's source-range flag), category, A4 location-scope status, A11 location, AI, and primary monthly-salary fields even if a threshold would otherwise remove them. The 80% limit keeps the salary features (about 55% missing) available.
- **[ASSUMPTION]** For non-boolean numeric attributes, drop the lower-priority member when absolute Pearson correlation is greater than 0.90. Keep the primary monthly salary midpoint and AI mention count first; do not use calendar keys or monthly posting counts as correlation candidates.

Record every row removal and attribute removal in separate tables with its reason and the relevant threshold/statistic. A12 does not mutate `jobstreet_working` or the untouched raw table.
Export the filtered `jobstreet_analysis` table as `jobstreet_analysis.csv` to the repository root when a project root is found. If the notebook runs outside the repository (for example, in a hosted runtime), write it to the current runtime directory and report the full path.

**A12 full-pipeline result [VERIFIED]:** all 56,296 post-A2 rows remain in `jobstreet_analysis`; no postings had a confirmed outside-Malaysia location or an unparseable date. Six low-volume months (605 postings) are flagged and retained. The analysis table has 59 attributes after filtering from 84 pre-filter attributes: 10 identifiers/free-text fields, 6 single-value fields, 1 zero-variance numeric field, and 8 lower-priority highly correlated numeric fields were removed; no optional field exceeded the 80% missingness limit. The primary monthly salary midpoint and AI mention count were retained. No invalid salary records were observed; 71 unparseable-salary and 31,242 missing-salary postings remain, with their statuses preserved.

**A12 E4-support update [CODE ADDED; RUN PENDING]:** the protected analysis columns now include A6's assumed-period-exclusion and explicit-MYR eligibility flags so the H5 salary sensitivity cell can use them. The pipeline has not been rerun to verify the retained columns.

**A12 CSV export [CODE ADDED; SYNTHETIC DESTINATION TEST PASSED]:** the Phase A12 cell writes the filtered, privacy-scrubbed `jobstreet_analysis` table to `jobstreet_analysis.csv`. It searches the current directory and its parents for the repository marker; outside the repository it writes to the runtime directory and prints the destination. Synthetic round-trip checks passed for both destinations; the full JobStreet pipeline has not been rerun for this export change.

### A13. JobStreet monthly summary (the later join table)
Build two separate supporting summaries from `jobstreet_analysis`: one row per month and a month-by-raw-JobStreet-category table. The category table preserves `category` as the future Phase G crosswalk key; do not claim a mapped industry/occupation group until that crosswalk exists.
- `month_start` (Malaysian time)
- Number of postings and `meets_minimum_for_monthly_comparisons` (at least 200 postings; do not use as a row-removal rule); retain the `is_partial_month` flag.
- `ai_title` and `ai_mention` posting counts and shares, using each summary group's total postings as the denominator.
- Median monthly salary (MYR) and eligible disclosed-salary count. Use A6's primary MYR/month eligibility and midpoint; A7 outlier flags are review signals and do not remove records from this median.
- Within each raw category/month, include salary counts and median MYR midpoints for AI-title vs non-AI-title postings and AI-mention vs non-AI-mention postings. Zero-count groups have a missing median, not a zero salary.

Shares are proportions in [0, 1]. Keep these as **separate supporting tables**. Do not left-join them onto a 2010-2026 monthly table: only about 16 months would have values and the rest would be empty. Phase G can add crosswalk outputs later using the retained raw category key.

**A13 full-pipeline result [VERIFIED]:** the overall monthly table has 16 rows from March 2023 through June 2024; the raw-category monthly table has 255 rows across 30 categories. Both summarize all 56,296 analysis postings and their monthly/category totals reconcile. Overall counts are 88 AI-title and 979 AI-mention postings, with 24,543 eligible salary midpoints (35 AI-title and 286 AI-mention). Six months are below the 200-posting threshold and two are partial; all remain flagged in the summaries. No DOSM join or category crosswalk was applied.

---

## 7. PHASE B: OpenDOSM pre-processing

### B0. Load and freeze
Load the six parquet files by URL (`storage.dosm.gov.my/labour/...`). Keep raw copies. Parse `date` columns. Record shape, dtypes, date ranges.

Expected shapes from your table: `lfs_month` 201 x 8, `lfs_month_status` 258 x 7, wages tables 480 / 192 / 288 / 960 rows x 6.

**B0 implementation log [VERIFIED]:** all six OpenDOSM tables load from their public Parquet URLs with the expected shapes: `lfs_month` 201 x 8, `lfs_month_status` 258 x 7, `wages_occupation` 480 x 6, `wages_skill` 192 x 6, `wages_sector` 288 x 6, and `wages_industry` 960 x 6. The notebook keeps untouched source DataFrames in `dosm_raw` and parses dates only in deep copies held in `dosm`; each has a `datetime64` date column. The date ranges are Jan 2010-Sep 2026 for `lfs_month`, Jan 2016-Sep 2026 for `lfs_month_status`, and 2010-2025 for all four wage tables. Shape, expected-shape match, date range, and per-column dtype reports are displayed by the executed B0 cell. **The complete B0-B7 sequence and its saved cell outputs are verified under the Phase A pins: pandas 2.2.3 and PyArrow 26.0.1.**

### B1. Profile
- Nulls per column; duplicate (date, category, sex) keys; date gaps in the monthly series (are all 201 months present?).
- Category values per wage table (occupation 9 groups plus overall; skill 3 plus overall; sector 5 plus overall; industry sections plus overall) **[TO VERIFY exact counts]**.
- Value ranges and any zeros or suppressed cells.

**B1 implementation log [VERIFIED]:** all 39 columns across the six tables have zero nulls, and no duplicate business keys were found (monthly LFS by `date`, status by `date` + `variable`, wages by `date` + `sex` + category). The 201-month `lfs_month` series and the 129-month status series are complete with no date gaps. Wage category counts are 10 occupations, 4 skills, 6 sectors, and 20 industry-section values; the exact values are displayed in the notebook. The numeric profile reports ranges and finds no zero or non-numeric measurement cells, so no suppression marker was observed.

### B2. Structural traps and how to handle each
| Trap | Handling |
|---|---|
| `lfs_month_status` has two rows per month (`persons` and `share`) | Separate into two tables or pivot wide with clear prefixes; never join before separating |
| Annual wage dates use YYYY-01-01 and the monthly dates use first-of-month | Create a `year` key and join on year, not on `date` |
| Joining four wage tables on date gives a cartesian product | Stack them in long format (B5) |
| Wages `overall` rows and `both` rows are totals | Keep for checksums; filter out for mining (B7) |
| 2025 census-base break in LFS **[VERIFIED]** | Add `census_base` flag (2010 base before 2025, 2020 base from 2025) |
| Status table starts in 2016 | Structural missingness for 2010-2015: do not impute |
| Wages stop at 2025, LFS runs to Sep 2026 | 2026 wage fields stay empty and flagged; do not forward-fill |

**B2 implementation log [VERIFIED]:** the status table is split into separate `persons` and `shares` tables (129 rows each, Jan 2016-Sep 2026); no pre-2016 rows are padded or imputed. Integer `year` keys are added to the monthly and annual working copies, while the annual tables retain their original Jan 1 `date` values. The four wage dimensions remain separate and keep their `overall` and `both` total rows for B3 checks and B7 filtering. The LFS base flag marks 180 months through Dec 2024 as `2010_base` and 21 months from Jan 2025 as `2020_base`. Wage availability is true through 2025 and false for the nine 2026 months; no wage values are joined or forward-filled.

### B3. Reconciliation checks (a report table: check, expected relation, tolerance, result)
Rounding tolerance **[VERIFIED caveat from DOSM]**: one-decimal rounding, so allow about 0.05 per rounded component.

LFS identities (all hold in your Jan 2024 sample **[VERIFIED by hand]**):
1. `lf` = `lf_employed` + `lf_unemployed`
2. `u_rate` = `lf_unemployed` / `lf` (x 100)
3. `p_rate` = `lf` / (`lf` + `lf_outside`) (x 100)
4. `ep_ratio` = `lf_employed` / (`lf` + `lf_outside`) (x 100)
5. `employed` (status table) = `lf_employed` (main table)
6. employers + employees + own-account + unpaid family = `employed` (persons rows)
7. Share rows sum to about 100 and match persons / employed

Wage checks, for each year and sex:
8. Sum of category recipients = `overall` recipients, within rounding. Missing categories or suppressed cells explain real gaps.
9. Male + female = both.
10. `overall` identical in all four wage tables **[VERIFIED for 2024 in your sample]**: 10,238.4 recipients, RM 2,793 median, RM 3,652 mean.
11. Recipient-weighted average of category **means** is about the `overall` mean. **Never do this for medians**; medians cannot be combined across groups.
12. Skill roll-up: skilled = occupation groups 1-3 and so on. Sector roll-up: matches industry sections.

Cross-source coverage (not an error):
13. Wage `recipients` versus LFS `employed_employee`: January 2024 example 10,238.4k versus 12,231.9k, a gap of about 2.0 million (about 16%). **Expected**, because the wage tables cover citizens aged 15-64 only and exclude casual and domestic workers, and the two surveys have different reference periods. Compare the **annual average** of the monthly LFS figure with the annual wage figure. Keep the ratio as a derived attribute (`wage_coverage_ratio`). Do not "fix" it. Whether LFS employees are citizens only is **[TO VERIFY in the LFS technical notes]**.

**B3 implementation log [VERIFIED]:** all LFS identities and status-share checks, wage-gender and overall checks, occupation/skill roll-ups, and wage-table weighted means passed except for the explicitly listed exceptions below. The notebook leaves **22 over-tolerance comparisons** flagged for B4 classification: one status-component sum (Sep 2026, 1.1k), seven industry-category recipient sums (largest shortfall 2.8k), one industry weighted mean (RM 1.47), twelve services sector-to-industry recipient roll-ups (largest shortfall 2.7k), and one services weighted mean (RM 1.61). For additive comparisons, `reconciliation_gap` is the published total/target minus the summed components/detail (positive means the detail is short); it is a derived diagnostic, not a source category. Weighted-mean differences have no additive residual. Source values remain unchanged, the existing count-rounding and RM1 mean tolerances are retained, and services/industry views stay separate pending official coverage confirmation. The annual coverage ratio is 0.794-0.828 for 2016-2025; the January 2024 spot check is 10,238.4k wage recipients versus 12,231.9k LFS employees (ratio 0.837), an expected definition/period gap rather than a reconciliation failure.

### B4. Mismatch classification
| Type | Example | Action |
|---|---|---|
| Rounding | Sum off by up to the tolerance | Keep, document |
| Definition or coverage | Wages vs LFS | Keep both, derive coverage ratio |
| Real inconsistency | Beyond tolerance within the same definition | Investigate and flag; preserve source values unless an authoritative correction is available |
| Trend break | 2025 census base | Flag |

**B4 implementation log [VERIFIED]:** the notebook classifies all 3,355 comparisons within tolerance as rounding to keep and document, and assigns a type and action to all 22 B3 exceptions. Nine remain flagged as real inconsistencies (the Sep 2026 status total and industry-detail recipient/mean gaps); thirteen services sector-to-industry comparisons remain unresolved definition/coverage mismatches. Since official coverage is not yet confirmed, the sector and industry views are kept separate. B4 displays row-level signed differences and `reconciliation_gap` values for additive checks; weighted-mean differences have no residual. The coverage ratio is kept as an expected definition/period gap, the 2025 census-base change is flagged as a trend break, and pre-2016 status / 2026 wage gaps remain structural and unimputed. No source values were altered.

### B5. Stack the wage tables (long format)
1. In each table, rename the category column to `category` and add `dimension` (occupation / skill / sector / industry).
2. Stack the four: 480 + 192 + 288 + 960 = **1,920 rows**.
3. Standardise labels (lowercase, trim), confirm there are no key duplicates.
4. Add `year` (from `date`).
5. Add `category_level` (overall / group).
6. Add an ordinal `skill_rank` for the skill dimension (low < semi < skilled) for later encoding.

Warning to repeat in the report: the four dimensions slice the same workers. **Never add numbers across dimensions.** Analyse one dimension at a time and use the others as validation.

**B5 implementation log [VERIFIED]:** `wages_long` has 1,920 rows and 10 columns, with the expected rows per dimension (occupation 480, skill 192, sector 288, industry 960). Labels are trimmed and lowercase, `year` is derived from `date`, and there are no duplicate `(date, sex, dimension, category)` keys. Overall and both-sex rows remain present. The skill ranks are low-skilled = 1, semi-skilled = 2, skilled = 3; no cross-dimension join or sum was performed.

### B6. Outliers in DOSM data
- Apply the 1.5 x IQR rule or z-scores to wages and recipients **within each dimension and sex**, not across the pooled data.
- COVID-period (about 2020-2021) extremes in unemployment and employment are **real**: keep them, flag them, and say why.
- The 2025 break may create an artificial level change: flag, don't delete.

**B6 implementation log [VERIFIED]:** wage and recipient outlier flags use 1.5 x IQR within each dimension and sex; `overall` totals are excluded from peer bounds but remain in the data. The rule flags 188 wage rows for review, not removal. Monthly LFS values carry a Mar 2020-Dec 2021 COVID flag and a 2025 census-base flag. All 18 unemployment-count IQR outliers occur during the COVID period; employment has no IQR outliers, but its observed COVID-period range remains explicitly reported. Pandemic restrictions and resulting labour-market disruption explain why these observations are retained as real events, not treated as data errors. The full 1,920 wage rows and 201 LFS months remain unchanged.

### B7. DOSM row and attribute filtering
Rows:
- Drop `overall` rows (totals) and `sex = both` (equals male + female) from mining tables. Keep them in a separate checksum table.
- Drop duplicate keys if any.

Attributes:
- Drop near-constant columns (variance threshold), and one of each highly correlated pair (|r| > 0.9). Expect `lf`, `lf_employed`, `lf_unemployed`, `lf_outside` and the status levels to be strongly correlated.
- Record all removals in the removal table.

**B7 implementation log [VERIFIED]:** all four row-key checks found no duplicates. The wage checksum table retains 768 rows containing `overall` and/or `both` totals; the mining wage table excludes 192 overall rows and 576 remaining both-sex rows, retaining 1,152 male/female group rows. The removal table records six numeric attribute removals: monthly `p_rate`, `lf`, and `ep_ratio` (correlated with higher-priority retained features); the persons-table `employed` total (correlated with `employed_employee`); the constant `employed` share; and `wages_mean` (correlated with `wages_median` in every dimension/sex stratum). The monthly mining table retains `lf_employed`, `u_rate`, `lf_unemployed`, and `lf_outside`; persons/shares retain the four employment-status components; the wage table retains `recipients` and `wages_median`. `wages_mining` uses an explicit metadata whitelist and retains outlier flags only for those retained measures; all excluded IQR bounds/flags and eligibility metadata remain available in `wages_b6` and are logged as audit-only or redundant removals. B0-B6 source and audit tables are unchanged.

---

## 8. PHASE C: Integration

### C1. Monthly spine
Build a calendar table from Jan 2010 to Sep 2026 with `month_start`, `year`, `quarter`, `month`, `census_base`, `era`.

Era definitions **[ASSUMPTION; set exact boundaries after looking at the series]**:
- pre-COVID (up to Feb 2020)
- COVID (from about Mar 2020 to about end 2021)
- recovery (2022 up to Nov 2022)
- AI era (Dec 2022 onwards)

**C1 implementation log [VERIFIED]:** `monthly_spine` contains 201 month starts from 2010-01-01 through 2026-09-01, with no missing or duplicated month keys. Era boundaries are applied exactly as pre-COVID through 2020-02-01, COVID from 2020-03-01 through 2021-12-01, recovery from 2022-01-01 through 2022-11-01, and AI era from 2022-12-01 onward. Census-base labels follow the existing B2 rule: `2010_base` before 2025 and `2020_base` from 2025 onward. The spine is join-ready for `lfs_month` and the split status tables on `month_start`.

### C2. Build the monthly integrated table
1. Start with `lfs_month` (201 rows).
2. Left-join the status table (persons rows pivoted to wide columns, share rows separately or dropped) on `month_start`. Rows before 2016 stay empty in status columns.
3. Derive: `employee_share` = `employed_employee` / `employed`, `own_account_share`, `employer_share`, month-on-month and year-on-year changes (lagged only).
4. Attach annual wage context by `year`: overall median and mean wage, overall recipients, and a spread measure across industries or occupations. Add `wage_year` and `wage_is_carried_forward`.
5. 2026 months: wage fields remain empty and flagged.

**C2 implementation log [VERIFIED]:** `monthly_integrated` starts from the 201 `lfs_month` rows, adds C1 calendar metadata, left-joins B2 persons rows one-to-one, and attaches B5 all-sex overall industry wages plus the interquartile range of industry median wages by year. Every join preserves 201 rows: calendar metadata matches 201 months, employment-status persons match 129 (72 pre-2016 months remain missing), and annual wages match 192 (all nine 2026 months remain missing). The four employment-status shares and first/12-month differences for the core LFS measures are derived without filling lag gaps. Annual wage values are carried into 11 non-January months in each year from 2010 through 2025; 2026 has no carried values.

### C3. Integration integrity checks
- Row count unchanged after each join (no row explosion).
- Join key coverage: how many months matched, how many unmatched.
- Spot checks: choose three months and trace values back to the raw tables.
- Confirm every wage value repeated across a year is identical.

**C3 implementation log [VERIFIED]:** the C1-C3 cells were executed against the current public OpenDOSM Parquet tables. All three join steps preserved 201 rows and their matched/unmatched counts sum to 201. The raw-table traces passed for 2016-01, 2020-03, and 2025-01, including LFS, status-person counts, overall wages, and the industry median-wage IQR. All 68 year-by-wage-field constancy checks passed; 2026 wage fields remain uniformly missing.

### C4. Wage long table with LFS context
Join annual LFS context (annual averages of unemployment rate, participation, employment, employee share) onto the stacked long wage table by `year`. This table supports the cross-sectional H2 and H3 charts.

Derived columns: `share_of_recipients` (category recipients / overall recipients within dimension, year and sex), `wage_relative_to_overall`, `wage_yoy_growth`, `recipients_yoy_growth`, and `exposure_group` (the primary and sensitivity splits in D8).

**C4 implementation log [VERIFIED]:** `wages_integrated` retains all 1,920 stacked wage rows. Annual LFS context and the dimension/year/sex overall references each matched all 1,920 rows without row expansion. The overall rows have recipient share and relative median wage equal to 1; growth rates use the prior year only, with no missing-value fill. D8's primary and narrow exposure mappings cover all nine non-total occupation labels; the broad comparator, broad-exposed/narrow-comparator, and narrow-exposed groups each contain 144 rows (three categories across 16 years and three sex values). Employee-share context remains structurally missing before 2016.

### C5. Integration problems log (for the report and the bonus)
Record each problem, count, and how it was resolved: date-granularity mismatch, persons/share duplication, cartesian product risk, structural missingness before 2016, no wages for 2026, census-base break, coverage mismatch, rounding.

**C5 implementation log [VERIFIED]:** the report-ready `c5_integration_problems` table records eight issues from the current source tables: 176 monthly wage-context rows repeated from 16 annual years; 129 share rows kept out of the persons join; 129 potential extra rows (330 rather than 201) from an unsplit status join; 72 pre-2016 status gaps; nine 2026 wage gaps; 21 months on the 2020 census base; ten annual coverage comparisons with wage-recipient/LFS-employee ratios of 0.794-0.828; and 3,355 B3 comparisons within tolerance across 21 passing check groups. Each entry states its evidence and handling; missing periods and reconciliation residuals are not imputed or normalized away.

---

## 9. PHASE D: Transformation, filtering and PCA

### D1. Transformation (2.2)
- Convert types (dates, categoricals, numerics).
- Derived attributes (listed in C2, C4, A3, A5, A10).
- **Encoding:** one-hot for nominal (`dimension`, `category`, `sex`, `era`); ordinal encoding for `skill_rank`.
- **Scaling:** standardise (z-score) numerics before PCA and distance-based steps; min-max only where bounded values are needed for charts. Fit scalers on training data only if used in modelling.
- **Discretisation:** at least one attribute into bins, for example unemployment rate into low / medium / high, monthly salary into bands, wage-relative-to-overall into below / near / above.

**D1 implementation log [VERIFIED]:** dates, nominal fields, and selected numerics are converted in deep-copy analysis tables; one-hot encodings and the unemployment/wage bands are retained for analysis. The raw `d1_monthly_pca_input` contains 129 months from Jan 2016 onward and 11 monthly labour features plus date/era/base metadata. Carried-forward annual wage context is excluded from this monthly-grain PCA input, and missing values are preserved for D2. No source observations are changed or removed.

### D2. Attribute filtering recap (2.3)
Apply thresholds from the configuration cell: missing-value limit, variance threshold, |r| > 0.9. Report the removal table with the reason for each removal.

**D2 implementation log [VERIFIED]:** D2 fits missingness, variance, and correlation filtering on the 83 pre-AI months (Jan 2016-Nov 2022) before imputation, then applies the retained columns to all 129 months. Of the 11 monthly labour features, seven remain; four were removed for |r| > 0.90 (`employer_share`, `lf_employed`, `lf_unemployed`, and `own_account_share`). No candidate exceeded the missingness limit or had zero training variance. The wage mining view retains both numeric attributes and all 1,152 rows. `d2_removal_table` reports each removal and the source tables remain unchanged. If setup threshold globals are absent, D2 uses the documented defaults; validation with those globals absent completed D2 and D3 without errors.

### D3. PCA (2.4)
**Input table (recommended):** the monthly integrated table from 2016 onward (about 129 rows), numeric columns only after filtering. This matches the monthly focus. Optionally run a second PCA on the wage long table.

Steps:
1. Standardise the numerics, then fit PCA.
2. Scree plot and cumulative explained variance.
3. Choose k (for example at least 80% cumulative variance or the elbow). Justify it.
4. Read the loadings of PC1 and PC2 and say in plain words what each means.
5. Plot records on PC1 versus PC2, coloured by a categorical attribute (`era` is the natural choice; `census_base` or `year` also work). Comment on clusters and outliers (COVID months will likely stand out).
6. Conclude honestly: is PCA useful here?

**D3 implementation log [VERIFIED]:** imputation medians, z-score means/standard deviations, and PCA are fit using only the 83 Jan 2016-Nov 2022 pre-AI training months, then applied to all 129 months. The seven retained features have no missing values in this run. The first two components explain 81.526% of variance (PC1 62.842%, PC2 18.684%). PC1 loads positively on employee share, outside-labour-force count, unemployment rate, and employee count, and negatively on unpaid-family, own-account, and employer counts. PC2 loads positively on employer/own-account/employee counts and negatively on unpaid-family count; component signs are arbitrary. The era-coloured plot shows clear temporal separation, but that is descriptive, not evidence of an AI effect. The largest PC1/PC2-distance observations include Oct-Nov 2025 and Feb-Sep 2026; investigate these against the 2025 census-base change and underlying measures rather than attributing them to AI. PCA is useful for exploratory compression (7 features to 2 at the 80% target), but the original measures remain necessary for explainable analysis.

Things to expect and say plainly **[ASSUMPTION; confirm in the output]**:
- Level variables (labour force, employed, and so on) trend with population growth, so PC1 may mostly represent time/size. If so, say so.
- Because many columns are nearly duplicates (identities in B3), the dimensionality is low and PCA mainly confirms redundancy.
- What is gained: compression and a view of structure. What is lost: explainability, which is why the descriptive analysis uses the cleaned data and not the components.
- Optional (rubric): train the same model on PCA components and compare.

---

## 10. PHASE E: Descriptive analytics and charts

Use cleaned data, not PCA components.

### E1. Univariate
- Summary statistics and five-number summaries for each numeric attribute.
- Histograms and box plots, with comments on skewness (salary is usually right-skewed; use log scales where justified).
- Frequency tables for categorical attributes (era, dimension, category, JobStreet category, type).

**E1 implementation log [VERIFIED]:** the saved top-to-bottom notebook run completed all 36 code cells without a recorded error. E1 produced numeric summaries and skewness comments for 46 attributes across the cleaned monthly, wage, and JobStreet tables; 12 histogram/box-plot figures; and 77 categorical frequency rows covering era, wage dimension/category, and JobStreet category/type. Salary and wage distributions use `log1p` only when nonnegative and strongly right-skewed; monthly carried-forward annual wage context is explicitly caveated.

### E2. Bivariate and multivariate
- Cross-tabs: JobStreet category by AI flag; era by month counts.
- Group comparisons: median wage by occupation group and exposure group; recipients by industry.
- Correlation heatmap on the filtered numerics.
- Scatter plots (for example employee share versus unemployment rate, coloured by era).

**E2 implementation log [VERIFIED]:** the saved E2 cell run completed without an error. It displays separate JobStreet category cross-tabs for strict AI-title and AI-mention flags, a 201-month era-by-calendar-month count table, all-sex occupation median-wage summaries by broad and narrow exposure group, all-sex industry recipient summaries, the seven-feature Pearson heatmap, and the era-coloured employee-share/unemployment scatter plot. The text below the charts correctly limits these to descriptive associations rather than causal effects.

### E3. Trends
- Monthly lines for employment, unemployment rate, participation, employee share (2010/2016 to 2026), with shaded bands for COVID and the AI-era start, and a marker for the 2025 census-base change.
- Seasonality: monthly pattern (month-of-year box plot or heatmap).
- Annual wage lines by occupation and industry, indexed to a base year so groups are comparable, with exposed versus other groups highlighted.
- Headcount (`recipients`) indexed to a base year by occupation group.

**E3 implementation log [VERIFIED]:** the saved E3 cell run completed without an error and produced four monthly trend panels with COVID/AI-era shading and the January 2025 census-base marker, four month-of-year box plots, nominal all-sex wage indexes (2010=100) for occupation and industry categories, and indexed occupation recipients. Wage data share a latest common year of 2025; occupation line styles distinguish the broad D8 exposure groups, while industry sections are not assigned those occupation-level labels.

**E3 seasonal-anomaly supplement [CODE ADDED; RUN PENDING]:** a separate cell preserves the existing raw month-of-year plots and adds within-year demeaned month anomalies by metric, using only complete calendar years for each metric. This is descriptive demeaning, not official seasonal adjustment; its outputs have not yet been generated.

### E4. Charts mapped to hypotheses
| Hypothesis | Chart | Chart-type reasoning |
|---|---|---|
| H1 | Line: actual employment versus projection with range | Time trend with uncertainty |
| H2 | Indexed lines or small multiples of recipients by occupation group | Compare changes over time across groups |
| H3 | Indexed wage lines, exposed versus rest; bar of change since a base year | Relative change, not levels |
| H4 | Line of unemployment rate with era bands | Trend plus context |
| H5 | Line of AI-title and AI-mention share by month; box plot of salary by AI flag within category | Trend and distribution comparison |

Each business question from the partner needs at least one number and one chart, written as one manager-friendly sentence.

**E4 implementation log [VERIFIED FOR H2-H5; H1 CONNECTED IN F1]:** the updated E4 cell completed without errors and refreshed the H2-H5 evidence tables and charts. The H2 aggregation sums all-sex recipient counts across the mutually exclusive occupation categories before indexing group totals. From the nearest annual baseline, 2022, to 2025, broad-exposed recipients rose 4.84% (7,897.0k to 8,279.3k), versus 0.14% for broad comparators (2,099.4k to 2,102.4k). Under the narrow sensitivity split, narrow-exposed recipients rose 5.17% (4,595.9k to 4,833.4k), versus 2.74% for narrow comparators (5,400.5k to 5,548.3k). Thus the registered H2 shrinkage pattern is not observed under either split; only three post-baseline annual observations are available, and these are wage-survey employee recipients rather than total employment. Median nominal occupation wage changes from 2010 to 2025 were 88.4% for the broad-exposed proxy, 92.3% for comparators, and 79.5% for the narrow-exposed sensitivity group. Mean unemployment rates by era were 3.20% pre-COVID, 4.65% during COVID, 3.84% in recovery, and 3.19% in the AI era. The 16-month JobStreet summary marked six low-volume and two partial months. The salary comparison covered 21 categories with eligible postings in both strict AI-mention groups; AI-mention medians were higher in 15 categories and lower in six, based on 286 AI-mention versus 23,254 no-mention eligible postings in those categories. These descriptive results do not establish causality. The H1 plotting function is connected to the F1 `f1_projection` output; F1 results are recorded in section 11.

**H5 salary-sensitivity supplement [CODE ADDED; RUN PENDING]:** a separate cell compares the primary A6 salary eligibility rule with excluding assumed pay periods and explicit-MYR-only eligibility. It uses categories represented in both AI-mention groups under all three policies and reports per-policy counts, medians, category gaps, and gap directions. A12's protected columns include the two sensitivity flags; these comparisons have not been run against the project data.

### E5. Optional bonus
k-means clustering of months (on standardised rates and shares) or of occupation groups, described in plain words. Only if time allows.

**E5 implementation log [BLOCK-WEIGHTED; VERIFIED ON PROJECT DATA]:** the notebook clusters months on standardized unemployment and participation rates plus four employment-status shares. Each block is divided by the square root of its feature count, giving both blocks a mean squared contribution of 1; `ep_ratio` remains excluded because it is algebraically derived from the two rates. The shares are compositional, so block weighting does not remove their dependence. Of 201 months, the 72 before January 2016 are excluded; the 129 complete months from January 2016 to September 2026 are clustered. The highest silhouette score in the tested range was 0.5228 at k=3; cluster sizes were 51, 53, and 25 months. The era table shows strong time-regime alignment: one cluster contains 50 pre-COVID months, another contains 46 AI-era months, and a third contains 21 COVID months. Treat these as descriptive historical profiles, not AI effects.

**Manager-ready conclusions [UPDATED THROUGH F4; H2 AGGREGATION VERIFIED]:** the notebook reports H1 as sensitive to COVID handling and the January 2025 census-base change; H2 as not supported by aggregate recipient totals under both broad and narrow D8 splits; H3 as showing nominal wage increases and mixed category-level results against the pre-2023 trend while real-wage effects remain untested; H4 as not showing a sustained AI-era unemployment rise; and H5 as inconclusive because the posting window is short, uneven, and salary-mention counts are sparse. The optional E5 clusters are described separately from the hypothesis verdicts.

---

## 11. PHASE F: Counterfactual employment projection (Task 4, Option B)

### F1. Design
- **Target:** monthly `lf_employed`, 2010 - Sep 2026. Optional robustness run on `ep_ratio`, which is a ratio and is likely less sensitive to the population base change; check this by inspecting the series around January 2025 **[TO VERIFY]**.
- **Training window:** Jan 2010 up to Nov 2022.
- **Test window:** Dec 2022 - Sep 2026 = 46 months, about 23% of 201. This is close to the brief's 20% hold-out rule; state the small deviation and why (the cut is set by the question, not by convenience).
- **Baselines:** (a) last observed value carried forward; (b) same month last year. Report both.
- **Method:** Holt-Winters (exponential smoothing with trend and seasonality). A simple linear trend plus monthly effects is an acceptable alternative.
- **Metrics:** MAE and MAPE on the test months. Also report the share of actual values that fall inside the projection range.
- **Projection range:** state how the lower and upper bounds are built (model-based interval or residual-based). Plot actual, projection and range together.
- **Extra projection:** project the next 3-6 months beyond Sep 2026 with a range.

**F1 implementation log [EXECUTION-VERIFIED ON PROJECT DATA]:** the fixed-origin linear trend plus month-of-year effects model was fit on Jan 2010-Nov 2022 (155 months) and evaluated on Dec 2022-Sep 2026 (46/201 months, 22.9%). Its MAE was 149.58 thousand persons and MAPE 0.90%, versus 438.47 thousand/2.63% for last-value carry-forward and 252.11 thousand/1.53% for the rolling same-month-last-year baseline. All 46 test actuals fell within the approximate 95% residual-based prediction range; the mean interval width was 1,042.59 thousand persons, so this broad range is weak evidence against H1 rather than proof of no effect. The model was trained only on data through Nov 2022; its range uses the training residual variance and OLS prediction leverage. A separate six-month extension refit through Sep 2026 projects 17,193.20 thousand employed in Oct 2026, with a 16,724.62-17,661.79 range, and 17,266.20 thousand in Mar 2027, with a 16,798.01-17,734.40 range. Around the Jan 2025 base change, `lf_employed` fell by 68.7 thousand from Dec 2024 while `ep_ratio` stayed at 68.4; the ratio was inspected but not fitted as a second model.

### F2. Caveats to test and report
- **COVID in training:** run with and without the COVID months (O5). Does the verdict change?
- **Census break in test window:** evaluate separately before and after January 2025. If the level shifts at the break, say the model cannot tell a base change from a real change.
- **Pre-AI trend may not hold regardless:** the end of a recovery, population growth and policy changes all bend trends.
- **Interpretation rule (from section 3):** inside the range supports "not supported"; below the range is "consistent with the claim, not proof".
- **No leakage:** the model uses only past values; wage columns are not used as predictors.

**F2 implementation log [EXECUTION-VERIFIED ON PROJECT DATA]:** omitting the 22 Mar 2020-Dec 2021 COVID months leaves 133 training observations and worsens full-test MAE/MAPE from 149.58 thousand/0.90% to 339.54 thousand/2.04%; the omitted-COVID model is also worse than the rolling seasonal baseline (252.11 thousand/1.53%). With COVID retained, all 46 test observations are inside the range. With COVID omitted, 37/46 (80.43%) remain inside and nine are below the range; none are above. All 25 pre-Jan-2025 test months are inside both ranges. In Jan 2025-Sep 2026, all 21 observations are inside with COVID retained, while 12/21 are inside and nine are below with COVID omitted. The mean actual-minus-prediction error in this post-break slice is -199.92 thousand with COVID retained and -450.75 thousand without it. The below-range observations therefore coincide with the new census base: the Dec 2024-Jan 2025 change is -68.7 thousand in `lf_employed` while `ep_ratio` is unchanged. This aggregate projection cannot distinguish a base revision from an actual employment change; the sensitivity makes H1 model-dependent and is not evidence of an AI-caused decline. No wage or `ep_ratio` values enter either fit; recovery, population, policy, and other trend changes remain limitations.

### F3. Wage counterfactual (descriptive, not a model)
Fit a simple linear trend on 2010-2022 annual values for each occupation or industry group, project 2023-2025, and compare with actuals. With about 13 training points this is a chart, not a model. State that.

**F3 implementation log [EXECUTION-VERIFIED ON PROJECT DATA]:** all-sex annual median wages for the nine non-total occupation groups (2010-2025) were fitted separately using 13 annual observations per category (2010-2022) and compared with 2023-2025 actuals. In 2025, actual median wages were above the linear extrapolation in four of six broad-exposed proxy categories (median category gap +2.75%) and all three broad comparators (+3.05%). Individual category gaps ranged from -10.57% for managers to +9.40% for clerical occupations. These are unweighted, nominal category comparisons; the 13-point straight-line extrapolation is descriptive, not a validated model or evidence of an AI effect, and it does not adjust wages for inflation.

### F4. Plain-language results to write
1. **What it predicts:** the pre-AI linear time trend and monthly pattern imply continued growth in national employment. For September 2026, the fixed-origin point projection is 17.22 million employed, compared with 16.89 million observed (about 332 thousand below the point projection but still inside the approximate range).
2. **How it compares:** across the 46-month holdout, F1 MAE was 149.58 thousand, 65.9% lower than last-value carry-forward and 40.7% lower than the rolling same-month-last-year baseline. Omitting COVID training months worsens MAE to 339.54 thousand, higher than the seasonal baseline's 252.11 thousand, so the conclusion is sensitive to training choices.
3. **Limitation and interpretation:** the model is a national aggregate with a broad average projection range of about 1.04 million and cannot distinguish the January 2025 census-base change from a real employment shift. The main fit has every holdout actual inside its range; the COVID-exclusion fit has nine below-range actuals, all after the base change. Neither result identifies an AI effect; a below-range actual is consistent with the claim, not proof.

**F4 implementation log [ADDED; NUMBERS VERIFIED AGAINST F1-F3 PROJECT-DATA RUNS]:** the notebook's H1 finding and F4 summary report the September 2026 point projection versus actual, fixed-origin baseline improvements, COVID sensitivity, prediction-range width, and the census-break limitation in plain language. The conclusion explicitly avoids attributing aggregate changes to AI.

---

## 12. PHASE G: Supporting integration with JobStreet

### G1. Crosswalk (the core integration problem)
- Map JobStreet `category` (30 values) to MSIC industry sections and/or MASCO occupation groups. Build it by hand, and record for each mapping a confidence level (clear / approximate / none).
- Check the MSIC lookup on OpenDOSM (`msic` table) **[TO VERIFY columns]** and the MASCO group names in the wage occupation table.
- Count postings with no mapping and decide how to treat them.
- Save the crosswalk as a CSV deliverable.

**G1 implementation log [CROSSWALK VALIDATED; POSTING COUNTS COMPUTED BY NOTEBOOK]:** `jobstreet_category_crosswalk.csv` records all 30 distinct JobStreet categories. It maps 17 categories to MSIC sections and 29 to MASCO major groups, with category-level confidence and notes; only `Self Employment` has neither mapping. The notebook checks normalized occupation labels against `wages_long`; MASCO targets without wage rows are reported without blocking JobStreet category-coverage counts. The captured full-data error identified `armed_forces` as absent from `wages_long`, so the approximate Government & Defence MASCO mapping has no matching wage estimate. If `jobstreet_analysis` is not already in memory, G1 loads the Phase A `jobstreet_analysis.csv` export from the current directory or a parent. The cell searches those locations for the crosswalk and uses a bundled copy if it is absent, avoiding the Colab upload widget, which is unavailable outside an active browser session. The notebook should be rerun against the full table after this adjustment to refresh its saved posting counts. Postings without an MSIC mapping remain in overall JobStreet summaries but are excluded from mapped-industry breakdowns; postings with neither mapping remain in overall results and are listed separately. OpenDOSM's MSIC lookup columns are `digits`, `section`, `division`, `group`, `class`, `item`, `desc_en`, `exclude_en`, `include_en`, `desc_bm`, `exclude_bm`, `include_bm`, and `canonical`; MASCO group labels are checked against the normalized occupation wage categories.

### G2. Time key
Join on `month_start` in Malaysian time. Annual wage context joins on `year`. JobStreet covers only the overlap window, so joins are restricted to those months.

**G2 implementation log [IMPLEMENTED; SYNTHETIC TESTED; FULL NOTEBOOK RERUN PENDING]:** New notebook cells validate timezone-naive, first-of-month keys and uniqueness before joining A13 monthly and category-month summaries to C2 monthly context on `month_start`. The joins use only the shared JobStreet/DOSM months and expose unmatched JobStreet months. C2 annual wage fields are checked for within-year consistency, deduplicated, and left-joined on `year`; the category-month result also carries the G1 crosswalk and lists categories absent from the crosswalk or unmapped to both taxonomies. Synthetic overlap, row-count, mapping, annual-wage, partial-month-retention, and invalid-key checks passed. The full notebook has not yet been rerun with the complete project data.

### G3. What the join is allowed to say
- Demand: AI-title and AI-mention shares by month and by mapped industry (H5).
- Pay: the asking-salary gap between AI and non-AI postings within the same category.
- Compare asking pay with DOSM wages **only as a rough context**. Asking ranges and surveyed realised wages differ (bonuses excluded, citizens only, midpoint of a range versus actual pay).
- It cannot say anything about job losses or pay cuts, because there is no earlier baseline.

**G3 implementation log [IMPLEMENTED; SYNTHETIC TESTED; FULL NOTEBOOK RERUN PENDING]:** New notebook outputs expose the overall monthly AI-title/AI-mention shares, monthly shares by mapped MSIC section, unique-category mapping coverage, and within-category/month asking-salary medians and gaps. Following the selected non-additive association method, every mapped category's full counts are included in each crosswalk section; the output labels section counts as non-additive and retains mapping confidence, low-volume, and partial-month flags. DOSM annual medians are shown only as rough context next to JobStreet asking medians. Synthetic tests verified multi-section attribution, coverage reconciliation, salary-gap calculations, missing comparison groups, and rejection of duplicate MSIC codes. The full notebook has not yet been rerun with the complete project data.

### G4. Integration log
Record unmatched categories, mapping assumptions, partial months, and any non-RM postings. This feeds the bonus section.

**G4 implementation log [IMPLEMENTED; SYNTHETIC TESTED; FULL NOTEBOOK RERUN PENDING]:** The notebook now produces an aggregate integration log for unmatched or unmapped categories, the full G1 mapping notes/confidence and multiple-section attribution rule, partial JobStreet months, and salary-currency handling for A12 analysis rows. Only explicit foreign currency codes count as non-MYR; ambiguous symbols and multiple-currency labels are listed separately. The currency profile distinguishes D11-assumed MYR, explicit MYR, FX-converted foreign currency, missing rates, ambiguous currencies, and primary MYR-comparison eligibility without exposing raw listing text or identifiers. Synthetic tests verified crosswalk coverage, missing wage targets, partial-month counts, FX conversion status, ambiguous currencies, and rejection of unknown currency labels. The full notebook has not yet been rerun with the complete project data.

---

## 13. Handoffs to the partner

### 13.1 What your notebook gives her for the data quality report (Task 1)
A table of counts for every problem found: missing values per column, duplicates (exact, ID, near), inconsistent formats (salary patterns, locations, dates), invalid values (negative or reversed salary ranges), outliers (by rule), and the DOSM reconciliation results. Include counts, not adjectives.

### 13.2 Attribute table inputs
For each attribute: name, meaning (use the full names above), category (nominal / ordinal / interval / ratio), type (discrete / continuous), % missing. Suggested classifications to start from (she should check them):
- `date`: interval; rates and shares: ratio, continuous; counts in '000: ratio, continuous; `sex`, `dimension`, `category`: nominal; `skill_rank`: ordinal; salary: ratio, continuous.

### 13.3 Export files for Looker Studio
Export plain CSVs (or load to Google Sheets) with stable column names:
| File | Contents |
|---|---|
| `monthly_integrated.csv` | Monthly table (LFS, status, wage context, flags, era) |
| `wages_integrated.csv` | Stacked wage table with employment context, exposure groups, and derived columns |
| `projection_output.csv` | Month, actual, projection, lower, upper, baseline, split (train/test) |
| `model_metrics.csv` | MAE, MAPE, baseline metrics, range coverage |
| `jobstreet_monthly_summary.csv` | Monthly and month-category aggregates; `summary_grain` distinguishes the two row types |
| `scorecard.csv` | Sub-claim, verdict, headline number, chart reference |
| `reconciliation_report.csv` | The checks table from B3 |

Dashboard requirements to remind the partner (from the brief): headline title stating the main finding; 3-4 KPI cards; at least 4 charts of different types; at least one working filter (for example date range, occupation group, sex, exposure group); a predictive panel with the actual-versus-projection chart and one model KPI (for example MAPE); one message per chart, honest axes, no 3D or clutter; a data story of about 150 words ending with an action.

Privacy: use only de-identified public data; do not put raw JobStreet text on a public dashboard.

**Dashboard handoff [EXPORT CELL ADDED; FULL-RUN GENERATION PENDING]:** the final notebook cell validates and writes these seven aggregate CSVs under `dashboard_exports/` when the notebook file is available in the runtime; otherwise it writes to a `dashboard_exports/` folder in the runtime's current directory. Run the notebook from a fresh kernel through the final cell before sharing the folder; the cell reports each file's row/column counts and path. `projection_output.csv` includes train, holdout, and six-month future rows; baseline columns are named explicitly. `jobstreet_monthly_summary.csv` combines monthly and month-category rows and marks them with `summary_grain`. `scorecard.csv` records the notebook's H1-H5 conclusions and caveats. Use month-level rows for time-series charts, filter the combined JobStreet export to the intended grain, and never sum the stacked wage table across `dimension`. All salary, recipient, and employment values retain the source units/coverage limitations described above. These are inputs for the partner's Looker Studio dashboard, not a finished dashboard or proof of a public link; validate every chart/filter and attach the required dashboard screenshot before submission.

### 13.4 Slides and demo
Both members must present and be able to explain any code. Rehearse the live run: load, dashboard filter, model output. Keep to 10 minutes.

---

## 14. Timeline (relative, fill actual dates from the brief)

| Week | Goal | Items |
|---|---|---|
| 1 | Approval and profiling | Data set approval message (roles of the datasets, row counts per source), hypotheses written, A0-A1 and B0-B1 profiling |
| 2 | Cleaning (progress check) | A2-A12, B2-B7, pipeline log, data quality counts to partner |
| 3 | Integration, PCA, first model | C, D3, F1 first run, dashboard sketch, optional consultation |
| 4 | Final | Phases E, F, G complete, exports, dashboard, report, Turnitin, zip |
| 5 | Demonstration | Rehearsed live run |

Submission checklist:
- [ ] Zip named `CSC4600_PA_<Matric1>_<Matric2>.zip`
- [ ] Report PDF (maximum 12 pages excluding appendix, 11-pt) with the seven required sections, references, data story, and the contribution and AI-use declaration (1 page)
- [ ] Notebook runs top to bottom with outputs visible
- [ ] Raw and cleaned data (source link for files over 25 MB, such as the JobStreet file)
- [ ] Dashboard file or public link plus a full-page screenshot in the report
- [ ] Slides (PDF)
- [ ] Turnitin: similarity and AI-writing both at or below 20%, first pages of both reports attached to the appendix. The AI check is allowed once, so finish revising your own writing before running it

---

## 15. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Primary-dataset size (DOSM tables under 1,000 rows) | Possible mark loss on the data requirement | Lecturer ruling confirmed in writing; stacked wage table (1,920 rows) and JobStreet (59,306 rows) as backups |
| JobStreet postings concentrated in a few months | Weak time-series evidence | Check in A1; define the window by counts; use it as supporting evidence only |
| Conflicting location, employer and salary-currency signals | Wrong scope or salaries | Determine scope from the advertised work location; flag conflicts; compare only MYR salaries or reliably converted values |
| Naive baseline is hard to beat | Model looks weak | Report honestly; show the range-coverage result; state the limitation |
| Census-base break in the test window | False departure from trend | Flag; evaluate before and after January 2025; run `ep_ratio` robustness |
| Double counting across wage dimensions | Wrong totals | `dimension` column, never sum across it, analyse one dimension at a time |
| Cherry-picking charts | Credibility | Pre-registered hypotheses and the scorecard |
| Notebook fails on rerun | Lose up to 4 of 7 marks for component 6 | Restart-and-run-all before each milestone, no manual uploads |
| Descriptions contain personal contacts | Privacy breach | Scrub or drop (A9) |
| Over-claiming causation | Weak report | State "association and context, not proof" in conclusions |
| AI-use declaration forgotten | Integrity issue | Keep the AI-use log from day one |

---

## 16. Appendix: key facts and checks from the sources

### 16.1 Your January 2024 sample records: hand-checked identities
- 16,229.4 (employed) + 559.9 (unemployed) = 16,789.3 (labour force)
- 559.9 / 16,789.3 = 3.3% unemployment rate
- 16,789.3 + 7,026.8 (outside labour force) = 23,816.1; 16,789.3 / 23,816.1 = 70.5% participation; 16,229.4 / 23,816.1 = 68.1% employment-population ratio
- 535.5 + 12,231.9 + 3,010.0 + 452.0 = 16,229.4 (status components equal total employed)
- The 2024 `overall` wage row is identical in all four wage tables: 10,238.4 recipients, RM 2,793 median, RM 3,652 mean
- Date trap: annual wages for 2024 carry the date 2024-01-01, which equals the January 2024 monthly key

### 16.2 Source caveats to quote or cite in the report
- LFS: data before 2025 uses the 2010 Census population base and data from 2025 onwards uses the 2020 Census base, so a trend break may appear. Category sums may differ from totals because of independent rounding to one decimal place.
- Wage surveys: monthly wage rate in the reference month from the principal job, covering employees aged 15-64 who are Malaysian citizens; excludes bonuses and several worker types.
- OpenDOSM catalogue pages used: `lfs_month`, `lfs_month_status`, `wages_occupation`, `wages_skill`, `wages_sector`, `wages_industry`.
- The OpenDOSM [`wages_occupation` catalogue](https://open.dosm.gov.my/data-catalogue/wages_occupation) defines nine MASCO major groups: managers (`managers`), professionals (`professionals`), technicians and associate professionals (`technicians`), clerical support workers (`clerical`), service and sales workers (`service_sales`), skilled agricultural, forestry, livestock and fishery workers (`agriculture`), craft and related trades workers (`craft`), plant and machine operators and assemblers (`operators`), and elementary occupations (`elementary`).
- The ILO's [2025 refined global index of occupational GenAI exposure](https://www.ilo.org/publications/generative-ai-and-jobs-refined-global-index-occupational-exposure) reports the highest exposure in clerical occupations and increased exposure in some strongly digitized professional and technical roles. Its [occupation-exposure explainer](https://www.ilo.org/resource/article/how-might-generative-ai-impact-different-occupations) emphasizes that its estimates are task-based potential exposure, not predicted job losses. This supports those groups as exposed candidates, but does not establish a binary exposure label for every broad MASCO group; D8's broader split is an **[ASSUMPTION]** to test, not a direct ILO classification.
- Other OpenDOSM tables seen in search results but **not checked**: `lfs_month_sa` (seasonally adjusted), `lfs_month_youth`, `lfs_qtr_state`, `lfs_district`.

### 16.3 JobStreet sample observations
- Salary strings seen: "$2,500 - $3,500 per month" and "RM 2,500 - RM 3,750 per month" (en dash separator).
- First sample record: Singapore company, "$" salary, Kuala Lumpur location. This shows that company suffix, salary currency, and advertised location can conflict; currency alone does not establish the job's location.
- `listingDate` is ISO text ending in "Z" (UTC).

### 16.4 Glossary
- **MASCO:** Malaysia Standard Classification of Occupations.
- **MSIC:** Malaysia Standard Industrial Classification.
- **LFS:** Labour Force Survey. **SWS:** Salaries and Wages Survey.
- **Stacked long table:** several same-shaped tables placed on top of each other with a column recording where each row came from.
- **Counterfactual projection:** a forecast of what would have happened if the earlier trend had continued, used as a benchmark for what actually happened.

### 16.5 Suggested notebook and file names
- `CSC4600_notebook.ipynb`
- `crosswalk_jobstreet_category.csv`
- `raw/` (source links only for large files) and `clean/` data folders
- Export files listed in 13.3

---

*End of plan. Update the decisions log (section 2) as each open item is resolved.*
