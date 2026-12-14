# Malaysia Job Market Analysis: Project Phase Guide (Setup, Phases A–G & Deliverables)

This document summarizes the **pre-A0 setup script**, **Phases A–G**, and **post-Phase G deliverables** from [`CSC4600_notebook.ipynb`](./CSC4600_notebook.ipynb) and [`CSC4600_Execution_Plan.md`](./CSC4600_Execution_Plan.md).

For each partition, three things are covered:
1. **What is this partition for and what does it do?**
2. **What is the result? (How it shapes the dataset)**
3. **What will be an example?**

---

## Intro: Pre-A0 Setup & Configuration Script

There are **two code cells** that run before **Phase A0** in `CSC4600_notebook.ipynb` (cells `fd977567` and `setup`). Together, they handle **environment setup, reproducibility, and global configuration**:

1. **Package Pinning Cell (`%pip install ...`):** Installs exact, pinned versions of `pandas`, `pyarrow`, and `scikit-learn` so the notebook runs reproducibly on any machine or Colab runtime.
2. **Setup & Configuration Cell (`id: "setup"`):** Imports core libraries, locks the random seed, defines all filtering/reduction thresholds in one central place, and stores expected dataset constants so Phase A0 can immediately validate the loaded data.

### Line-by-Line Explanation

#### 1. Package Installation Cell
```python
%pip install --quiet "pandas==2.2.3" "pyarrow==26.0.1" "scikit-learn==1.6.1"
```
* Uses Jupyter's `%pip` magic command to install exact, pinned versions of `pandas` (data tables), `pyarrow` (fast Parquet/string backend), and `scikit-learn` (PCA/clustering/modelling). `--quiet` hides verbose installation logs.

#### 2. Imports & Random Seed (Reproducibility)
```python
import random
```
* Imports Python's built-in `random` module (used for standard Python shuffling/sampling, such as shuffling the A10 manual validation sample).

```python
import numpy as np
import pandas as pd
```
* Imports `numpy` (numerical arrays/math) as `np` and `pandas` (DataFrames/tables) as `pd`.

```python
RANDOM_SEED = 42
```
* Defines a constant seed value (`42`) so any random operation produces the exact same result every time the notebook is run.

```python
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
```
* Locks the random number generator for both Python's `random` module and NumPy (`np.random`) to `42`.

#### 3. Filtering & Reduction Thresholds (Phases A12 and D1)
```python
A12_MAX_MISSING_FRACTION = 0.80
```
* **Phase A12 rule:** Any optional JobStreet column with more than **80% missing values** (`> 0.80`) will be dropped. (Set to 80% specifically so salary columns—which are ~55% missing—are kept.)

```python
A12_MIN_NUMERIC_VARIANCE = 0.0
```
* **Phase A12 rule:** Any optional numeric JobStreet column with **zero variance** (`<= 0.0`, i.e., every row has the same constant number) will be dropped.

```python
A12_MAX_ABS_CORRELATION = 0.90
```
* **Phase A12 rule:** If two non-boolean numeric JobStreet columns have an absolute Pearson correlation greater than **0.90**, the lower-priority redundant column is dropped.

```python
D1_MISSING_FRACTION_LIMIT = 0.20
```
* **Phase D1 rule:** For the OpenDOSM/integrated PCA table, any optional column with more than **20% missing values** (`> 0.20`) is dropped (stricter than JobStreet because DOSM tables are much cleaner).

```python
D1_VARIANCE_THRESHOLD = 0.0
```
* **Phase D1 rule:** Drops constant numeric columns (variance `<= 0.0`) before running PCA.

```python
D1_ABS_CORRELATION_LIMIT = 0.90
```
* **Phase D1 rule:** Drops redundant numeric columns with absolute correlation `> 0.90` before PCA.

#### 4. Data Source & Expected Schema Constants (Phases A0–A3, A12–A13)
```python
JOBSTREET_URL = (
    "https://huggingface.co/datasets/azrai99/job-dataset/resolve/main/"
    "jobstreet_all_job_dataset.csv?download=true"
)
```
* Stores the direct download URL for the raw JobStreet CSV on Hugging Face. Wrapping two strings in parentheses `(...)` lets Python join them cleanly across two lines without needing a `+`.

```python
EXPECTED_SHAPE = (59_306, 11)
```
* Records the expected raw table dimensions (**59,306 rows, 11 columns**) so Phase A0 can immediately verify the downloaded file matches. (Underscores in `59_306` are visual separators in Python, equal to `59306`.)

```python
JOBSTREET_MIN_MONTHLY_POSTINGS = 200
```
* Implements **Decision D9**: a month needs at least **200 postings** to be treated as reliable for monthly AI-share comparisons (months below 200 are flagged in A13, not deleted).

```python
NEAR_DUPLICATE_KEEP_RULE = "keep_earliest"
```
* Implements **Decision D10**: when identical reposts appear under different `job_id`s in the same location (Phase A2), keep the **earliest** listing to measure first-seen demand.

```python
JOBSTREET_SOURCE_START_UTC = "2023-03-23T00:00:00Z"
JOBSTREET_SOURCE_END_UTC_EXCLUSIVE = "2024-06-20T00:00:00Z"
```
* Defines the expected UTC date window of the raw dataset (`23 Mar 2023` inclusive through `19 Jun 2024`, i.e., strictly before `20 Jun 2024 00:00:00Z`) so Phase A3 can flag any out-of-range dates.

```python
JOBSTREET_PARTIAL_MONTHS = ("2023-03", "2024-06")
```
* Lists the two boundary months that do not cover a full calendar month (March 2023 starts on the 23rd; June 2024 ends on the 19th), so A3 and A13 can flag them as partial months.

```python
EXPECTED_COLUMNS = [
    "job_id", "job_title", "company", "descriptions", "location",
    "category", "subcategory", "role", "type", "salary", "listingDate",
]
```
* Lists the exact 11 column names expected in the raw CSV so Phase A0 can check for missing or unexpected columns right after loading.

#### 5. Environment Check Output
```python
print("Python/pandas environment ready; pandas", pd.__version__)
```
* Prints a confirmation message along with the active `pandas` version (`2.2.3`) to verify the setup cell ran cleanly.

---

## Phase A: JobStreet Pre-processing

### A0. Load and freeze
* **What it is for & what it does:** Loads the raw JobStreet CSV from Hugging Face (`azrai99/job-dataset`), records its initial shape, data types, and memory usage (~123 MB CSV / ~213.2 MiB in memory), and saves an untouched raw copy in memory (`jobstreet_raw`) so later steps never overwrite the original data.
* **Result (how it shapes the dataset):** Establishes the starting baseline of **59,306 rows × 11 columns** (`job_id`, `job_title`, `company`, `descriptions`, `location`, `category`, `subcategory`, `role`, `type`, `salary`, `listingDate`).
* **Example:** Row 1 in `DataSets_Selected_Records.txt` (`job_id = 73283611`, `job_title = "Recruitment Consultant..."`) is loaded as-is into `jobstreet_raw` and copied into the working table before any cleaning touches it.

### A1. Profile
* **What it is for & what it does:** Audits the raw dataset *before* writing cleaning rules. It computes missingness per column, distinct category counts, raw monthly posting counts, a **salary pattern census** (replacing digits with placeholders to see all text formats), currency/company-suffix counts, privacy/contact-pattern counts, and preliminary duplicate counts.
* **Result (how it shapes the dataset):** Does **not** modify rows or columns; it produces diagnostic summary tables that feed the data quality report and guide A2–A9.
* **Example:** Profiling reveals 204 distinct `location` values, 30 `category` values, 305 `subcategory` values, 4 `type` values, and salary patterns such as `"RM 2,500 – RM 3,750 per month"` vs. `"$2,500 – $3,500 per month"`.

### A2. Duplicates
* **What it is for & what it does:** Removes duplicate postings in three checks while reading `job_id` as a string:
  1. Exact duplicate rows.
  2. Repeated `job_id` (keeps the latest `listingDate`).
  3. Near-duplicates under different IDs (same `job_title`, `company`, `descriptions`, and exact `location`), retaining the **earliest** valid `listingDate` to measure first-seen demand (Decision D10).
* **Result (how it shapes the dataset):** Reduces the working dataset from **59,306 rows → 56,296 rows** (0 exact/same-ID rows removed; **3,010** location-aware repost rows removed across 2,607 repost groups). Preserving `location` in the key avoids collapsing 428 valid multi-location vacancies.
* **Example:** If a company posts the exact same `"Sales Executive"` ad with the same description in both `Kuala Lumpur` and `Penang` under two different `job_id`s, A2 keeps both (one per location). If it reposts the exact same ad twice in `Kuala Lumpur`, A2 keeps only the earliest posting.

### A3. Timestamps and timezone
* **What it is for & what it does:** Parses UTC `listingDate` (ending in `Z`) and converts it to Malaysia time (`UTC+8`, no daylight saving). Derives calendar keys (`listing_date_my`, `year`, `month`, `month_start`, `week_start`) and flags partial boundary months (`23 Mar 2023` start, `19 Jun 2024` end).
* **Result (how it shapes the dataset):** Retains all **56,296 rows** and adds Malaysia-local time/calendar columns so monthly counts align with OpenDOSM's `YYYY-MM-01` format.
* **Example:** A raw posting timestamped `2024-01-31T17:00:00Z` (Jan 31 in UTC) becomes `2024-02-01 01:00:00+08:00` in Malaysia time, shifting its `month_start` from `2024-01-01` to `2024-02-01`.

### A4. Posting location and salary currency
* **What it is for & what it does:** Separates **where the job is located** (from `location`) from **what currency the salary is written in** (from `salary`) and **company suffix** (e.g., `Pte Ltd` vs `Sdn Bhd`). Classifies observed currency codes/symbols (`MYR`, `THB`, `SGD`, ambiguous bare `$`, or `unspecified`) and applies Decision D11 (nonblank unmarked salaries are flagged as `MYR_assumed`).
* **Result (how it shapes the dataset):** Retains all **56,296 rows** (56,109 confirmed Malaysia scope + 187 `Others` kept as unknown; 0 foreign-located rows). Classifies currency across the 56,296 rows: **24,554 MYR**, **7 THB**, **2 SGD**, **399 ambiguous bare `$`**, and **31,334 unspecified** (31,242 blank/missing + 92 `MYR_assumed`).
* **Example:** `job_id` `73283611` has company `PERSOLKELLY Singapore Pte Ltd`, location `Kuala Lumpur`, and salary `"$2,500 – $3,500 per month"`. A4 keeps it in Malaysia scope (because location is `Kuala Lumpur`), flags the `Pte Ltd` conflict, and marks the bare `$` as ambiguous rather than blindly treating it as MYR or SGD.

### A5. Salary parsing
* **What it is for & what it does:** Normalizes salary text (strips spaces, unifies en-dashes, removes commas) and extracts `salary_min`, `salary_max`, `salary_mid`, and `salary_period` (`month`, `year`, `hour`, etc.) without converting currencies or pay periods yet. Preserves the original `salary` string for audit and flags unparseable or one-sided (`Up to X`) salaries.
* **Result (how it shapes the dataset):** Retains all **56,296 rows**. Out of all postings: **24,983** parsed (24,606 ranges, 371 single values, 6 max-only), **31,242** missing/blank, and **71** nonblank strings unparseable (kept flagged, not turned into nulls or dropped).
* **Example:** `"RM 2,500 – RM 3,750 per month"` → `salary_min = 2500`, `salary_max = 3750`, `salary_mid = 3125`, `salary_period = "month"`. A single value like `"RM 4,000 per month"` → `min = 4000`, `max = 4000`, `mid = 4000`. `"Up to RM 5,000"` → `max = 5000`, `min = NaN`, `mid = NaN`.

### A5.5. Currency normalization to MYR
* **What it is for & what it does:** Converts unambiguous foreign-currency salaries (`THB`, `SGD`) into MYR using Bank Negara Malaysia (BNM) monthly average exchange rates (`storage.data.gov.my/finsector/exr/monthly.csv`) matched to the posting's Malaysia-local `month_start`. Leaves ambiguous bare `$` unconverted.
* **Result (how it shapes the dataset):** Retains all **56,296 rows** and grows the table from **42 → 51 columns** (adding MYR bounds/midpoint, FX rate, rate month, and conversion status). Post-FX MYR eligibility reaches **24,655 postings** (24,554 explicit MYR + 92 `MYR_assumed` + 9 converted foreign: 7 THB, 2 SGD).
* **Example:** A posting in April 2024 advertising `SGD 2,500–3,100` is multiplied by the April 2024 BNM rate (`3.5126`), yielding **RM 8,781.50–10,889.06** (midpoint **RM 9,835.28**).

### A6. Pay period to monthly
* **What it is for & what it does:** Standardizes all MYR salary bounds to a **monthly** basis (`month × 1`, `year / 12`, `week × 52 / 12`, `day × 22`, `hour × 8 × 22`). Treats the 743 parsed postings with no explicit period as monthly in the primary analysis (flagged as `assumed_monthly`) and excludes rare hourly postings (36 rows) from the primary salary comparison while keeping them for sensitivity checks.
* **Result (how it shapes the dataset):** Retains all **56,296 rows** and grows the table from **51 → 64 columns**. Produces **24,543 primary-eligible monthly salary midpoints** with an overall median of **RM 3,750/month**.
* **Example:** An annual salary of `"RM 60,000 per year"` becomes `60000 / 12 = RM 5,000/month`. An hourly rate of `"RM 15 per hour"` is converted to `15 × 8 × 22 = RM 2,640/month` for audit/sensitivity, but excluded from the primary monthly comparison.

### A7. Salary outliers and plausibility
* **What it is for & what it does:** Applies the `1.5 × IQR` rule on **natural-log monthly salaries** to flag statistical outliers, and compares monthly salaries against Malaysia's **RM 1,500/month** Minimum Wages Order 2022 benchmark as a plausibility check. Does **not** impute missing salaries or delete outliers.
* **Result (how it shapes the dataset):** Retains all **56,296 rows** (and all 24,543 eligible midpoints). Flags **1,644 IQR outliers** (773 low below RM 1,394.27; 871 high above RM 10,758.29) and **784 midpoints below RM 1,500**. The overall median remains **RM 3,750/month** with or without flagged outliers.
* **Example:** Strings like `"RM 1/month"` or `"MYR 1–2"` are flagged as implausibly low for review, while senior executive salaries above RM 10,758.29 are flagged as high—both remain in the data with review flags rather than being silently deleted.

### A8. Text and categorical cleaning
* **What it is for & what it does:** Cleans whitespace and HTML tags/entities from `job_title` and `descriptions`; trims and collapses whitespace in `role`, `type`, `category`, and `subcategory`; lowercases `role`; and audits subcategories that appear under multiple categories (without guessing/reassigning them).
* **Result (how it shapes the dataset):** Retains all **56,296 rows** (table at **73 columns**). Lowercasing standardized **5,077** `role` values; HTML/whitespace cleaning updated **444 titles** and **56,174 descriptions**; and 14 shared subcategory labels (e.g., `Other`, `Management`) were documented.
* **Example:** A description containing `<p>Apply&nbsp;now!</p>` is cleaned to `Apply now!`, and `role` `"Sales-Consultant"` becomes `"sales-consultant"`.

### A9. Privacy scrub
* **What it is for & what it does:** Removes personal identifiers from `job_title` and `descriptions`—specifically email-like strings, phone-like numbers (while preserving date-like and salary-like numbers), and personal names following explicit recruiter/contact/sign-off labels—so no PII leaks into downstream text analysis or dashboards.
* **Result (how it shapes the dataset):** Retains all **56,296 rows** and **73 columns**. Found 0 emails; redacted **4 title** and **1,993 description** phone candidates, plus **10 title** and **436 description** recruiter/contact names (while keeping company names and `jobstreet_raw` untouched locally).
* **Example:** A sign-off like `"Contact Person: John Tan at 012-3456789"` has the name and phone number redacted in the working description, while `"Salary: RM 3,500"` or `"Start date: 01-02-2024"` is preserved.

### A10. AI flags (feature derivation)
* **What it is for & what it does:** Derives AI-related features using word-boundary, case-sensitive matching (for standalone `"AI"`) and a curated term list (`artificial intelligence`, `machine learning`, `deep learning`, `generative AI`, `GenAI`, `LLM`, `ChatGPT`, `NLP`, etc.). Strips exact company names from temporary description matching text so companies with `"AI"` in their name don't cause false positives, and separates **strict** flags from **broad/ambiguous** terms (`copilot`, `automation`).
* **Result (how it shapes the dataset):** Retains all **56,296 rows** and adds **5 AI flag/count columns** (`ai_title`, `ai_mention`, `ai_mention_count`, plus broad-term flags). Across the dataset, **88 titles (0.16%)** and **979 descriptions (1.74%)** match strict AI terms (83 match both), while **191 titles** and **2,205 descriptions** match broad terms.
* **Example:** A posting titled `"Machine Learning Engineer"` gets `ai_title = True` and `ai_mention = True`. A posting for `"Admin Assistant"` at `"AIA"` (where `"AI"` is part of the company name) or mentioning `"office automation"` gets `ai_title = False` and `ai_mention = False` (strict).

### A11. Location roll-up
* **What it is for & what it does:** Maps the 204 distinct `location` labels to Malaysian states using an exact hand-made lookup table, creating `location_state`, `location_level` (`state` / `district` / `neighbourhood`), and `location_rollup_status` (`mapped`, `ambiguous`, `non_malaysian`, `unmapped`) for descriptive charts and dashboard filters.
* **Result (how it shapes the dataset):** Retains all **56,296 rows** and adds **3 location roll-up columns**. Out of 204 labels: **200 labels (55,742 postings)** map cleanly to a Malaysian state, and **4 labels (554 postings)** stay `ambiguous` (`Cheras`, `Others`, `Ampang`, `Malaysia`).
* **Example:** `location = "Klang District"` maps to `location_state = "Selangor"`, `location_level = "district"`, `location_rollup_status = "mapped"`. `location = "Cheras"` (which spans KL and Selangor) is kept as `location_rollup_status = "ambiguous"`.

### A12. Row and attribute filtering for JobStreet
* **What it is for & what it does:** Creates the clean, compact `jobstreet_analysis` table (and exports `jobstreet_analysis.csv`) by applying formal row and attribute filtering rules while leaving `jobstreet_working` and `jobstreet_raw` intact. Drops `job_id`, raw/free-text columns (`job_title`, `company`, `descriptions`, `salary`, `location`), single-value/zero-variance columns, >80%-missing optional columns, and highly correlated redundant numeric columns (`|r| > 0.90`).
* **Result (how it shapes the dataset):** Keeps all **56,296 rows** (0 confirmed foreign-location or unparseable-date removals; 6 low-volume months with 605 postings are flagged and retained). Reduces columns from **84 → 59 attributes** (10 ID/free-text, 6 single-value, 1 zero-variance numeric, and 8 highly correlated numeric fields removed).
* **Example:** Once `ai_title`, `ai_mention`, `salary_monthly_mid_myr`, and `location_state` are derived, the heavy `descriptions` text and `job_id` are dropped from `jobstreet_analysis` so the exported CSV is lightweight, privacy-safe, and ready for mining/dashboards.

### A13. JobStreet monthly summary (the later join table)
* **What it is for & what it does:** Aggregates `jobstreet_analysis` into two separate supporting summary tables for downstream comparison with OpenDOSM (Hypothesis H5):
  1. An **overall monthly summary** (keyed by `month_start`).
  2. A **month-by-raw-category summary** (preserving `category` for the Phase G crosswalk).
  Computes posting counts, `meets_minimum_for_monthly_comparisons` (≥ 200 postings), `is_partial_month`, AI-title/mention shares in `[0, 1]`, and median MYR monthly salaries (overall and split by AI vs. non-AI).
* **Result (how it shapes the dataset):** Produces two compact summary tables covering all 56,296 postings:
  * **Monthly summary:** **16 rows** (March 2023 – June 2024; 6 months flagged `< 200` postings, 2 partial).
  * **Category-month summary:** **255 rows** across 30 JobStreet categories.
* **Example:** For a given `month_start` (e.g., `2024-01-01`) and `category` (e.g., `Information & Communication Technology`), A13 outputs total postings, `ai_mention_share`, `ai_mention_salary_median_myr`, and `non_ai_mention_salary_median_myr`—kept separate from the 2010–2026 DOSM table so 2010–2022 isn't filled with empty columns.

---

## Phase B: OpenDOSM Pre-processing

### B0. Load and freeze
* **What it is for & what it does:** Downloads the six public OpenDOSM Parquet tables directly from `storage.dosm.gov.my/labour/...`, stores untouched copies in `dosm_raw`, and creates deep working copies in `dosm` with parsed `datetime64` `date` columns, recording shapes, dtypes, and date ranges.
* **Result (how it shapes the dataset):** Establishes six verified starting tables:
  * `lfs_month`: **201 rows × 8 cols** (Jan 2010 – Sep 2026)
  * `lfs_month_status`: **258 rows × 7 cols** (Jan 2016 – Sep 2026)
  * `wages_occupation`: **480 rows × 6 cols** (2010 – 2025)
  * `wages_skill`: **192 rows × 6 cols** (2010 – 2025)
  * `wages_sector`: **288 rows × 6 cols** (2010 – 2025)
  * `wages_industry`: **960 rows × 6 cols** (2010 – 2025)
* **Example:** Row 1 of `wages_occupation` (`date = 2024-01-01`, `sex = both`, `occupation = overall`, `recipients = 10238.4`, `wages_median = 2793`, `wages_mean = 3652`) is preserved untouched in `dosm_raw["wages_occupation"]`, while `dosm["wages_occupation"]` parses `date` to `datetime64`.

### B1. Profile
* **What it is for & what it does:** Audits all six OpenDOSM tables for missing values, duplicate business keys (`date`, `date + variable`, or `date + sex + category`), missing months in the time series, category counts per wage table, and numeric ranges/zeros/suppression markers.
* **Result (how it shapes the dataset):** Does **not** alter any rows or columns; confirms **0 nulls** across all 39 columns, **0 duplicate keys**, **0 date gaps** (all 201 monthly LFS rows and 129 status months are complete), and **0 suppressed/non-numeric cells**.
* **Example:** Profiling confirms the exact category counts across the four wage tables: **10** occupations (9 MASCO groups + `overall`), **4** skill levels (3 + `overall`), **6** sectors (5 + `overall`), and **20** industry-section values (MSIC sections + `overall`).

### B2. Structural traps and how to handle each
* **What it is for & what it does:** Fixes structural quirks before any joins happen:
  1. Splits `lfs_month_status` (`persons` vs. `share` rows) into two separate tables so they can never be accidentally summed or double-counted.
  2. Adds an integer `year` key to both monthly and annual tables (since wages use `YYYY-01-01` while LFS uses monthly dates).
  3. Adds `census_base` (`2010_base` vs. `2020_base`) to flag the Jan 2025 LFS census-base break.
  4. Adds a `wage_available` flag (True through 2025, False for 2026) without forward-filling 2026 or imputing pre-2016 status rows.
* **Result (how it shapes the dataset):** Splits `lfs_month_status` (258 rows) into **`persons` (129 rows)** and **`shares` (129 rows)**; flags **180 months** as `2010_base` and **21 months** (Jan 2025 – Sep 2026) as `2020_base`; and keeps pre-2016 status and 2026 wage periods unimputed.
* **Example:** For `2024-01-01`, the `variable = "persons"` row (`employed = 16229.4`, `employed_employee = 12231.9`, etc.) goes into the `persons` table, while its matching `variable = "share"` row (`employed = 100.0`, etc.) goes into the `shares` table.

### B3. Reconciliation checks
* **What it is for & what it does:** Runs 13 arithmetic and cross-table identity checks within DOSM's one-decimal rounding tolerance (~0.05 per component):
  * LFS identities (e.g., `lf = lf_employed + lf_unemployed`, `u_rate = lf_unemployed / lf × 100`, status sums = `lf_employed`).
  * Wage identities (category recipients sum to `overall`, `male + female = both`, `overall` identical across all 4 wage tables, recipient-weighted category **means** ≈ `overall` mean).
  * Cross-source coverage check: compares annual wage `recipients` against LFS `employed_employee` via `wage_coverage_ratio`.
* **Result (how it shapes the dataset):** Does **not** alter source values; outputs a reconciliation report table. **3,355 comparisons** pass within tolerance, **22 over-tolerance comparisons** are flagged for B4 (1 Sep 2026 status sum off by `1.1k`, 7 industry recipient sums, 1 industry weighted mean, 12 services sector-to-industry recipient roll-ups, 1 services weighted mean), and `wage_coverage_ratio` is recorded at **0.794–0.828** (2016–2025).
* **Example:** In Jan 2024:
  * `lf_employed (16,229.4) + lf_unemployed (559.9) = 16,789.3 = lf` (passes).
  * All four wage tables show the exact same 2024 `overall` row (`10,238.4` recipients, RM `2,793` median, RM `3,652` mean).
  * `10,238.4k` wage recipients ÷ `12,231.9k` LFS employees = **0.837** (expected ~16% coverage gap because the wage survey covers Malaysian citizens aged 15–64 only and excludes casual/domestic workers).

### B4. Mismatch classification
* **What it is for & what it does:** Categorizes every B3 comparison result into one of four types—**Rounding** (keep, document), **Definition or coverage** (keep both, derive coverage ratio), **Real inconsistency** (beyond tolerance within the same definition; investigate and flag without altering source numbers), or **Trend break** (flag)—and records signed `reconciliation_gap` values.
* **Result (how it shapes the dataset):** Leaves all source values unchanged; produces a formal classification log covering **3,355 rounding-tolerance matches** plus all **22 B3 exceptions** (9 classified as `real inconsistency`, 13 services sector-to-industry comparisons kept separate as `definition/coverage mismatch`).
* **Example:** The Sep 2026 status-component sum gap (`1.1k`) is logged as a **Real inconsistency** (flagged, source preserved), the `0.794–0.828` wage-vs-LFS ratio is logged as **Definition or coverage**, and the Jan 2025 LFS base shift is logged as a **Trend break**.

### B5. Stack the wage tables (long format)
* **What it is for & what it does:** Combines the four separate wage tables (`occupation`, `skill`, `sector`, `industry`) into one unified long table (`wages_long`) instead of joining them horizontally (which would cause a Cartesian product). Standardizes category labels (lowercase, trimmed), adds `dimension`, `year`, `category_level` (`overall` vs. `group`), and an ordinal `skill_rank` (`1 = low-skilled`, `2 = semi-skilled`, `3 = skilled`).
* **Result (how it shapes the dataset):** Stacks `480 + 192 + 288 + 960` into **`wages_long` with 1,920 rows × 10 columns**, with zero duplicate `(date, sex, dimension, category)` keys.
* **Example:** A row from `wages_skill` with `skill = "Skilled"` becomes `dimension = "skill"`, `category = "skilled"`, `category_level = "group"`, `skill_rank = 3` inside `wages_long`. *(Note: never sum across dimensions because all four dimensions slice the same workers.)*

### B6. Outliers in DOSM data
* **What it is for & what it does:** Flags statistical outliers (`1.5 × IQR`) on wages and recipients **within each `dimension` and `sex` stratum** (excluding `overall` totals from the peer bounds) and flags COVID-period months (`Mar 2020 – Dec 2021`) and the `2025` census-base break in `lfs_month`. Real economic shocks are flagged, never deleted.
* **Result (how it shapes the dataset):** Retains all **1,920 wage rows** and **201 LFS months**. Flags **188 wage rows** for review and **18 unemployment-count IQR outliers** (all occurring during the COVID period).
* **Example:** Spike values in `lf_unemployed` and `u_rate` during 2020–2021 are flagged with `is_covid = True` and retained as genuine pandemic labour-market disruptions rather than data errors.

### B7. DOSM row and attribute filtering
* **What it is for & what it does:** Produces clean **mining-ready** DOSM tables by:
  * **Row filtering:** Moving `overall` totals and `sex = "both"` aggregates out of `wages_mining` into a separate `wages_checksum` table so totals aren't double-counted alongside subgroups during PCA/clustering.
  * **Attribute filtering:** Removing constant columns (variance `<= 0`) and one member of highly correlated pairs (`|r| > 0.90`), recording every removal in the pipeline removal table.
* **Result (how it shapes the dataset):**
  * **Wages:** From **1,920 rows** in `wages_long`, **768 total/both rows** (192 `overall` + 576 `both`-sex) go to `wages_checksum`, leaving **1,152 male/female group rows** in `wages_mining`. Drops `wages_mean` (correlated with `wages_median` in every stratum), retaining `recipients` and `wages_median`.
  * **Monthly LFS / Status:** Drops `p_rate`, `lf`, and `ep_ratio` from `lfs_month` (keeping `lf_employed`, `u_rate`, `lf_unemployed`, `lf_outside`), drops `employed` total from `persons`, and drops the constant `employed` (`100.0`) column from `shares`.
* **Example:** In `wages_mining`, only `sex = "male"` and `sex = "female"` rows for specific groups (like `managers`, `professionals`, etc.) remain, and `wages_mean` is dropped in favor of `wages_median` so PCA isn't distorted by two nearly identical wage columns.

---

## Phase C: Integration

### C1. Monthly spine
* **What it is for & what it does:** Builds a clean, continuous monthly calendar backbone (`monthly_spine`) from January 2010 to September 2026 with `month_start`, `year`, `quarter`, `month`, `census_base` (`2010_base` before 2025, `2020_base` from 2025 onward), and `era` (`pre-COVID` through Feb 2020, `COVID` Mar 2020–Dec 2021, `recovery` Jan–Nov 2022, and `AI era` Dec 2022 onward).
* **Result (how it shapes the dataset):** Creates `monthly_spine` with **201 month_start rows** (`2010-01-01` to `2026-09-01`), zero missing months, and zero duplicate keys—ready to serve as the master left-join anchor for monthly LFS and status tables.
* **Example:** `month_start = 2023-01-01` gets `year = 2023`, `quarter = 1`, `month = 1`, `census_base = "2010_base"`, and `era = "AI era"`. `2025-01-01` gets `census_base = "2020_base"`.

### C2. Build the monthly integrated table
* **What it is for & what it does:** Constructs `monthly_integrated` by starting with `lfs_month` (201 rows), attaching `monthly_spine` calendar metadata, left-joining the B2 `persons` status table on `month_start`, deriving employment-status shares (`employee_share`, `own_account_share`, `employer_share`, etc.) and lagged month-on-month / year-on-year changes, and attaching annual all-sex overall industry wage context (plus the IQR of industry median wages) by `year` with `wage_year` and `wage_is_carried_forward` flags.
* **Result (how it shapes the dataset):** Produces `monthly_integrated` with **exact 201 rows** preserved:
  * Calendar metadata matches all **201 months**.
  * Employment-status `persons` columns match **129 months** (Jan 2016–Sep 2026); the **72 pre-2016 months** stay structurally missing (not imputed).
  * Annual wage context matches **192 months** (2010–2025, with 11 non-January months per year flagged as carried forward); all **9 months in 2026** stay empty and flagged.
* **Example:** For `2024-03-01`, `monthly_integrated` holds March 2024 LFS counts, March 2024 `persons` counts (`employee_share`), and the 2024 annual overall industry median wage (`RM 2,793`) with `wage_year = 2024` and `wage_is_carried_forward = True`. For `2026-03-01`, the wage fields remain `NaN` and `wage_is_carried_forward = False`.

### C3. Integration integrity checks
* **What it is for & what it does:** Audits every join in C1–C2 to guarantee no row explosion or silent data corruption: verifies row count stays 201 after each join, checks matched + unmatched counts sum to 201, traces three spot-check months back to raw tables, and verifies that carried-forward annual wage values are identical across all 12 months of each year.
* **Result (how it shapes the dataset):** Does **not** modify rows or columns; validates `monthly_integrated` (all 201-row checks, 3 raw-table traces for `2016-01`, `2020-03`, and `2025-01`, and all 68 year-by-wage-field constancy checks pass).
* **Example:** Tracing `2020-03-01` confirms its `lf_employed`, `employed_employee`, 2020 overall wage, and 2020 industry median-wage IQR match the raw OpenDOSM tables exactly, and all 12 months of 2020 carry the exact same 2020 annual wage value.

### C4. Wage long table with LFS context
* **What it is for & what it does:** Joins annual LFS context (annual averages of `u_rate`, `p_rate`, `ep_ratio`, `lf_employed`, and `employee_share`) onto the stacked `wages_long` table by `year` to support cross-sectional H2 and H3 analyses. Derives `share_of_recipients` (category ÷ overall within dimension/year/sex), `wage_relative_to_overall`, `wage_yoy_growth`, `recipients_yoy_growth`, and the D8 `exposure_group` splits (primary broad split and narrow sensitivity split).
* **Result (how it shapes the dataset):** Produces `wages_integrated` retaining all **1,920 rows** without row expansion. Each of the three occupation exposure buckets (`broad comparator`, `broad-exposed / narrow-comparator`, `narrow-exposed`) has **144 rows** (3 occupation categories × 16 years × 3 sex values); `employee_share` stays structurally missing before 2016.
* **Example:** A 2024 row for `dimension = "occupation"`, `category = "professionals"`, `sex = "both"` gets 2024 annual average LFS context, its `share_of_recipients` and `wage_relative_to_overall` compared to 2024 `overall`, YoY growth vs. 2023, and `exposure_group` = exposed (in both primary and narrow splits).

### C5. Integration problems log (for the report and the bonus)
* **What it is for & what it does:** Compiles a structured, report-ready log (`c5_integration_problems`) documenting every cross-table integration issue encountered, its exact affected row/comparison count, and how it was resolved without distorting or imputing source data.
* **Result (how it shapes the dataset):** Creates the `c5_integration_problems` table with **8 documented issues**:
  1. **176** monthly wage-context rows repeated from 16 annual years (carried forward & flagged).
  2. **129** `share` rows kept separate from the `persons` join.
  3. **129** potential extra rows (`330` vs `201`) prevented by splitting `lfs_month_status` before joining.
  4. **72** pre-2016 status gaps (kept structurally missing).
  5. **9** 2026 wage gaps (kept empty, never forward-filled).
  6. **21** months on the 2020 census base (flagged as a trend break).
  7. **10** annual coverage comparisons (`wage_coverage_ratio` = `0.794–0.828`, kept as expected definition gap).
  8. **3,355** B3 comparisons within rounding tolerance across 21 passing check groups.
* **Example:** An entry in `c5_integration_problems` documents that joining an unsplit `lfs_month_status` table onto `lfs_month` would have inflated the 201-month table to 330 rows, and shows how splitting `persons` and `shares` in B2 prevented that row explosion.

---

## Phase D: Transformation, Filtering & PCA

### D1. Transformation
* **What it is for & what it does:** Prepares clean, analysis-ready copies of the integrated tables by converting data types (dates, categoricals, numerics), creating encoded features (one-hot encoding for nominal fields like `dimension`, `category`, `sex`, `era`, and ordinal encoding for `skill_rank`), discretizing key metrics into readable bands (e.g., unemployment rate into `low`/`medium`/`high`, wage-relative-to-overall into `below`/`near`/`above`), and building the monthly-grain PCA input table (`d1_monthly_pca_input`) while excluding carried-forward annual wages so annual repeats don't distort monthly PCA.
* **Result (how it shapes the dataset):** Leaves source/integrated tables untouched. Produces `d1_monthly_pca_input` with **129 rows** (Jan 2016 – Sep 2026, where status features exist) and **11 monthly labour features** plus date/era/census-base metadata. One-hot encodings and binned bands are retained for downstream analysis.
* **Example:** `era = "COVID"` is one-hot encoded into binary indicator columns, `skill_rank` stays ordinal (`1 < 2 < 3`), and `u_rate` is discretized into `low` / `medium` / `high` bands for descriptive breakdowns.

### D2. Attribute filtering recap
* **What it is for & what it does:** Applies the global filtering thresholds from the setup cell (`D1_MISSING_FRACTION_LIMIT = 0.20`, `D1_VARIANCE_THRESHOLD = 0.0`, `D1_ABS_CORRELATION_LIMIT = 0.90`) to remove redundant or uninformative features before PCA. Crucially, it **fits** the missingness, variance, and correlation checks **only on the 83 pre-AI training months (Jan 2016 – Nov 2022)** to avoid data leakage, then applies the selected column list to all 129 months.
* **Result (how it shapes the dataset):** Reduces `d1_monthly_pca_input` from **11 monthly labour features → 7 retained features** across all 129 rows, logging **4 removals** in `d2_removal_table` for `|r| > 0.90` (`employer_share`, `lf_employed`, `lf_unemployed`, `own_account_share`). Zero columns failed the 20% missingness or zero-variance checks. (The wage mining view retains all 1,152 rows and both numeric attributes: `recipients` and `wages_median`.)
* **Example:** Because `lf_employed` and `employed_employee` move almost in lockstep (`|r| > 0.90`), `lf_employed` is dropped from the PCA input and recorded in `d2_removal_table` with its correlation statistic so PCA isn't double-weighting the same employment signal.

### D3. PCA (Principal Component Analysis)
* **What it is for & what it does:** Standardizes (z-score scales) the 7 retained monthly features and fits PCA **only on the 83 pre-AI training months (Jan 2016 – Nov 2022)**, then projects all 129 months onto the principal components. Examines the scree plot / cumulative explained variance, interprets PC1 and PC2 loadings in plain words, plots PC1 vs. PC2 colored by `era`, and honestly evaluates whether PCA is useful here.
* **Result (how it shapes the dataset):** Compresses **7 standardized monthly features → 2 principal components (PC1 & PC2)** that capture **81.526% of total variance** (exceeding the 80% target):
  * **PC1 (62.842% variance):** Loads positively on `employee_share`, outside-labour-force count, unemployment rate, and employee count, and negatively on unpaid-family, own-account, and employer counts (largely capturing long-run labour-force growth/structure).
  * **PC2 (18.684% variance):** Loads positively on employer, own-account, and employee counts, and negatively on unpaid-family count.
  * **Honest conclusion:** PCA is useful for exploratory 7→2 compression and visualizing regime shifts (the era-colored plot separates pre-COVID, COVID, recovery, and AI-era months, with extreme PC1/PC2 distances in late 2025–2026 tied to the 2025 census-base change), **but** it loses explainability—so Phase E descriptive analytics and Phase F modelling use the original cleaned features rather than PCA components.
* **Example:** Projecting all 129 months onto `(PC1, PC2)` places the 2020–2021 `COVID` months and the post-Jan 2025 `2020_base` months (such as Oct–Nov 2025 and Feb–Sep 2026) visibly apart from the 2016–2019 `pre-COVID` cluster, prompting investigation of the 2025 census-base break rather than assuming an AI effect.

---

## Phase E: Descriptive Analytics & Charts

*(Uses the cleaned data from Phases A–C, not PCA components, so every chart and statistic stays directly explainable.)*

### E1. Univariate
* **What it is for & what it does:** Computes summary statistics and five-number summaries (`min`, `Q1`, `median`, `Q3`, `max`) plus skewness checks for every numeric attribute across the cleaned monthly, wage, and JobStreet tables; plots histograms and box plots (using `log1p` scales for strongly right-skewed nonnegative salary/wage distributions); and generates frequency tables for key categorical attributes (`era`, `dimension`, `category`, JobStreet `category`, `type`).
* **Result (how it shapes the dataset):** Does **not** modify any rows or columns; produces **46 numeric attribute summaries**, **12 histogram/box-plot figures**, and **77 categorical frequency rows** (caveating that monthly carried-forward annual wage context is repeated across 12 months per year).
* **Example:** Plotting `salary_monthly_mid_myr` from JobStreet shows a strongly right-skewed distribution (median **RM 3,750/month**, with a long upper tail of executive salaries), so E1 uses a `log1p` scale to make the histogram and box plot readable.

### E2. Bivariate and multivariate
* **What it is for & what it does:** Explores two-way and multi-variable relationships descriptively (explicitly without claiming causality):
  * Cross-tabs of JobStreet `category` by strict `ai_title` / `ai_mention` flags, and `era` by calendar month counts (`201` months).
  * Group comparisons of all-sex occupation median wages by broad/narrow D8 exposure groups and all-sex industry recipient counts.
  * A Pearson correlation heatmap on the 7 filtered monthly numeric features.
  * Scatter plots (such as `employee_share` vs. `u_rate`, colored by `era`).
* **Result (how it shapes the dataset):** Leaves all underlying tables unchanged; produces cross-tab tables, group-level wage/recipient summaries, the 7-feature correlation heatmap, and era-colored scatter plots.
* **Example:** The era-colored scatter plot of `employee_share` vs. `u_rate` visually separates the high-unemployment `COVID` months (`2020–2021`) from the lower-unemployment `pre-COVID` and `AI era` clusters as a descriptive association.

### E3. Trends
* **What it is for & what it does:** Plots time-series trends across the full window:
  * Monthly lines for employment, unemployment rate, participation, and employee share (`2010/2016–2026`), overlaid with shaded bands for `COVID` and `AI era` plus a marker for the **January 2025 census-base change**.
  * Seasonality checks via month-of-year box plots (plus a code-added supplement for within-year demeaned monthly anomalies on complete calendar years).
  * Annual wage lines and headcount (`recipients`) lines indexed to `2010 = 100` by occupation and industry, distinguishing D8 exposure groups by line style.
* **Result (how it shapes the dataset):** Does **not** alter source data; produces 4 monthly trend panels, 4 seasonality box plots, and indexed annual wage/recipient charts up to the latest common wage year (**2025**).
* **Example:** Indexing occupation wages to `2010 = 100` puts high-paying groups (like `managers`) and lower-paying groups (like `elementary`) on the same relative percentage-growth scale through 2025.

### E4. Charts mapped to hypotheses (H1–H5)
* **What it is for & what it does:** Maps one specific chart type and manager-friendly metric directly to each of the 5 pre-registered hypotheses (**H1** connects to F1's `f1_projection` output; **H2–H5** are computed and plotted directly here):
  * **H1:** Actual employment vs. pre-AI projection range (linked to F1).
  * **H2:** Indexed `recipients` by occupation exposure group (2022 baseline → 2025).
  * **H3:** Nominal occupation wage growth (`2010 → 2025`) by exposure group.
  * **H4:** Mean `u_rate` across `pre-COVID`, `COVID`, `recovery`, and `AI era`.
  * **H5:** 16-month JobStreet AI share & category-level salary gap (`ai_mention` vs. `no-mention`), plus a code-added salary-eligibility sensitivity supplement.
* **Result (how it shapes the dataset):** Leaves underlying tables unchanged; produces the hypothesis evidence tables, charts, and preliminary manager-ready verdicts:
  * **H2:** Broad-exposed recipients **rose +4.84%** (`7,897.0k → 8,279.3k`, 2022–2025) vs. **+0.14%** for comparators (`2,099.4k → 2,102.4k`); narrow-exposed rose **+5.17%** vs. **+2.74%**—so the H2 shrinkage pattern is **not supported**.
  * **H3:** Nominal median occupation wages **rose** (`+88.4%` broad-exposed, `+92.3%` comparators, `+79.5%` narrow-exposed from 2010–2025; mixed against pre-2023 trend, real wages untested).
  * **H4:** Mean `u_rate` was **3.20%** (pre-COVID), **4.65%** (COVID), **3.84%** (recovery), and **3.19%** (AI era)—no sustained AI-era unemployment rise.
  * **H5:** Across 21 JobStreet categories with both groups, `ai_mention` medians were higher in **15** and lower in **6** (`286` vs. `23,254` postings)—**inconclusive** due to the short, uneven 16-month window and sparse AI-salary counts.
* **Example:** In H4, comparing the `AI era` mean unemployment rate (`3.19%`) against `pre-COVID` (`3.20%`) and `recovery` (`3.84%`) shows unemployment did not persistently rise after Dec 2022.

### E5. Optional bonus (k-means clustering of months)
* **What it is for & what it does:** Runs block-weighted `k-means` clustering on the **129 complete months (Jan 2016 – Sep 2026)** using standardized `u_rate`, `p_rate`, and the 4 employment-status shares (`ep_ratio` excluded as algebraically redundant; each block divided by $\sqrt{\text{feature count}}$ so both blocks contribute equally). Uses silhouette score to pick `k` and cross-tabulates clusters against `era`.
* **Result (how it shapes the dataset):** Leaves the 72 pre-2016 months excluded and clusters all **129 complete months** into **`k = 3` clusters** (best silhouette score **0.5228**; cluster sizes **51, 53, and 25 months**). The clusters align strongly with historical regimes: **50 pre-COVID months** in one cluster, **46 AI-era months** in another, and **21 COVID months** in the third.
* **Example:** Nearly all pandemic months (`21` COVID months) naturally group into the 25-month cluster characterized by elevated `u_rate` and shifted employment shares—serving as a descriptive historical profile rather than proof of an AI effect.

---

## Phase F: Counterfactual Employment Projection (Task 4)

### F1. Design
* **What it is for & what it does:** Builds the counterfactual employment projection for **Hypothesis H1** by fitting a fixed-origin linear trend + month-of-year seasonal effects model on pre-AI monthly employment (`lf_employed`, **Jan 2010 – Nov 2022**, 155 months) and projecting forward across the **46-month AI-era test window** (**Dec 2022 – Sep 2026**, ~22.9% of 201 months) with an approximate 95% residual-based prediction range. Compares the model against two baselines (last-value carry-forward and rolling same-month-last-year) using MAE and MAPE, and runs a separate 6-month forward extension refit through Sep 2026 (`Oct 2026 – Mar 2027`).
* **Result (how it shapes the dataset):** Leaves integrated tables unchanged; creates `f1_projection` and future projection rows:
  * **F1 Model MAE / MAPE:** **149.58k** / **0.90%** (outperforming last-value carry-forward at **438.47k / 2.63%** and rolling seasonal baseline at **252.11k / 1.53%**).
  * **Range coverage:** **46/46** test actuals fall inside the 95% prediction range (mean width **1,042.59k**, which is broad, so staying inside is weak evidence against H1 rather than proof of no effect).
  * **6-month future projection:** **17,193.20k** employed in Oct 2026 (`16,724.62k–17,661.79k`) and **17,266.20k** in Mar 2027 (`16,798.01k–17,734.40k`).
* **Example:** For September 2026, the pre-AI model predicts **17.22 million** employed vs. **16.89 million** observed—about **332k** below the point projection, but still comfortably inside the 95% prediction interval.

### F2. Caveats to test and report
* **What it is for & what it does:** Runs sensitivity and structural-break checks on F1 to test how fragile the H1 result is:
  1. Re-trains the model **omitting the 22 COVID months** (`Mar 2020 – Dec 2021`, leaving 133 training months).
  2. Evaluates test errors separately **before vs. after the January 2025 census-base break** (`2010_base` vs. `2020_base`), inspecting `ep_ratio` alongside `lf_employed` to see if the drop at Jan 2025 is a base revision rather than an employment collapse.
* **Result (how it shapes the dataset):** Produces sensitivity comparison metrics without altering the underlying data:
  * Omitting COVID worsens full-test MAE/MAPE from **149.58k / 0.90%** to **339.54k / 2.04%** (worse than the 252.11k seasonal baseline).
  * With COVID retained, **46/46** test months stay inside the range. With COVID omitted, **37/46 (80.43%)** stay inside and **9 months fall below the range**—and **all 9 below-range months occur after Jan 2025** (`2020_base`), where `lf_employed` shifted `-68.7k` at the base break while `ep_ratio` stayed flat at `68.4`.
* **Example:** In the post-Jan 2025 slice (`Jan 2025 – Sep 2026`), the average actual-minus-prediction error is **-199.92k** with COVID retained and **-450.75k** with COVID omitted—showing the model cannot tell a census-base revision apart from a real employment drop.

### F3. Wage counterfactual (descriptive, not a model)
* **What it is for & what it does:** Fits a simple straight-line trend on the **13 pre-AI annual observations (`2010–2022`)** for each of the 9 non-total MASCO occupation groups (all-sex nominal `wages_median`) and extrapolates to **2023–2025** to compare against actual median wages. Explicitly treated as a descriptive chart rather than a validated predictive model.
* **Result (how it shapes the dataset):** Produces per-occupation actual-vs-trend gap tables and charts through 2025 without altering `wages_integrated`:
  * In 2025, actual nominal median wages were **above** the linear trend in **4 of 6 broad-exposed** categories (median gap **+2.75%**) and **all 3 broad comparators** (median gap **+3.05%**).
  * Individual category gaps ranged from **-10.57%** (`managers`) to **+9.40%** (`clerical`).
* **Example:** `clerical` (one of the highest-exposure groups under D8/ILO) posted a **+9.40%** nominal median wage above its 2010–2022 linear trend in 2025, whereas `managers` sat **-10.57%** below its trend.

### F4. Plain-language results to write
* **What it is for & what it does:** Translates all F1–F3 technical findings into clear, manager-ready takeaways for the report and dashboard—covering what the model predicts, how it beats naive baselines, how sensitive it is to COVID/census-base choices, and why aggregate data cannot prove AI causation.
* **Result (how it shapes the dataset):** Produces the final narrative summary and feeds `scorecard.csv` for H1:
  1. **Prediction:** Pre-AI trend implies continued employment growth (Sep 2026: `17.22M` projected vs. `16.89M` actual, inside the ~1.04M-wide range).
  2. **Baseline comparison:** F1 MAE (`149.58k`) beats carry-forward by **65.9%** and seasonal baseline by **40.7%**, though omitting COVID worsens MAE to `339.54k`.
  3. **Limitation:** Cannot separate the Jan 2025 census-base break from real shifts; below-range months in the no-COVID sensitivity are consistent with the claim, not proof of AI job losses.
* **Example:** Instead of claiming *"AI caused 332k missing jobs in Sep 2026"*, F4 writes: *"Observed employment (16.89M) was 332k below the pre-AI point forecast (17.22M) but remained within the broad 1.04M prediction range; sensitivity results depend on COVID handling and coincide with the Jan 2025 census-base revision."*

---

## Phase G: Supporting Integration with JobStreet

### G1. Crosswalk (the core integration problem)
* **What it is for & what it does:** Builds and validates a manual crosswalk (`jobstreet_category_crosswalk.csv`) mapping the **30 distinct JobStreet `category` values** to OpenDOSM's **MSIC industry sections** and/or **MASCO occupation major groups**, recording a confidence level (`clear` / `approximate` / `none`) and notes for every mapping. Checks normalized MASCO labels against `wages_long`, counts unmapped postings, and keeps unmapped rows in overall JobStreet summaries while excluding them from mapped-industry breakdowns.
* **Result (how it shapes the dataset):** Leaves `jobstreet_analysis` (**56,296 rows**) unchanged and produces the reusable `jobstreet_category_crosswalk.csv` deliverable covering all **30 JobStreet categories**:
  * **17 categories** map to MSIC industry sections.
  * **29 categories** map to MASCO major groups (note: `Government & Defence` maps approximately to `armed_forces`, which has no matching wage rows in `wages_long`).
  * Only **1 category (`Self Employment`)** has neither an MSIC nor a MASCO mapping.
* **Example:** JobStreet's `Information & Communication Technology` maps to MSIC section `J` (Information & Communication) and MASCO `professionals`, whereas `Self Employment` stays unmapped in both taxonomies and is tracked separately.

### G2. Time key
* **What it is for & what it does:** Joins the A13 JobStreet monthly and category-month summaries onto C2's `monthly_integrated` context using timezone-naive, first-of-month `month_start` (Malaysia time) and attaches C2's annual wage context by `year`. Restricts the join strictly to the overlapping **16-month JobStreet window (Mar 2023 – Jun 2024)** instead of left-joining onto all 201 DOSM months (which would leave 185 months blank).
* **Result (how it shapes the dataset):** Produces overlap-window integrated summary tables (**16 monthly rows** and **255 category-month rows** with crosswalk metadata attached) after validating key uniqueness, within-year wage constancy, and partial-month retention.
* **Example:** `month_start = 2024-01-01` in A13 matches `2024-01-01` in `monthly_integrated` and pulls 2024 annual DOSM wage context (`year = 2024`), while `2010–2022` and `Jul 2024–Sep 2026` DOSM months are left out of this overlap table.

### G3. What the join is allowed to say
* **What it is for & what it does:** Defines the strict analytical boundaries for interpreting the JobStreet–OpenDOSM join (Hypothesis H5):
  * **Allowed:** AI-title and AI-mention demand shares by month and by mapped MSIC section (using non-additive attribution when a JobStreet category spans multiple MSIC sections, labeled clearly as non-additive), plus within-category/month **asking-salary gaps** between AI and non-AI postings.
  * **Rough context only:** Comparing JobStreet asking-salary medians with DOSM annual realised medians (since JobStreet reflects advertised ranges, while DOSM reflects realised citizen-only pay excluding bonuses).
  * **Not allowed:** Claiming job losses or pay cuts over time, because JobStreet has no pre-AI baseline (starts Mar 2023).
* **Result (how it shapes the dataset):** Does **not** alter underlying rows; outputs monthly AI shares, non-additive MSIC-section AI shares, unique-category mapping coverage, and within-category asking-salary medians/gaps with low-volume, partial-month, and mapping-confidence flags intact.
* **Example:** Within `Information & Communication Technology`, G3 can report the asking-salary median gap between `ai_mention` and `no-mention` postings alongside the 2024 DOSM Section `J` median wage as rough context, without claiming that JobStreet postings prove AI cut Section `J` wages.

### G4. Integration log
* **What it is for & what it does:** Compiles an aggregate integration log for the JobStreet-to-DOSM cross-source join (supporting the rubric's integration bonus) covering unmatched/unmapped categories, G1 mapping confidence and multi-section attribution rules, partial JobStreet months (`2023-03`, `2024-06`), and A12 salary-currency handling (distinguishing explicit MYR, D11-assumed MYR, FX-converted foreign currency, missing rates, and ambiguous `$` symbols without exposing raw listing text or IDs).
* **Result (how it shapes the dataset):** Leaves all analysis tables intact and produces a clean, privacy-safe integration audit log summarizing every cross-source mismatch and currency/coverage caveat.
* **Example:** The G4 log documents that **399 ambiguous bare-`$` postings** and **1 `Self Employment` category** remain excluded from MYR salary comparisons and mapped-industry breakdowns respectively, rather than being guessed or silently dropped.

---

## Post-Phase G: Partner Handoffs, Dashboard Exports & Final Deliverables

*(From Sections 13–14 of `CSC4600_Execution_Plan.md`—what the notebook produces after Phase G for the partner's Looker Studio dashboard, Task 1 quality report, and final submission.)*

### 1. Dashboard Export Cell (`dashboard_exports/`)
* **What it is for & what it does:** The final notebook cell validates and exports **7 clean, de-identified aggregate CSVs** into `dashboard_exports/` (either alongside the notebook or in the current runtime directory) so the partner can build the Looker Studio dashboard without touching raw JobStreet text or running Python.
* **Result (how it shapes the dataset):** Writes seven ready-to-plot tables:
  1. `monthly_integrated.csv` — Monthly table (LFS, status, annual wage context, flags, `era`).
  2. `wages_integrated.csv` — Stacked long wage table with LFS context, D8 exposure groups, and derived shares/growth *(never sum across `dimension`)*.
  3. `projection_output.csv` — Monthly actuals, F1 projection, lower/upper bounds, baselines, split (`train`/`test`), and the 6-month future extension.
  4. `model_metrics.csv` — F1/F2 MAE, MAPE, baseline comparisons, and 95% range coverage.
  5. `jobstreet_monthly_summary.csv` — Combined overall monthly and category-month JobStreet summaries, distinguished by `summary_grain`.
  6. `scorecard.csv` — H1–H5 sub-claims, verdicts (`Supported` / `Not supported` / `Inconclusive`), headline numbers, chart references, and caveats.
  7. `reconciliation_report.csv` — The B3 identity and cross-source check table.
* **Example:** In Looker Studio, the predictive panel reads `projection_output.csv` (plotting actual vs. F1 projection and bounds) alongside `model_metrics.csv` (displaying `MAPE = 0.90%`), while the scorecard panel reads `scorecard.csv`.

### 2. Task 1 Handoff (Data Quality Report & Attribute Table Inputs)
* **What it is for & what it does:** Supplies exact, count-based evidence from Phases A and B for the partner's Task 1 documentation—specifically missingness `%` per column, duplicate counts (exact, `job_id`, location-aware reposts), salary/date/location format inconsistencies, outlier counts, and DOSM reconciliation results, plus suggested attribute classifications (`nominal`, `ordinal`, `interval`, `ratio`; `discrete` vs. `continuous`).
* **Result (how it shapes the dataset):** Does **not** alter any data; provides the verified audit numbers and metadata table required for Task 1.
* **Example:** Instead of writing *"some salaries were missing"*, the handoff supplies exact counts: **31,242** missing/blank salaries (~55.5% of 56,296 post-A2 rows), **71** unparseable strings, and **1,644** log-IQR salary outliers.

### 3. Looker Studio Dashboard, Slides & Submission Checklist
* **What it is for & what it does:** Combines the exported CSVs and notebook findings into the final deliverables:
  * **Looker Studio dashboard:** Headline title stating the main finding, 3–4 KPI cards, 4+ distinct chart types, working filters (date range, occupation/exposure group, sex), predictive panel, ~150-word data story ending with an action, and strict privacy (no raw JobStreet text).
  * **Report PDF (≤ 12 pages excl. appendix):** 7 required sections, pre-registered hypotheses, Turnitin similarity & AI-writing reports (both `≤ 20%`), dashboard full-page screenshot, and 1-page contribution + AI-use declaration.
  * **Live Demo & Slides:** Rehearsed 10-minute presentation where both members can explain any code, load, dashboard filter, and model output.
* **Result (how it shapes the dataset):** Packages the reproducible notebook (`CSC4600_notebook.ipynb` running top-to-bottom without errors), cleaned outputs/source links, dashboard, slides, and report into `CSC4600_PA_<Matric1>_<Matric2>.zip`.
* **Example:** Running **"Restart session and run all"** on `CSC4600_notebook.ipynb` regenerates all cleaned tables, charts, and the 7 CSVs in `dashboard_exports/` from scratch without manual uploads.
