## A.10 From tinyds to pandas, SQL, Matplotlib, SciPy, and statsmodels

This is an online supplement to Appendix A of *Data Science: Foundations, Algorithms, and Practice*. It is the full text of Section A.10, which the book condenses to its most important equivalents. Section numbers refer to the book.

Each lab ends with an "Other libraries" paragraph. This section collects them. Install the libraries in your virtual environment when you want them:

```text
python -m pip install pandas scipy statsmodels matplotlib
```

`tinyds` was designed so that its ideas transfer. A `Table` is a dictionary of named NumPy columns, which is close to how pandas stores a data frame. The statistics functions return the same quantities, under similar names, as SciPy and statsmodels. The plotting module follows the layered design of the grammar of graphics (Section 8.3), as ggplot2 in R does. But the libraries have different defaults, and defaults are where results quietly differ. Tables A.3 to A.5 map each part of `tinyds` to its nearest equivalents, with the differences worth knowing. Names and defaults are current as of late 2026; check each library's documentation, since defaults change between versions.

| `tinyds` | pandas, SQL, and others | Differences worth knowing |
|---|---|---|
| `Table`, `num_rows`, `columns` | `pandas.DataFrame`, `len(df)`, `df.columns`; a SQL table; an R data frame or tibble | `len(table)` counts columns, because a `Table` is a `dict`; `len(df)` counts rows. pandas marks missing text with `NaN` or `None`, not `""` |
| `select`, `drop`, `rename`, `with_column` | `df[[...]]`, `df.drop(columns=...)`, `df.rename(columns=...)`, `df.assign(...)`; SQL `SELECT`; dplyr `select`, `rename`, `mutate` | |
| `where`, `take`, `head` | `df[mask]`, `df.iloc[...]`, `df.head()`; SQL `WHERE`, `LIMIT`; dplyr `filter`, `slice` | |
| `sort` | `df.sort_values(by, ascending=...)`; SQL `ORDER BY`; dplyr `arrange` | `tinyds` and pandas put missing values last in both directions. SQLite sorts `NULL` first in ascending order and last in descending order |
| `group(by, out=(column, how))` | `df.groupby(by).agg(out=(column, how))`; SQL `GROUP BY`; dplyr `group_by` and `summarise` | pandas uses the same named-aggregation form, and the same meanings of `"size"` (rows) and `"count"` (non-missing values), like SQL's `COUNT(*)` and `COUNT(col)`. pandas drops groups whose key is missing unless `dropna=False`; `tinyds` keeps them |
| `join(other, on, how)` | `df.merge(other, on=..., how=...)`; SQL `JOIN`; dplyr `inner_join`, `left_join` | pandas matches missing keys to each other; `tinyds` and SQL never do. pandas suffixes both sides' clashing names (`_x`, `_y`); `tinyds` suffixes only the right side's |
| `equals`, `is_missing`, `to_matrix` | `df.equals(other)`, `df.isna()`, `df.to_numpy()` | `Table.equals` requires the same columns and dtypes, ignores the width of string columns, and treats missing values in the same places as equal (Chapter 2; `equals` is in `tinyds/table.py`) |
| `read_csv`, `write_csv` | `pandas.read_csv`, `df.to_csv`; R `read.csv`, `readr::read_csv` | pandas reads a ZIP code such as `02134` as the number 2134 unless you pass `dtype=str`, and treats the text `NA` as missing, which `tinyds` also does. pandas doesn't parse dates unless told to. `to_csv` writes the row index unless `index=False`, and the system's line ending by default |
| `guess_encoding` | `charset-normalizer`, `chardet` | All guess; only the data's documentation knows |
| `read_jsonl`, `flatten_json`, `explode_json` | `pandas.read_json(lines=True)`, `pandas.json_normalize`, `df.explode` | `json_normalize` also joins nested names with `"."` |
| `ApiClient` | `requests` with `urllib3.util.Retry`; `httpx` | `requests` doesn't retry failed requests unless you mount an adapter with a `Retry`, configured with the statuses to retry and a `backoff_factor` |
| `sha256_file`, `file_record`, `write_manifest` | `hashlib`; DVC, which records data files' hashes beside Git | |
| `to_sqlite`, `query`, `describe_schema` | `df.to_sql(name, conn)`, `pandas.read_sql_query(sql, conn)`; DuckDB; R's DBI with RSQLite | `to_sql` creates no primary or foreign keys. `read_sql_query` returns SQLite dates as text unless you pass `parse_dates`; `query` converts columns that hold only ISO dates. DuckDB can run SQL directly on CSV files and data frames |
| `explain` | SQL `EXPLAIN QUERY PLAN` | The wording depends on the SQLite version (Section A.9) |
| `parse_number`, `parse_date`, `parse_timestamp` | `pandas.to_numeric`, `pandas.to_datetime(format=...)`; R `readr::parse_number`, `lubridate` | `to_datetime(format="mixed")` guesses a format for each value and reads `03/05/2024` as March 5 unless `dayfirst=True`, without flagging it as ambiguous; `parse_date` reports ambiguous values |
| `normalize_text`, `map_categories`, `lump_rare` | `Series.str.normalize("NFC")`, `.str.casefold()`, `.str.strip()`, `Series.replace`; R `stringi`, `forcats::fct_lump` | `Series.replace` leaves unknown values unchanged; `map_categories` raises unless you give a default |
| `pivot`, `melt` | `pandas.pivot_table`, `pandas.melt`; R `tidyr::pivot_wider`, `pivot_longer` | `pivot_table` averages by default (`aggfunc="mean"`); `pivot` sums |
| `duplicated`, `levenshtein`, `find_duplicates`, Fellegi-Sunter | `df.duplicated()`, `rapidfuzz`, `recordlinkage`, Splink; R `stringdist`, `fastLink` | |
| `validate`, `require` | pandera, Great Expectations; R `validate`, `pointblank` | |
| `describe`, `profile` | `df.describe()`, `ydata-profiling`; R `summary`, `skimr::skim` | `describe` adds missing counts and skewness. pandas' `skew` corrects for sample size; `tinyds.explore.skewness` and `scipy.stats.skew` don't, by default |
| `quantile`, `iqr`, `mad` | `np.quantile`, `Series.quantile`, `scipy.stats.iqr`, `scipy.stats.median_abs_deviation`; R `quantile`, `IQR`, `mad` | All use the same default quantile definition (type 7 in R's numbering). SciPy's MAD is unscaled unless `scale="normal"`; `tinyds` and R scale it by 1.4826 by default |
| `bin_edges`, `text_histogram`, `text_boxplot` | `np.histogram_bin_edges(bins="fd")`, Matplotlib `hist` and `boxplot` | |
| `rank`, `correlation`, `correlation_matrix` | `scipy.stats.rankdata`, `scipy.stats.spearmanr`, `df.corr(method=...)`; R `cor` | `df.corr` drops missing values pair by pair, like `tinyds`; R's `cor` returns `NA` unless `use="pairwise.complete.obs"` |
| `crosstab`, `stratified_rates` | `pandas.crosstab(normalize=...)`, `groupby` and `pivot_table`; R `table`, `prop.table` | pandas names row proportions `normalize="index"`; `tinyds` calls them `"row"` |
| `kde`, `silverman_bandwidth`, `lscv_bandwidth` | `scipy.stats.gaussian_kde`; R `density`, `bw.ucv` | `gaussian_kde` defaults to Scott's bandwidth and has no reflection at a boundary. R's `density` defaults to a version of Silverman's rule |

*Table A.3: Tables, files, SQL, cleaning, and exploration in other tools.*

| `tinyds` | Matplotlib, SciPy, statsmodels, and others | Differences worth knowing |
|---|---|---|
| `Figure`, `facet` | `matplotlib.pyplot.subplots(nrows, ncols, sharex, sharey)`, `fig.savefig("chart.svg")`; seaborn `FacetGrid`; plotnine and R's ggplot2 `facet_wrap` | Matplotlib can save SVG, PNG, or PDF |
| `scatter`, `line`, `bar`, `hist`, `band`, `errorbar`, `hline`, `vline`, `text` | `ax.scatter`, `ax.plot`, `ax.bar`, `ax.hist`, `ax.fill_between`, `ax.errorbar`, `ax.axhline`, `ax.axvline`, `ax.text`; ggplot2 `geom_point`, `geom_line`, `geom_col`, `geom_histogram`, `geom_ribbon`, `geom_errorbar` | `ax.hist` uses 10 bins by default and `geom_histogram` 30; `tinyds` uses 20. Matplotlib's default colors aren't the Okabe-Ito palette; seaborn's `"colorblind"` palette is similar. Legends need `ax.legend()` in Matplotlib, as in `tinyds` |
| `norm_pdf`, `norm_cdf`, `norm_sf`, `norm_ppf`, and the same for `t` and `chi2` | `scipy.stats.norm.pdf`, `.cdf`, `.sf`, `.ppf`, and `scipy.stats.t`, `scipy.stats.chi2`; R `dnorm`, `pnorm`, `qnorm`, `pt`, `qchisq` | SciPy names the normal's parameters `loc` and `scale` |
| `binom_pmf`, `binom_cdf`, `poisson_pmf`, `poisson_cdf` | `scipy.stats.binom.pmf(k, n, p)`, `scipy.stats.poisson.pmf(k, mu)`; R `dbinom`, `dpois` | |
| `expon_pdf`, `expon_cdf`, `expon_ppf` | `scipy.stats.expon(scale=1 / rate)`; R `dexp(x, rate)` | SciPy uses the scale, the reciprocal of `tinyds`'s and R's rate |
| `betainc`, `gammainc`, `gammaincc` | `scipy.special.betainc`, `gammainc`, `gammaincc` | Same arguments, in the same order |
| `ecdf`, `ecdf_function`, `monte_carlo` | `scipy.stats.ecdf`; statsmodels `ECDF`; R `ecdf`, `replicate` | |
| `standard_error`, `t_interval` | `scipy.stats.sem`, `scipy.stats.ttest_1samp(x, 0).confidence_interval()`; R `t.test(x)$conf.int` | `sem` uses `ddof=1`, like `tinyds`. NumPy's `np.std` defaults to `ddof=0` |
| `proportion_interval` | `statsmodels.stats.proportion.proportion_confint(method="wilson")`; R `prop.test`, `binom.test` | `proportion_confint` defaults to the Wald interval, `method="normal"`. R's `prop.test` gives a Wilson interval with a continuity correction, and `binom.test` the exact Clopper-Pearson interval |
| `mean_diff_interval`, `welch_t_test` | `scipy.stats.ttest_ind(x, y, equal_var=False)`; R `t.test(x, y)` | `ttest_ind` uses the pooled Student's t-test unless `equal_var=False`; R's `t.test` uses Welch's by default, like `tinyds` |
| `bootstrap` | `scipy.stats.bootstrap((x,), statistic)`; R `boot` and `boot.ci` | SciPy defaults to BCa intervals with 9,999 resamples; `tinyds` to percentile intervals with 2,000. SciPy wants a sequence of samples, hence `(x,)` |
| `t_test`, `paired_t_test` | `scipy.stats.ttest_1samp`, `ttest_rel`; R `t.test(x, mu=)`, `t.test(x, y, paired=TRUE)` | |
| `permutation_test` | `scipy.stats.permutation_test`; R `coin` | SciPy also defaults to 9,999 resamplings. Pass `permutation_type="samples"` for a paired test |
| `chi2_independence`, `chi2_goodness_of_fit` | `scipy.stats.chi2_contingency`, `scipy.stats.chisquare`; `scipy.stats.contingency.association` for Cramér's V; R `chisq.test` | `chi2_contingency` and R's `chisq.test` apply Yates's continuity correction to 2 x 2 tables by default; pass `correction=False` (`correct=FALSE` in R) to match `tinyds` |
| `proportion_test`, `risk_ratio` | `statsmodels.stats.proportion.proportions_ztest`; R `prop.test`; R `epitools` | |
| `cohens_d` | No function in SciPy; R `effectsize` | |
| `power_by_simulation` | `statsmodels.stats.power` for standard tests; R `pwr`, `power.t.test` | Simulation works for any test; the formulas only for the tests they were derived for |
| `adjust_pvalues` | `statsmodels.stats.multitest.multipletests`, `scipy.stats.false_discovery_control`; R `p.adjust` | `multipletests` defaults to Holm-Šidák (`method="hs"`), not Holm; use `"holm"`, `"bonferroni"`, `"fdr_bh"`, or `"fdr_by"`. R's `p.adjust` defaults to Holm, like `tinyds` |

*Table A.4: Plotting, probability, estimation, and testing in other tools.*

| `tinyds` | statsmodels, scikit-learn, and others | Differences worth knowing |
|---|---|---|
| `design_matrix` | statsmodels formulas, such as `smf.ols("hours ~ C(plan) * tenure", data=df)`; patsy or formulaic; R model formulas | Both drop the first level of a category, in sorted order, as the reference, and write interactions with `:`, as R does. A formula adds an intercept itself |
| `OLS` | `statsmodels.api.OLS(y, X).fit()`; R `lm` | `sm.OLS` takes `y` first, and adds no intercept unless you use `sm.add_constant(X)`, like `tinyds`. Robust errors: `fit(cov_type="HC3")`, which uses normal rather than t reference distributions unless `use_t=True`; R `sandwich::vcovHC` defaults to HC3 |
| `influence`, `vif` | `results.get_influence()`, `statsmodels.stats.outliers_influence.variance_inflation_factor`; R `cooks.distance`, `car::vif` | |
| `Logit` | `statsmodels.api.Logit(y, X).fit()`; R `glm(family = binomial)` | Both maximize the unpenalized likelihood by Newton's method. scikit-learn's `LogisticRegression` is penalized by default, so its coefficients differ |
| `Logit.marginal_effects` | `results.get_margeff(dummy=True)`; R `marginaleffects` | Without `dummy=True`, statsmodels treats 0/1 columns as continuous |
| `sample_size`, `detectable_effect`, `power_of` | `statsmodels.stats.power.NormalIndPower`, `TTestIndPower`; R `power.t.test`, `power.prop.test` | statsmodels takes a standardized effect size, the difference divided by the standard deviation. For proportions, its `proportion_effectsize` uses Cohen's arcsine-based $h$, not $\sqrt{p(1-p)}$, so the sample sizes differ slightly |
| `analyze_ab`, `srm_check` | `scipy.stats.ttest_ind(equal_var=False)`, `scipy.stats.chisquare` | No common library reports the relative lift with an interval |
| `cuped` | Lin's regression, `smf.ols("y ~ treated * pre_centered", data=df)` with HC2 errors; R `estimatr::lm_lin` | Chapter 12 found that Lin's regression and CUPED gave the same estimate to four decimals |
| `stratified_effect`, `regression_effect`, `propensity_scores`, `ipw_effect`, `match` | DoWhy, EconML; statsmodels `TreatmentEffect`; R `MatchIt`, `WeightIt` | Libraries' defaults for trimming, normalizing weights, and matching with replacement vary; state the ones you used |
| `balance_table`, `e_value` | R `cobalt`, `EValue` | |
| `diff_in_diff`, causal `bootstrap(cluster=...)` | OLS with a group-by-period interaction and `fit(cov_type="cluster", cov_kwds={"groups": ids})`; R `fixest`, `did` | Cluster-robust standard errors are an analytic alternative to the cluster bootstrap |
| `resample` | `Series.resample("W")`, `"MS"`, `"YS"` in pandas | pandas' `"W"` weeks also run Monday to Sunday but are labeled by their last day, Sunday; `resample` labels each by its first day, Monday |
| `rolling`, `difference` | `Series.rolling(window, center=...)`, `Series.diff()` | |
| `acf` | `statsmodels.tsa.stattools.acf`; R `acf` | `Series.autocorr(lag)` is the Pearson correlation of the series with its lag, which differs from the autocorrelation function |
| `decompose` | `statsmodels.tsa.seasonal.seasonal_decompose`, `STL`; R `decompose`, `stl` | |
| `naive`, `seasonal_naive`, `drift`, `holt_winters`, `fit_ar` | `statsmodels.tsa.holtwinters.ExponentialSmoothing`, `statsmodels.tsa.ar_model.AutoReg`, `ARIMA`; R `forecast`, `fable` | statsmodels chooses smoothing parameters by numerical optimization, not from a grid |
| `backtest`, `accuracy`, `interval_from_errors` | `sktime`, `statsforecast`; R `forecast::accuracy`, `tsCV` | |
| `churn_table` | A SQL query with joins and `GROUP BY` (Chapter 5), or pandas `merge` and `groupby` | |
| `train_test_split`, `encode`, `standardize` | `sklearn.model_selection.train_test_split`, `pandas.get_dummies`, `sklearn.preprocessing.OneHotEncoder`, `StandardScaler` | scikit-learn takes `random_state` and the labels as `stratify=y`, and draws different rows. `OneHotEncoder` needs `handle_unknown="ignore"` to give unseen categories zeros |
| `MajorityBaseline`, `KNNClassifier` | `sklearn.dummy.DummyClassifier`, `sklearn.neighbors.KNeighborsClassifier` | `KNeighborsClassifier` uses 5 neighbors by default; `tinyds` uses 15 |
| `confusion_matrix`, `precision_recall`, `roc_curve`, `roc_auc`, `calibration_table` | `sklearn.metrics.confusion_matrix`, `precision_score`, `recall_score`, `roc_curve`, `roc_auc_score`; `sklearn.calibration.calibration_curve` | Same confusion matrix layout. When precision is undefined, scikit-learn returns 0 with a warning; `tinyds` returns NaN. `calibration_curve` uses 5 bins by default; `calibration_table` 10 |
| `write_text`, `manifest`, `check_manifest`, `render_report`, `markdown_table` | Quarto, Jupyter, R Markdown; `pip freeze`; Git and DVC; `df.to_markdown()` | `to_markdown` needs the `tabulate` package |
| `k_anonymity`, `l_diversity`, `anonymize` | ARX; R `sdcMicro` | |
| `randomized_response`, `rr_estimate` | OpenDP, Google's differential privacy library | Use a maintained library for real releases. Floating-point subtleties make homemade differential privacy unsafe |

*Table A.5: Models, experiments, causal inference, time series, prediction, reports, and privacy in other tools.*

The simulator, `make_company` and its companions, has no equivalent, since it was written for this book. Public datasets are the natural next step, and Appendix B suggests some. When you move to real data, keep the habit the simulator made easy: check, wherever you can, whether a method recovers something you know is there, for example by simulating data like yours with a known effect before trusting an estimate.

A useful first exercise after the course is to rerun one lab with a library and compare the results with yours. They won't always agree exactly, because defaults, algorithms, and random number streams differ, but a large disagreement means that one of the two is misconfigured, or that you've found a bug. Table A.4's continuity correction and Holm-Šidák default are the kind of difference to look for first.
