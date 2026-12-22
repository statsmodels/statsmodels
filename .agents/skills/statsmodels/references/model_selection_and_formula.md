# Model selection and formulas

## Dependence and goals

The model routing table is in `SKILL.md`; this section adds detail.

If observations share subjects, locations, firms, groups, or time periods,
account for that structure through an appropriate model or covariance. Common
starting points include `MixedLM`, `GEE`, grouped or clustered covariance, and
models in `statsmodels.tsa`.

## Formula and array specifications

Formula interfaces are available through `statsmodels.formula.api` and through
model `from_formula` methods. Statsmodels' R-style formula interface can express
transformations and categorical variables; formula processing is supported by
engines including Patsy and Formulaic, for example:

```python
import statsmodels.formula.api as smf

results = smf.ols("y ~ x1 + x2 + C(region) + I(x1 ** 2)", data=data).fit()
```

Use `0 +` or `- 1` when a no-intercept formula is appropriate, but verify the
resulting matrix (`model.exog_names`), especially with categorical terms. For
array designs, reproduce the same columns, encoding, and order for new data
and for comparisons.

## Intercepts are model-specific

`SKILL.md` lists the intercept rules for `OrderedModel` and `ConditionalLogit`.
For `OrderedModel`, the threshold parameters already determine the category cut
points, so a constant is not separately identified from them. Its
`from_formula` removes the formula's `Intercept` column, so write the formula
with its default intercept: `y ~ x + C(group)` gives treatment-coded `C(group)`
columns and fits. Adding `0 +` to a formula with a categorical term, as in
`y ~ 0 + x + C(group)`, gives a full set of indicators whose sum is an implicit
constant and raises `ValueError`. Inspect `model.exog_names` after
construction.

## Compare models carefully

Use `results.aic` or `results.bic` only when the likelihoods are comparable:
the same response on the same scale, the same analyzed rows, and the same
handling of weights, exposure, and offsets. Having the same number of rows is
not enough.

A likelihood-ratio test needs the restricted model nested in the alternative,
fit to the same observations. Parameters on a boundary or unidentified under
the null invalidate the usual chi-square reference.

Missing-data handling must be aligned before model comparison. If one formula
or model drops a row because of an additional variable, refit the other model
on the same eligible observations before comparing fit statistics or testing
nested hypotheses. Make the missing-data policy explicit and retain the row
selection used for the analysis.

## Validate according to dependence

Split by the grouping unit for grouped or clustered data when the goal is
prediction for new units, and train on earlier periods and validate on later
ones for time series, without using future information in transformations or
missing-data decisions.
