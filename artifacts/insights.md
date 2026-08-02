# Business Insights — Telco Customer Churn

## Executive Summary

Out of **7043** customers in the cleaned dataset, **1869** have churned, for an overall churn rate of **26.5%**. Churn concentrates strongly among customers with month-to-month contracts, short tenure, and no add-on protection services (tech support, online security), while customers on longer contracts with more add-ons churn far less. These patterns are consistent, evidence-based, and calculated directly from the cleaned dataset below.

## Overall Churn Rate

- Total customers: **7043**
- Churned customers: **1869**
- Overall churn rate: **26.5%**

## Business Insights

1. **Contract type is the strongest churn driver observed.** Customers on 'Month-to-month' contracts churn at **42.7%**, compared to just **2.8%** for 'Two year' contracts — a 39.9% gap.
2. **Churn concentrates early in the customer lifecycle.** Churned customers have an average tenure of **18.0 months**, versus **37.6 months** for retained customers — churned customers leave roughly 52% earlier on average.
3. **Lack of tech support correlates with higher churn.** Customers without tech support churn at **41.6%**, compared to **15.2%** for those with it — a 26.5% gap.
4. **Lack of online security correlates with higher churn.** Customers without online security churn at **41.8%**, compared to **14.6%** for those with it — a 27.2% gap.
5. **Internet service type is associated with different churn levels.** 'Fiber optic' customers churn at **41.9%**, the highest of any internet service group, compared to **7.4%** for 'No'.
6. **Churned customers pay more per month on average.** Average monthly charges are **\$74.44** for churned customers versus **\$61.27** for retained customers, a difference of **\$13.18/month**.
7. **Payment method correlates with churn.** 'Electronic check' has the highest churn rate at **45.3%**, compared to **15.2%** for 'Credit card (automatic)'.
8. **Senior citizens churn at a higher rate.** Senior citizens churn at **41.7%**, compared to **23.6%** for non-senior customers — a 18.1% gap.
9. **Customers without a partner or dependents churn more.** Customers without a partner churn at **33.0%** vs **19.7%** with a partner (13.3% gap); customers without dependents churn at **31.3%** vs **15.5%** with dependents (15.8% gap).

## Recommended Business Actions

1. **Target month-to-month customers with retention offers or contract upgrade incentives** (e.g., discounted pricing for switching to a one- or two-year contract), given the 39.9% churn-rate gap between contract types.
2. **Promote or bundle tech support and online security add-ons**, particularly for customers currently without them, given churn gaps of 26.5% and 27.2% respectively.
3. **Strengthen early-lifecycle engagement (first 18 months)**, such as proactive onboarding check-ins or first-year loyalty incentives, since churned customers leave after an average of only 18.0 months.
4. **Review pricing and value perception for 'Fiber optic' internet customers and 'Electronic check' payers**, the segments with the highest observed churn rates (41.9% and 45.3% respectively).

## Data Limitations

- This is a **cross-sectional snapshot**, not a time series — it cannot show whether churn rates are rising, falling, or stable over time.
- After removing the `customerID` identifier, **22 rows** are exact duplicates of other rows across all remaining columns. They were kept as distinct customers per the dataset contract, but if any are true data-entry duplicates, churn-rate estimates could be marginally skewed.
- No information is available on **when** each customer signed up, external market conditions, competitor activity, or customer service interactions — all of which likely influence churn but aren't captured here.
- The dataset represents one snapshot from one telecom provider; findings may not generalize to other companies, regions, or time periods.

## Correlation vs. Causation

All relationships above are **correlations observed in historical data**, not proven causes of churn. For example, customers without tech support churn more, but this does not prove that adding tech support *causes* customers to stay — it may instead reflect that price-sensitive or less-engaged customers are both less likely to buy add-ons **and** more likely to churn for unrelated reasons (a confounding variable). Recommended actions above should be treated as hypotheses to validate (e.g., via A/B tests or controlled retention campaigns), not guaranteed fixes.
