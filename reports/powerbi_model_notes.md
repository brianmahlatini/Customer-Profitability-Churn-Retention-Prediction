# Power BI Reporting Notes

Recommended report pages:

1. Executive Portfolio
   - Total customers
   - Total estimated profit
   - Average churn probability
   - Expected financial value of top retention actions

2. Retention Priority Queue
   - Customer ID
   - Segment
   - Churn probability
   - Estimated profit
   - Expected intervention value
   - Recommended action

3. Segment Profitability
   - High-value loyal
   - High-value at-risk
   - Low-value
   - Potentially unprofitable

4. Churn Drivers
   - Days since last purchase
   - Complaint count
   - Returns rate
   - Email engagement
   - NPS score

Suggested relationships:

- `customers.customer_id` 1:1 `customer_financials.customer_id`
- `customers.customer_id` 1:1 `customer_engagement.customer_id`
- `customers.customer_id` 1:1 `customer_service_quality.customer_id`
- `customers.customer_id` 1:1 `churn_scores.customer_id`

