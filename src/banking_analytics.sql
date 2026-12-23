--Banking portfolio overview
SELECT
    COUNT(*) AS total_customers,
    SUM(`default`) AS defaulted_customers,
    COUNT(*) - SUM(`default`) AS non_defaulted,
    ROUND(AVG(`default`) * 100, 2) AS default_rate,
    ROUND(AVG(credit_limit), 2) AS avg_credit_limit,
    SUM(credit_limit) AS total_credit_limit
FROM credit_customers;

--Repayment risk analysis
SELECT
    pay_1 AS repayment_status,
    COUNT(*) AS total_customers,
    SUM(`default`) AS defaulted_customers,
    ROUND(AVG(`default`) * 100, 2) AS default_rate
FROM credit_customers
GROUP BY pay_1
ORDER BY default_rate DESC;
--Credit limit segmentation
SELECT
    CASE
        WHEN credit_limit < 50000 THEN 'Low'
        WHEN credit_limit < 200000 THEN 'Medium'
        WHEN credit_limit < 500000 THEN 'High'
        ELSE 'Premium'
    END AS credit_segment,

    COUNT(*) AS total_customers,
    SUM(`default`) AS defaulted_customers,
    ROUND(AVG(`default`) * 100, 2) AS default_rate

FROM credit_customers
GROUP BY credit_segment
ORDER BY default_rate DESC;
--Customer risk segmentation

SELECT
    CASE
        WHEN pay_1 >= 2 THEN 'High Risk'
        WHEN pay_1 = 1 THEN 'Medium Risk'
        ELSE 'Low Risk'
    END AS risk_category,

    COUNT(*) AS total_customers,
    SUM(`default`) AS defaulted_customers,
    ROUND(AVG(`default`) * 100, 2) AS default_rate

FROM credit_customers
GROUP BY risk_category
ORDER BY default_rate DESC;
--Credit utilization analysis

SELECT
    id,
    credit_limit,
    bill_amt1 AS latest_bill,
    ROUND(
        bill_amt1 / NULLIF(credit_limit, 0) * 100,
        2
    ) AS utilization_percentage,
    `default` AS historical_default
FROM credit_customers
WHERE credit_limit > 0
ORDER BY utilization_percentage DESC
LIMIT 20;
--Advanced SQL using CTE and window functions

WITH customer_analysis AS (
    SELECT
        id,
        credit_limit,
        pay_1,
        bill_amt1,
        ROUND(
            bill_amt1 / NULLIF(credit_limit, 0) * 100,
            2
        ) AS utilization
    FROM credit_customers
    WHERE credit_limit > 0
      AND pay_1 >= 2
)

SELECT
    *,
    DENSE_RANK() OVER (
        ORDER BY utilization DESC
    ) AS utilization_rank
FROM customer_analysis
ORDER BY utilization_rank, id
LIMIT 20;