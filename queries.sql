-- RetailPulse MySQL queries. Load data/sample_orders.csv into:
--   CREATE TABLE orders (
--     order_id VARCHAR(20) PRIMARY KEY, order_date DATETIME, customer_id VARCHAR(20),
--     city VARCHAR(50), category VARCHAR(40), quantity INT, unit_price_inr FLOAT,
--     discount_pct FLOAT, channel VARCHAR(20), revenue_inr FLOAT);

-- 1) Monthly revenue, orders, AOV and month-over-month growth
SELECT DATE_FORMAT(order_date, '%Y-%m') AS month,
       COUNT(*) AS orders,
       ROUND(SUM(revenue_inr)) AS revenue_inr,
       ROUND(AVG(revenue_inr)) AS avg_order_value,
       ROUND(100 * (SUM(revenue_inr) / LAG(SUM(revenue_inr)) OVER
             (ORDER BY DATE_FORMAT(order_date, '%Y-%m')) - 1), 1) AS revenue_mom_pct
FROM orders
GROUP BY month ORDER BY month;

-- 2) Category performance and revenue share
SELECT category, COUNT(*) AS orders, ROUND(SUM(revenue_inr)) AS revenue_inr,
       ROUND(100 * SUM(revenue_inr) / SUM(SUM(revenue_inr)) OVER (), 1) AS revenue_share_pct
FROM orders GROUP BY category ORDER BY revenue_inr DESC;

-- 3) RFM base table: recency, frequency, monetary per customer
SELECT customer_id,
       DATEDIFF((SELECT MAX(order_date) FROM orders), MAX(order_date)) AS recency_days,
       COUNT(*) AS frequency,
       ROUND(SUM(revenue_inr)) AS monetary_inr
FROM orders
GROUP BY customer_id
ORDER BY monetary_inr DESC;

-- 4) Repeat vs one-time customers: count and revenue share
WITH cust AS (
  SELECT customer_id, COUNT(*) AS n_orders, SUM(revenue_inr) AS spend
  FROM orders GROUP BY customer_id)
SELECT CASE WHEN n_orders > 1 THEN 'Repeat' ELSE 'One-time' END AS customer_type,
       COUNT(*) AS customers, ROUND(SUM(spend)) AS revenue_inr,
       ROUND(100 * SUM(spend) / SUM(SUM(spend)) OVER (), 1) AS revenue_share_pct
FROM cust GROUP BY customer_type;

-- 5) Top 10 customers by lifetime spend
SELECT customer_id, city, COUNT(*) AS orders, ROUND(SUM(revenue_inr)) AS lifetime_spend_inr
FROM orders GROUP BY customer_id, city
ORDER BY lifetime_spend_inr DESC LIMIT 10;

-- 6) City leaderboard
SELECT city, COUNT(DISTINCT customer_id) AS customers, COUNT(*) AS orders,
       ROUND(SUM(revenue_inr)) AS revenue_inr
FROM orders GROUP BY city ORDER BY revenue_inr DESC;
