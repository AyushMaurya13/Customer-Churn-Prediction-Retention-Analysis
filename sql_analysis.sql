-- 1. Identify high-risk customer segments based on contract type and support tickets
SELECT 
    Contract_Type,
    AVG(Support_Tickets) AS Avg_Support_Tickets,
    COUNT(CustomerID) AS Total_Customers,
    SUM(Churn) AS Churned_Customers,
    (SUM(Churn) * 100.0 / COUNT(CustomerID)) AS Churn_Rate
FROM 
    customer_data
GROUP BY 
    Contract_Type
ORDER BY 
    Churn_Rate DESC;


-- 2. Analyze the impact of payment delays on churn
SELECT 
    CASE 
        WHEN Payment_Delay_Days = 0 THEN 'No Delay'
        WHEN Payment_Delay_Days BETWEEN 1 AND 15 THEN '1-15 Days'
        WHEN Payment_Delay_Days > 15 THEN '15+ Days'
    END AS Delay_Category,
    COUNT(CustomerID) AS Total_Customers,
    (SUM(Churn) * 100.0 / COUNT(CustomerID)) AS Churn_Rate
FROM 
    customer_data
GROUP BY 
    CASE 
        WHEN Payment_Delay_Days = 0 THEN 'No Delay'
        WHEN Payment_Delay_Days BETWEEN 1 AND 15 THEN '1-15 Days'
        WHEN Payment_Delay_Days > 15 THEN '15+ Days'
    END
ORDER BY 
    Churn_Rate DESC;


-- 3. Calculate Average Customer Lifetime Value (CLV) for retained vs. churned customers
SELECT 
    CASE WHEN Churn = 1 THEN 'Churned' ELSE 'Retained' END AS Customer_Status,
    AVG(CLV) AS Average_CLV,
    AVG(Tenure_Months) AS Average_Tenure
FROM 
    customer_data
GROUP BY 
    Churn;


-- 4. Target the top 15% most valuable customers at risk for proactive retention (Simulated via SQL)
-- Assuming we have a Churn_Probability column from our ML model predictions
SELECT 
    CustomerID,
    CLV,
    Tenure_Months,
    Churn_Probability
FROM 
    customer_data
WHERE 
    Churn = 0 
ORDER BY 
    Churn_Probability DESC, CLV DESC
LIMIT 1500; -- 15% of 10,000 customer base
