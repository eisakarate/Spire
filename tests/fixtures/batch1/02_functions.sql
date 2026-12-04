CREATE FUNCTION dbo.fn_GetCustomerTierDiscount (@CustomerId INT)
RETURNS DECIMAL(5,4)
WITH SCHEMABINDING
AS
BEGIN
    DECLARE @Tier TINYINT;
    SELECT @Tier = c.LoyaltyTier FROM dbo.Customers AS c WHERE c.CustomerId = @CustomerId;
    RETURN CASE @Tier WHEN 3 THEN 0.15 WHEN 2 THEN 0.10 WHEN 1 THEN 0.05 ELSE 0 END;
END;
GO
ALTER TABLE dbo.Orders ADD NetAmount AS (SubTotal * (1 - dbo.fn_GetCustomerTierDiscount(CustomerId)));
GO
ALTER TABLE dbo.Orders ADD CONSTRAINT CK_Orders_DiscountCap
    CHECK (dbo.fn_GetCustomerTierDiscount(CustomerId) <= 0.25);
GO
CREATE FUNCTION [dbo].[fn_GetActiveOrdersByCustomer] (@CustomerCode VARCHAR(20))
RETURNS TABLE
AS
RETURN (
    SELECT o.OrderId, o.OrderDate, o.Status, o.SubTotal AS OrderTotal
    FROM dbo.Orders AS o
    JOIN dbo.Customers AS c ON c.CustomerId = o.CustomerId
    WHERE c.CustomerCode = @CustomerCode AND o.Status <> 'Closed'
);
GO
CREATE FUNCTION dbo.fn_BuildOrderSummary (@FromDate DATE)
RETURNS @Result TABLE (CustomerId INT PRIMARY KEY, OrderCount INT,
                       GrossTotal DECIMAL(18,2), LastStatus VARCHAR(20))
AS
BEGIN
    INSERT INTO @Result (CustomerId, OrderCount, GrossTotal)
    SELECT o.CustomerId, COUNT(DISTINCT o.OrderId), SUM(oi.Quantity * oi.UnitPrice)
    FROM dbo.Orders AS o
    JOIN dbo.OrderItems AS oi ON oi.OrderId = o.OrderId
    WHERE o.OrderDate >= @FromDate
    GROUP BY o.CustomerId;

    UPDATE r SET r.LastStatus = x.Status
    FROM @Result AS r
    CROSS APPLY (SELECT TOP (1) o2.Status FROM dbo.Orders AS o2
                 WHERE o2.CustomerId = r.CustomerId ORDER BY o2.OrderDate DESC) AS x;
    RETURN;
END;
GO
