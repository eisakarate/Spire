CREATE PROCEDURE dbo.usp_RunNightlyOrderEtl
    @Since DATE
AS
BEGIN
    SET NOCOUNT ON;
    DECLARE @Processed TABLE (OrderId INT, NetTotal DECIMAL(18,2));
    CREATE TABLE #Staging (CustomerId INT, CustomerCode VARCHAR(20), OrderId INT,
                           OrderTotal DECIMAL(12,2), DiscountRate DECIMAL(5,4));

    INSERT INTO #Staging (CustomerId, CustomerCode, OrderId, OrderTotal, DiscountRate)
    SELECT c.CustomerId, c.CustomerCode, f.OrderId, f.OrderTotal, v.DiscountRate
    FROM dbo.Customers AS c
    CROSS APPLY dbo.fn_GetActiveOrdersByCustomer(c.CustomerCode) AS f
    JOIN dbo.vw_OrderFinancials AS v ON v.OrderId = f.OrderId
    WHERE f.OrderDate >= @Since;

    INSERT INTO @Processed (OrderId, NetTotal)
    SELECT s.OrderId, s.OrderTotal * (1 - s.DiscountRate) FROM #Staging AS s;

    UPDATE o SET o.Status = 'Archived'
    FROM dbo.Orders AS o JOIN @Processed AS p ON p.OrderId = o.OrderId
    WHERE o.Status = 'Shipped';

    INSERT INTO dbo.AuditLog (EntityName, EntityId, ChangeNote)
    SELECT 'CustomerSummary', sm.CustomerId, CONCAT(sm.OrderCount, ' orders, last=', sm.LastStatus)
    FROM dbo.fn_BuildOrderSummary(@Since) AS sm;

    DROP TABLE #Staging;
END;
GO
CREATE PROCEDURE dbo.usp_SearchCustomers
    @NamePattern NVARCHAR(100),
    @SortColumn  SYSNAME = N'FullName'
AS
BEGIN
    IF @SortColumn NOT IN (N'FullName', N'Email', N'CreatedAt')
        THROW 50001, 'Invalid sort column', 1;
    DECLARE @sql NVARCHAR(MAX) =
        N'SELECT CustomerId, FullName, Email FROM dbo.Customers WHERE FullName LIKE @p ORDER BY '
        + QUOTENAME(@SortColumn) + N';';
    EXEC sp_executesql @sql, N'@p NVARCHAR(100)', @p = @NamePattern;
END;
GO
