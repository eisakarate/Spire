CREATE SYNONYM dbo.syn_Orders FOR SpireSales.dbo.Orders;          -- local -> resolves to dbo.orders
GO
CREATE SYNONYM dbo.syn_RemoteOrders FOR RemoteDB.dbo.Orders;      -- external -> unresolved
GO
CREATE PROCEDURE dbo.usp_WriteAuditEntry                           -- leaf callee
    @EntityName SYSNAME, @EntityId INT, @Note NVARCHAR(400)
AS
BEGIN
    INSERT INTO dbo.AuditLog (EntityName, EntityId, ChangeNote) VALUES (@EntityName, @EntityId, @Note);
END;
GO
CREATE PROCEDURE dbo.usp_GetOrdersByStatus                         -- result-set provider
    @Status VARCHAR(20)
AS
BEGIN
    SELECT o.OrderId, o.CustomerId, o.Status, o.SubTotal
    FROM dbo.Orders AS o
    WHERE o.Status = @Status;
END;
GO
CREATE PROCEDURE dbo.usp_ProcessOrderBatch                         -- middle of the chain
    @Status         VARCHAR(20),
    @LastStatus     VARCHAR(20) OUTPUT,
    @ProcessedCount INT         OUTPUT
AS
BEGIN
    SET NOCOUNT ON;
    CREATE TABLE #Batch (OrderId INT, CustomerId INT, Status VARCHAR(20), SubTotal DECIMAL(12,2));
    INSERT INTO #Batch EXEC dbo.usp_GetOrdersByStatus @Status = @Status;      -- positional result-set contract

    SELECT o.OrderId, o.CustomerId, o.Status, s.ShippedAt                     -- table aliases, AS optional
    INTO #TempOrders
    FROM #Batch AS b
    INNER JOIN dbo.Orders AS o ON o.OrderId = b.OrderId
    LEFT JOIN dbo.Shipments s ON s.OrderId = o.OrderId;

    INSERT INTO dbo.OrderSummary (OrderId, CustomerId, CurrentStatus, StatusRank)   -- temp -> persisted
    SELECT t.OrderId, t.CustomerId, t.Status, 1
    FROM #TempOrders AS t;

    UPDATE o SET o.Status = 'Shipped'                                          -- T-SQL UPDATE alias form
    FROM dbo.Orders o
    JOIN dbo.Shipments s ON s.OrderId = o.OrderId
    WHERE s.ShippedAt IS NOT NULL AND o.Status = @Status;

    SET @ProcessedCount = (SELECT COUNT(*) FROM #TempOrders);
    SELECT TOP (1) @LastStatus = t.Status FROM #TempOrders AS t ORDER BY t.OrderId DESC;   -- OUTPUT param lineage

    DECLARE @note NVARCHAR(400) = CONCAT(N'Processed status ', @Status);
    EXEC dbo.usp_WriteAuditEntry @EntityName = N'OrderBatch', @EntityId = @ProcessedCount, @Note = @note;
END;
GO
CREATE PROCEDURE dbo.usp_RefreshStatusRanking                      -- synonym + 2-level CTE column aliases
AS
BEGIN
    SET NOCOUNT ON;
    WITH RankedOrders AS (
        SELECT o.OrderId, o.CustomerId, o.Status AS CurrentStatus,
               ROW_NUMBER() OVER (PARTITION BY o.CustomerId ORDER BY o.OrderDate DESC) AS rn
        FROM dbo.syn_Orders AS o
    ),
    LatestStatus AS (
        SELECT r.OrderId, r.CustomerId, r.CurrentStatus, r.rn AS StatusRank
        FROM RankedOrders AS r
        WHERE r.rn <= 3
    )
    UPDATE os
    SET os.CurrentStatus = ls.CurrentStatus,
        os.StatusRank    = ls.StatusRank
    FROM dbo.OrderSummary AS os
    INNER JOIN LatestStatus ls ON ls.OrderId = os.OrderId
    WHERE ls.CurrentStatus <> 'Closed';
END;
GO
CREATE PROCEDURE dbo.usp_GetCustomerStatusReport                   -- reads the staging table (data-flow "Proc B")
    @CustomerId INT
AS
BEGIN
    SELECT c.FullName, sub.CurrentStatus, sub.StatusRank, ship.LastShippedAt
    FROM dbo.Customers AS c
    INNER JOIN (
        SELECT os.CustomerId, os.CurrentStatus, os.StatusRank
        FROM dbo.OrderSummary AS os
        WHERE os.StatusRank = 1
    ) AS sub ON sub.CustomerId = c.CustomerId
    OUTER APPLY (
        SELECT MAX(s.ShippedAt) AS LastShippedAt
        FROM dbo.Shipments AS s
        JOIN dbo.Orders AS o2 ON o2.OrderId = s.OrderId
        WHERE o2.CustomerId = c.CustomerId                         -- correlated outer alias
    ) AS ship
    WHERE c.CustomerId = @CustomerId;
END;
GO
CREATE PROCEDURE dbo.usp_RunNightlyBatch                           -- top of the chain
AS
BEGIN
    SET NOCOUNT ON;
    DECLARE @last VARCHAR(20), @cnt INT, @rc INT;
    BEGIN TRY
        EXEC @rc = dbo.usp_ProcessOrderBatch @Status = 'Open', @LastStatus = @last OUTPUT, @ProcessedCount = @cnt OUTPUT;
        EXECUTE SpireSales.dbo.usp_RefreshStatusRanking;
        IF @last = 'Shipped'
            EXEC dbo.usp_WriteAuditEntry N'NightlyBatch', @cnt, N'last order shipped';   -- positional args
    END TRY
    BEGIN CATCH
        DECLARE @err NVARCHAR(400) = ERROR_MESSAGE();
        EXEC dbo.usp_WriteAuditEntry N'NightlyBatch', -1, @err;
    END CATCH
END;
GO
CREATE PROCEDURE dbo.usp_ListCustomerDirectory                     -- wildcard result set over SELECT * view
AS
    SELECT * FROM dbo.vw_CustomerDirectory;
GO
CREATE PROCEDURE dbo.usp_ArchiveClosedOrders                       -- positional contracts
AS
BEGIN
    SET NOCOUNT ON;
    INSERT INTO dbo.OrderArchive                                   -- no column list
    SELECT * FROM dbo.Orders WHERE Status = 'Closed';
    DECLARE @n INT = @@ROWCOUNT;

    CREATE TABLE #Dir (CustomerId INT, CustomerCode VARCHAR(20), FullName NVARCHAR(100),
                       Email VARCHAR(200), LoyaltyTier TINYINT, CreatedAt DATETIME2(0));
    INSERT INTO #Dir EXEC dbo.usp_ListCustomerDirectory;           -- positional result-set contract
    EXEC dbo.usp_WriteAuditEntry N'Archive', @n, N'archived closed orders';
END;
GO
