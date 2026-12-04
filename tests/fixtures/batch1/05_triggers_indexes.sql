CREATE TRIGGER dbo.trg_Orders_StatusAudit
ON dbo.Orders
AFTER UPDATE
AS
BEGIN
    SET NOCOUNT ON;
    IF UPDATE(Status)
    BEGIN
        INSERT INTO dbo.AuditLog (EntityName, EntityId, ChangeNote)
        SELECT N'Orders', i.OrderId, CONCAT(d.Status, N' -> ', i.Status)
        FROM inserted AS i
        JOIN deleted  AS d ON d.OrderId = i.OrderId
        WHERE ISNULL(d.Status, '') <> ISNULL(i.Status, '');
    END
END;
GO
CREATE NONCLUSTERED INDEX IX_Orders_CustomerId_OrderDate ON dbo.Orders (CustomerId, OrderDate) INCLUDE (Status);
GO
