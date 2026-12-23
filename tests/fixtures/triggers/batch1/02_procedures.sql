CREATE PROCEDURE dbo.usp_PostAmount
    @LedgerId INT
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE a
    SET a.Amount = l.Amount
    FROM dbo.TableA AS a
    JOIN dbo.Ledger AS l ON l.AId = a.Id
    WHERE l.Id = @LedgerId;
END;
GO
CREATE PROCEDURE dbo.usp_PostStatus
    @LedgerId INT
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE a
    SET a.Status = CASE WHEN l.Amount > 0 THEN 'Posted' ELSE 'Void' END
    FROM dbo.TableA AS a
    JOIN dbo.Ledger AS l ON l.AId = a.Id
    WHERE l.Id = @LedgerId;
END;
GO
CREATE PROCEDURE dbo.usp_SyncStage
    @Code VARCHAR(20)
AS
BEGIN
    SET NOCOUNT ON;
    INSERT INTO dbo.TableStage (Code) VALUES (@Code);
END;
GO
CREATE PROCEDURE dbo.usp_ManualSync
AS
BEGIN
    SET NOCOUNT ON;
    EXEC dbo.usp_SyncStage @Code = 'MANUAL';
END;
GO
