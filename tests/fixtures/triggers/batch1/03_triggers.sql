-- Cross-event chain: UPDATE TableA → INSERT TrackingTable → UPDATE SummaryTable → INSERT SummaryLog
CREATE TRIGGER dbo.trg_A_AfterUpdate
ON dbo.TableA
AFTER UPDATE
AS
BEGIN
    SET NOCOUNT ON;
    IF UPDATE(Status)
    BEGIN
        INSERT INTO dbo.TrackingTable (AId, Status)
        SELECT i.Id, i.Status
        FROM inserted AS i;
    END
END;
GO
-- Cross-event chain: DELETE TableA → INSERT AuditTable → UPDATE AuditCounter
CREATE TRIGGER dbo.trg_A_AfterDelete
ON dbo.TableA
AFTER DELETE
AS
BEGIN
    SET NOCOUNT ON;
    INSERT INTO dbo.AuditTable (AId, Note)
    SELECT d.Id, d.Status
    FROM deleted AS d;
END;
GO
CREATE TRIGGER dbo.trg_Tracking_AfterInsert
ON dbo.TrackingTable
AFTER INSERT
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE s
    SET s.Status = i.Status,
        s.Cnt = s.Cnt + 1
    FROM dbo.SummaryTable AS s
    JOIN inserted AS i ON s.Id = i.AId;
END;
GO
-- Must not be reached by INSERT chains (op matching)
CREATE TRIGGER dbo.trg_Tracking_AfterDelete
ON dbo.TrackingTable
AFTER DELETE
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE c
    SET c.N = c.N - 1
    FROM dbo.AuditCounter AS c
    WHERE c.Id = 2;
END;
GO
-- FOR is a synonym of AFTER
CREATE TRIGGER dbo.trg_Summary_AfterUpdate
ON dbo.SummaryTable
FOR UPDATE
AS
BEGIN
    SET NOCOUNT ON;
    INSERT INTO dbo.SummaryLog (SummaryId, Note)
    SELECT i.Id, N'summary changed'
    FROM inserted AS i;
END;
GO
CREATE TRIGGER dbo.trg_Audit_AfterInsert
ON dbo.AuditTable
AFTER INSERT
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE dbo.AuditCounter SET N = N + 1 WHERE Id = 1;
END;
GO
-- Trigger → stored procedure → trigger
CREATE TRIGGER dbo.trg_Root
ON dbo.TableRoot
AFTER UPDATE
AS
BEGIN
    SET NOCOUNT ON;
    DECLARE @code VARCHAR(20);
    SELECT @code = i.Code FROM inserted AS i;
    EXEC dbo.usp_SyncStage @Code = @code;
END;
GO
CREATE TRIGGER dbo.trg_Stage_AfterInsert
ON dbo.TableStage
AFTER INSERT
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE l
    SET l.Code = i.Code
    FROM dbo.TableLeaf AS l
    JOIN inserted AS i ON l.Id = i.Id;
END;
GO
CREATE TRIGGER dbo.trg_Leaf_AfterUpdate
ON dbo.TableLeaf
AFTER UPDATE
AS
BEGIN
    SET NOCOUNT ON;
    INSERT INTO dbo.LeafLog (LeafId, Code)
    SELECT i.Id, i.Code
    FROM inserted AS i;
END;
GO
-- INSTEAD OF: replaces the INSERT; its own INSERT into Inbox fires the AFTER trigger, not itself
CREATE TRIGGER dbo.trg_Inbox_InsteadOfInsert
ON dbo.Inbox
INSTEAD OF INSERT
AS
BEGIN
    SET NOCOUNT ON;
    INSERT INTO dbo.Inbox (Payload)
    SELECT LTRIM(RTRIM(i.Payload))
    FROM inserted AS i;
    INSERT INTO dbo.Outbox (Payload)
    SELECT i.Payload
    FROM inserted AS i;
END;
GO
CREATE TRIGGER dbo.trg_Inbox_AfterInsert
ON dbo.Inbox
AFTER INSERT
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE b
    SET b.ReceivedAt = SYSUTCDATETIME()
    FROM dbo.Inbox AS b
    JOIN inserted AS i ON i.Id = b.Id;
END;
GO
-- Not T-SQL: accepted leniently (catalog warning non_tsql_trigger_timing), treated like INSTEAD OF
CREATE TRIGGER dbo.trg_Outbox_BeforeInsert
ON dbo.Outbox
BEFORE INSERT
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE dbo.AuditCounter SET N = N + 1 WHERE Id = 3;
END;
GO
-- Mutual recursion: Ping ↔ Pong
CREATE TRIGGER dbo.trg_Ping_AfterUpdate
ON dbo.Ping
AFTER UPDATE
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE p
    SET p.Val = i.Val
    FROM dbo.Pong AS p
    JOIN inserted AS i ON i.Id = p.Id;
END;
GO
CREATE TRIGGER dbo.trg_Pong_AfterUpdate
ON dbo.Pong
AFTER UPDATE
AS
BEGIN
    SET NOCOUNT ON;
    UPDATE p
    SET p.Val = i.Val
    FROM dbo.Ping AS p
    JOIN inserted AS i ON i.Id = p.Id;
END;
GO
