-- Spire trigger-cascade fixture (PLAN.md §8.5): a schema of its own, separate from tests/fixtures/batch1.
CREATE TABLE dbo.TableA (
    Id     INT IDENTITY(1,1) PRIMARY KEY,
    Status VARCHAR(20)    NOT NULL,
    Amount DECIMAL(12, 2) NOT NULL
);
GO
CREATE TABLE dbo.TrackingTable (
    Id     INT IDENTITY(1,1) PRIMARY KEY,
    AId    INT         NOT NULL,
    Status VARCHAR(20) NOT NULL
);
GO
CREATE TABLE dbo.SummaryTable (
    Id     INT PRIMARY KEY,
    Status VARCHAR(20) NULL,
    Cnt    INT NOT NULL
);
GO
CREATE TABLE dbo.SummaryLog (
    Id        INT IDENTITY(1,1) PRIMARY KEY,
    SummaryId INT           NOT NULL,
    Note      NVARCHAR(100) NOT NULL
);
GO
CREATE TABLE dbo.AuditTable (
    Id   INT IDENTITY(1,1) PRIMARY KEY,
    AId  INT           NOT NULL,
    Note NVARCHAR(100) NULL
);
GO
CREATE TABLE dbo.AuditCounter (
    Id INT PRIMARY KEY,
    N  INT NOT NULL
);
GO
CREATE TABLE dbo.Ledger (
    Id     INT PRIMARY KEY,
    AId    INT            NOT NULL,
    Amount DECIMAL(12, 2) NOT NULL
);
GO
CREATE TABLE dbo.TableRoot (
    Id   INT PRIMARY KEY,
    Code VARCHAR(20) NOT NULL
);
GO
CREATE TABLE dbo.TableStage (
    Id   INT IDENTITY(1,1) PRIMARY KEY,
    Code VARCHAR(20) NOT NULL
);
GO
CREATE TABLE dbo.TableLeaf (
    Id   INT PRIMARY KEY,
    Code VARCHAR(20) NULL
);
GO
CREATE TABLE dbo.LeafLog (
    Id     INT IDENTITY(1,1) PRIMARY KEY,
    LeafId INT         NOT NULL,
    Code   VARCHAR(20) NULL
);
GO
CREATE TABLE dbo.Inbox (
    Id         INT IDENTITY(1,1) PRIMARY KEY,
    Payload    VARCHAR(50) NOT NULL,
    ReceivedAt DATETIME2   NULL
);
GO
CREATE TABLE dbo.Outbox (
    Id      INT IDENTITY(1,1) PRIMARY KEY,
    InboxId INT         NULL,
    Payload VARCHAR(50) NOT NULL
);
GO
CREATE TABLE dbo.Ping (
    Id  INT PRIMARY KEY,
    Val INT NOT NULL
);
GO
CREATE TABLE dbo.Pong (
    Id  INT PRIMARY KEY,
    Val INT NOT NULL
);
GO
