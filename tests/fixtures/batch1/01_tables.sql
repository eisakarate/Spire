CREATE DATABASE SpireSales;
GO
USE SpireSales;
GO
CREATE TABLE dbo.Customers (
    CustomerId   INT IDENTITY(1,1) NOT NULL CONSTRAINT PK_Customers PRIMARY KEY,
    CustomerCode VARCHAR(20)   NOT NULL,
    FullName     NVARCHAR(100) NOT NULL,
    Email        VARCHAR(200)  NULL,
    LoyaltyTier  TINYINT       NOT NULL CONSTRAINT DF_Customers_LoyaltyTier DEFAULT (0),
    CreatedAt    DATETIME2(0)  NOT NULL CONSTRAINT DF_Customers_CreatedAt DEFAULT (SYSUTCDATETIME())
);
GO
CREATE TABLE [dbo].[Orders] (
    [OrderId]    INT IDENTITY(1,1) NOT NULL CONSTRAINT [PK_Orders] PRIMARY KEY,
    [CustomerId] INT           NOT NULL,
    [OrderDate]  DATETIME2(0)  NOT NULL CONSTRAINT [DF_Orders_OrderDate] DEFAULT (SYSUTCDATETIME()),
    [Status]     VARCHAR(20)   NOT NULL CONSTRAINT [DF_Orders_Status] DEFAULT ('Open'),
    [SubTotal]   DECIMAL(12,2) NOT NULL CONSTRAINT [DF_Orders_SubTotal] DEFAULT (0),
    CONSTRAINT [FK_Orders_Customers] FOREIGN KEY ([CustomerId]) REFERENCES [dbo].[Customers]([CustomerId])
);
GO
CREATE TABLE OrderItems (                       -- schema omitted -> dbo
    OrderItemId INT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    OrderId     INT NOT NULL REFERENCES dbo.Orders(OrderId),   -- unnamed inline FK
    Sku         VARCHAR(40)   NOT NULL,
    Quantity    INT           NOT NULL CONSTRAINT CK_OrderItems_Qty CHECK (Quantity > 0),
    UnitPrice   DECIMAL(12,2) NOT NULL
);
GO
CREATE TABLE SpireSales.dbo.AuditLog (          -- 3-part name, local db
    AuditId    BIGINT IDENTITY(1,1) NOT NULL PRIMARY KEY,
    EntityName SYSNAME       NOT NULL,
    EntityId   INT           NOT NULL,
    ChangeNote NVARCHAR(400) NULL,
    LoggedAt   DATETIME2(0)  NOT NULL DEFAULT (SYSUTCDATETIME())  -- unnamed default
);
GO
CREATE TABLE dbo.Shipments (
    ShipmentId INT IDENTITY(1,1) NOT NULL CONSTRAINT PK_Shipments PRIMARY KEY,
    OrderId    INT NOT NULL CONSTRAINT FK_Shipments_Orders REFERENCES dbo.Orders(OrderId),
    Carrier    VARCHAR(40)  NOT NULL,
    ShippedAt  DATETIME2(0) NULL
);
GO
CREATE TABLE dbo.OrderSummary (                 -- staging table between procs (data-flow)
    OrderId       INT NOT NULL CONSTRAINT PK_OrderSummary PRIMARY KEY,
    CustomerId    INT NOT NULL,
    CurrentStatus VARCHAR(20) NOT NULL,
    StatusRank    INT NOT NULL,
    SummarizedAt  DATETIME2(0) NOT NULL CONSTRAINT DF_OrderSummary_SummarizedAt DEFAULT (SYSUTCDATETIME())
);
GO
CREATE TABLE dbo.OrderArchive (                 -- target of positional INSERT ... SELECT *
    OrderId    INT NOT NULL CONSTRAINT PK_OrderArchive PRIMARY KEY,
    CustomerId INT NOT NULL,
    OrderDate  DATETIME2(0) NOT NULL,
    Status     VARCHAR(20) NOT NULL,
    SubTotal   DECIMAL(12,2) NOT NULL,
    NetAmount  DECIMAL(18,6) NULL
);
GO
/* this block comment contains
GO
and must not split the batch */
