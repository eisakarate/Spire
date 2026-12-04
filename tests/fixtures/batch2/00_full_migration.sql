-- Full migration: 01-06 concatenated (9 events). Keep in sync with the individual files.
-- >>> 01_drop_loyaltytier.sql
ALTER TABLE dbo.Customers DROP COLUMN LoyaltyTier;
GO
-- >>> 02_customercode_to_int.sql
ALTER TABLE dbo.Customers ALTER COLUMN CustomerCode INT NOT NULL;
GO
-- >>> 03_rename_status.sql
EXEC sp_rename N'[dbo].[Orders].[Status]', N'OrderStatus', N'COLUMN';
GO
-- >>> 04_schemabound_lock.sql
ALTER TABLE dbo.Orders ALTER COLUMN SubTotal DECIMAL(18,2) NOT NULL;
GO
ALTER TABLE dbo.Orders DROP COLUMN OrderDate;
GO
-- >>> 05_misc.sql
ALTER TABLE dbo.Customers ALTER COLUMN Email VARCHAR(200) NOT NULL;
GO
ALTER TABLE dbo.Orders DROP CONSTRAINT FK_Orders_Customers;
GO
ALTER PROCEDURE dbo.usp_SearchCustomers @NamePattern NVARCHAR(100) AS
    SELECT CustomerId, FullName, Email, CreatedAt FROM dbo.Customers WHERE FullName LIKE @NamePattern;
GO
-- >>> 06_status_to_int.sql
ALTER TABLE dbo.Orders ALTER COLUMN Status INT;
GO
