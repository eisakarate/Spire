ALTER TABLE dbo.Customers ALTER COLUMN Email VARCHAR(200) NOT NULL;
GO
ALTER TABLE dbo.Orders DROP CONSTRAINT FK_Orders_Customers;
GO
ALTER PROCEDURE dbo.usp_SearchCustomers @NamePattern NVARCHAR(100) AS
    SELECT CustomerId, FullName, Email, CreatedAt FROM dbo.Customers WHERE FullName LIKE @NamePattern;
GO
