CREATE VIEW dbo.vw_OrderFinancials
WITH SCHEMABINDING
AS
SELECT o.OrderId, o.CustomerId, o.OrderDate, o.SubTotal,
       dbo.fn_GetCustomerTierDiscount(o.CustomerId)                    AS DiscountRate,
       o.SubTotal * (1 - dbo.fn_GetCustomerTierDiscount(o.CustomerId)) AS NetTotal
FROM dbo.Orders AS o;
GO
CREATE VIEW [dbo].[vw_CustomerDirectory]
AS
SELECT * FROM [dbo].[Customers];
GO
