-- t02 (PLAN.md §8.5): trigger → stored procedure → trigger
EXEC sp_rename N'dbo.TableRoot.Code', N'RootCode', N'COLUMN';
GO
