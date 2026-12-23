-- t04 (PLAN.md §8.5): AFTER trigger, update guard and mixed write ops
EXEC sp_rename N'dbo.Ledger.Amount', N'PostedAmount', N'COLUMN';
GO
