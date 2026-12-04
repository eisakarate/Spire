"""T-SQL parser tests (PLAN.md §8.3-A).

M0: ``TestSqlglotContract`` pins how sqlglot (pyproject pins the version) parses every T-SQL construct the
parser relies on — both the ones handled natively and the ones that need Spire's own fallbacks. A sqlglot
upgrade that changes any of these shapes fails here first, before lineage silently degrades.

Groups B–M (batching, identifiers, catalog, alias resolution, ...) are added from M1 onward.
"""

from __future__ import annotations

import pytest
import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel


def parse(sql: str) -> list[exp.Expression | None]:
    return sqlglot.parse(sql, read="tsql", error_level=ErrorLevel.IGNORE)


def parse_one(sql: str) -> exp.Expression:
    stmts = parse(sql)
    assert stmts and stmts[0] is not None
    return stmts[0]


def raises_strict(sql: str) -> bool:
    try:
        sqlglot.parse(sql, read="tsql", error_level=ErrorLevel.RAISE)
        return False
    except sqlglot.errors.ParseError:
        return True


class TestSqlglotContract:
    def test_pinned_version(self):
        assert sqlglot.__version__ == "30.37.0", "update TestSqlglotContract when bumping sqlglot"

    # ---------------------------------------------------------------- natively supported
    def test_inline_tvf(self):
        s = parse_one("""CREATE FUNCTION [dbo].[fn_T] (@Code VARCHAR(20)) RETURNS TABLE AS
RETURN (SELECT o.OrderId, o.SubTotal AS OrderTotal FROM dbo.Orders AS o WHERE o.Status <> 'Closed')""")
        assert isinstance(s, exp.Create) and s.args["kind"] == "FUNCTION"
        assert isinstance(s.this, exp.UserDefinedFunction)
        assert isinstance(s.expression, exp.Return) and isinstance(s.expression.this, exp.Subquery)
        params = s.this.expressions
        assert params[0].this.this.this == "Code" and params[0].args["kind"].this == exp.DataType.Type.VARCHAR

    def test_view_with_schemabinding(self):
        s = parse_one("CREATE VIEW dbo.vw_X WITH SCHEMABINDING AS SELECT o.OrderId FROM dbo.Orders AS o")
        props = [p for p in s.args["properties"].expressions if isinstance(p, exp.ViewAttributeProperty)]
        assert [p.this for p in props] == ["SCHEMABINDING"]

    def test_cross_apply_tvf_call(self):
        s = parse_one("SELECT f.OrderTotal FROM dbo.Customers AS c CROSS APPLY dbo.fn_T(c.CustomerCode) AS f")
        lat = s.args["joins"][0].this
        assert isinstance(lat, exp.Lateral) and lat.args["cross_apply"] is True
        assert lat.alias == "f"
        call = lat.this
        assert isinstance(call, exp.Dot) and call.this.this == "dbo"
        assert isinstance(call.expression, exp.Anonymous) and call.expression.this == "fn_T"
        assert call.expression.expressions[0].sql() == "c.CustomerCode"

    def test_outer_apply_subquery(self):
        s = parse_one("SELECT ship.Last FROM dbo.Customers AS c OUTER APPLY "
                      "(SELECT MAX(s.ShippedAt) AS Last FROM dbo.Shipments AS s WHERE s.CustomerId = c.CustomerId) AS ship")
        lat = s.args["joins"][0].this
        assert isinstance(lat, exp.Lateral) and lat.args["cross_apply"] is False
        assert isinstance(lat.this, exp.Subquery) and lat.alias == "ship"

    def test_tvf_in_from(self):
        s = parse_one("SELECT sm.CustomerId FROM dbo.fn_M(@Since) AS sm")
        t = s.args["from_"].this
        assert isinstance(t, exp.Table) and isinstance(t.this, exp.Anonymous) and t.this.this == "fn_M"
        assert t.db == "dbo" and t.alias == "sm"

    def test_scalar_udf_call_is_dot_anonymous(self):
        s = parse_one("SELECT dbo.fn_X(o.CustomerId) AS d FROM dbo.Orders AS o")
        call = s.expressions[0].this
        assert isinstance(call, exp.Dot) and isinstance(call.expression, exp.Anonymous)
        assert (call.this.this, call.expression.this) == ("dbo", "fn_X")

    def test_computed_columns(self):
        s = parse_one("ALTER TABLE dbo.Orders ADD NetAmount AS (SubTotal * (1 - dbo.fn_X(CustomerId)))")
        cdef = s.args["actions"][0]
        cc = cdef.args["constraints"][0].args["kind"]
        assert isinstance(cc, exp.ComputedColumnConstraint) and cc.args.get("persisted") is False
        t = parse_one("CREATE TABLE dbo.T (A INT, B AS (A * 2) PERSISTED)")
        cc2 = t.this.expressions[1].args["constraints"][0].args["kind"]
        assert isinstance(cc2, exp.ComputedColumnConstraint) and cc2.args["persisted"] is True

    @pytest.mark.parametrize(("suffix", "allow_null"), [(" NOT NULL", False), (" NULL", True), ("", None)])
    def test_alter_column_nullability(self, suffix, allow_null):
        a = parse_one(f"ALTER TABLE dbo.Orders ALTER COLUMN Status INT{suffix}").args["actions"][0]
        assert isinstance(a, exp.AlterColumn) and a.args["dtype"].this == exp.DataType.Type.INT
        assert a.args.get("allow_null") is allow_null  # None => implicit_nullability_change

    def test_drop_column_and_constraint(self):
        d = parse_one("ALTER TABLE dbo.Customers DROP COLUMN LoyaltyTier").args["actions"][0]
        assert isinstance(d, exp.Drop) and d.args["kind"] == "COLUMN" and d.args["tables"][0].name == "LoyaltyTier"
        c = parse_one("ALTER TABLE dbo.Orders DROP CONSTRAINT FK_Orders_Customers").args["actions"][0]
        assert c.args["kind"] == "CONSTRAINT" and c.args["tables"][0].name == "FK_Orders_Customers"

    def test_sp_rename(self):
        s = parse_one("EXEC sp_rename N'[dbo].[Orders].[Status]', N'OrderStatus', N'COLUMN'")
        assert isinstance(s, exp.Execute) and s.this.name == "sp_rename"
        assert [a.this for a in s.expressions] == ["[dbo].[Orders].[Status]", "OrderStatus", "COLUMN"]

    def test_exec_return_status_named_args_output(self):
        s = parse_one("EXEC @rc = dbo.usp_P @Status = 'Open', @LastStatus = @last OUTPUT")
        assert isinstance(s, exp.Execute) and s.this.name == "usp_P" and s.this.db == "dbo"
        assert s.args["return_status"].this.this == "rc"
        first, second = s.expressions
        assert isinstance(first, exp.EQ) and first.this.this.this == "Status"
        # quirk: OUTPUT is parsed as an alias wrapping the named argument
        assert isinstance(second, exp.Alias) and second.alias.upper() == "OUTPUT"

    def test_execute_three_part_name(self):
        s = parse_one("EXECUTE SpireSales.dbo.usp_R")
        assert (s.this.catalog, s.this.db, s.this.name) == ("SpireSales", "dbo", "usp_R")

    def test_sp_executesql_and_exec_parenthesized(self):
        assert isinstance(parse_one("EXEC sp_executesql @sql, N'@p INT', @p = @x"), exp.ExecuteSql)
        e = parse_one("EXEC (@sql)")
        assert isinstance(e, exp.Execute) and isinstance(e.this, exp.Subquery)

    def test_update_alias_from(self):
        s = parse_one("UPDATE o SET o.Status = 'Shipped' FROM dbo.Orders o JOIN dbo.Shipments s ON s.OrderId = o.OrderId")
        assert isinstance(s, exp.Update) and s.this.name == "o"  # target is the alias...
        src = s.args["from_"].this
        assert (src.db, src.name, src.alias) == ("dbo", "Orders", "o")  # ...resolved via FROM

    def test_delete_alias_from(self):
        s = parse_one("DELETE o FROM dbo.Orders o WHERE o.Status = 'x'")
        assert isinstance(s, exp.Delete) and s.args["tables"][0].name == "o" and s.this.alias == "o"

    def test_merge(self):
        s = parse_one("MERGE dbo.Orders AS tgt USING dbo.Staging AS src ON tgt.OrderId = src.OrderId "
                      "WHEN MATCHED THEN UPDATE SET tgt.Status = src.Status;")
        assert isinstance(s, exp.Merge) and s.this.alias == "tgt" and s.args["using"].alias == "src"

    def test_multi_cte_on_update(self):
        s = parse_one("WITH A AS (SELECT o.OrderId, o.Status AS Cur FROM dbo.Orders AS o), "
                      "B AS (SELECT a.OrderId, a.Cur FROM A AS a) "
                      "UPDATE os SET os.CurrentStatus = b.Cur FROM dbo.OrderSummary AS os JOIN B b ON b.OrderId = os.OrderId")
        assert isinstance(s, exp.Update)
        assert [c.alias for c in s.args["with_"].expressions] == ["A", "B"]

    def test_select_into_temp(self):
        s = parse_one("SELECT o.OrderId INTO #TempOrders FROM dbo.Orders AS o")
        into = s.args["into"].this
        assert into.name == "TempOrders" and into.this.args.get("temporary") is True

    def test_declare_table_variable(self):
        s = parse_one("DECLARE @Processed TABLE (OrderId INT, NetTotal DECIMAL(18,2))")
        item = s.expressions[0]
        assert isinstance(s, exp.Declare) and isinstance(item.args["kind"], exp.Schema)
        assert [c.name for c in item.args["kind"].expressions] == ["OrderId", "NetTotal"]

    def test_create_procedure_params_and_output(self):
        s = parse_one("CREATE PROCEDURE dbo.usp_P @Status VARCHAR(20), @LastStatus VARCHAR(20) OUTPUT AS "
                      "BEGIN SELECT o.OrderId FROM dbo.Orders AS o WHERE o.Status = @Status; END")
        assert isinstance(s.this, exp.StoredProcedure) and s.args["kind"] == "PROCEDURE"
        p1, p2 = s.this.expressions
        assert p1.args.get("output") is None and p2.args.get("output")
        assert isinstance(s.expression, exp.Block)

    def test_create_index_include(self):
        s = parse_one("CREATE NONCLUSTERED INDEX IX_O ON dbo.Orders (CustomerId, OrderDate) INCLUDE (Status)")
        params = s.this.args["params"]
        assert [c.this.name for c in params.args["columns"]] == ["CustomerId", "OrderDate"]
        assert [i.name for i in params.args["include"]] == ["Status"]

    def test_identifier_line_metadata(self):
        s = parse_one("SELECT o.Status\nFROM dbo.Orders AS o\nWHERE o.Status = 'x'")
        lines = [c.this.meta["line"] for c in s.find_all(exp.Column)]
        assert sorted(lines) == [1, 3]

    # ---------------------------------------------------------------- known gaps -> Spire fallbacks
    def test_gap_scalar_udf_begin_end_body_is_mis_split(self):
        """Fallback: procedures/functions.py split BEGIN…END bodies themselves and parse statement by statement."""
        sql = """CREATE FUNCTION dbo.fn_X (@CustomerId INT) RETURNS DECIMAL(5,4) WITH SCHEMABINDING AS
BEGIN
    DECLARE @Tier TINYINT;
    SELECT @Tier = c.LoyaltyTier FROM dbo.Customers AS c WHERE c.CustomerId = @CustomerId;
    RETURN CASE @Tier WHEN 3 THEN 0.15 ELSE 0 END;
END"""
        assert raises_strict(sql)
        assert len(parse(sql)) > 1  # body leaks into separate top-level statements

    def test_multi_statement_tvf_header_kept_but_body_mis_split(self):
        """Header (RETURNS @Result TABLE(...)) is usable from sqlglot; the BEGIN…END body is not:
        only the first statement attaches, the rest leak out. Fallback: functions.py splits the body itself."""
        sql = """CREATE FUNCTION dbo.fn_M (@FromDate DATE) RETURNS @Result TABLE (CustomerId INT, LastStatus VARCHAR(20)) AS
BEGIN
    INSERT INTO @Result (CustomerId) SELECT o.CustomerId FROM dbo.Orders AS o;
    UPDATE @Result SET LastStatus = 'x';
    RETURN;
END"""
        stmts = parse(sql)
        rp = next(p for p in stmts[0].args["properties"].expressions if isinstance(p, exp.ReturnsProperty))
        assert rp.args["is_table"] is True and rp.args["table"].this.this == "Result"
        assert [c.name for c in rp.this.expressions] == ["CustomerId", "LastStatus"]
        assert isinstance(stmts[0].expression, exp.Insert)           # first body statement only
        assert isinstance(stmts[1], exp.Update) and len(stmts) > 2   # the rest leak to top level

    @pytest.mark.parametrize("sql", [
        "CREATE SYNONYM dbo.syn_Orders FOR SpireSales.dbo.Orders",
        "CREATE TRIGGER dbo.trg_X ON dbo.Orders AFTER UPDATE AS BEGIN IF UPDATE(Status) "
        "INSERT INTO dbo.AuditLog (Msg) SELECT i.Status FROM inserted AS i END",
        "BEGIN TRY EXEC dbo.usp_A; END TRY BEGIN CATCH SELECT 1; END CATCH",
    ])
    def test_gap_falls_back_to_command(self, sql):
        """Fallback: catalog.py (synonyms), triggers header parser, and the body splitter (TRY/CATCH)."""
        assert isinstance(parse(sql)[0], exp.Command)

    def test_gap_insert_exec_partial(self):
        """Fallback: procedures.py recognises INSERT … EXEC by token pattern."""
        sql = "INSERT INTO #Batch EXEC dbo.usp_G @Status = @Status"
        assert raises_strict(sql)
        ins = parse(sql)[0]
        assert isinstance(ins, exp.Insert) and ins.expression is None

    def test_gap_output_into_target_lost(self):
        """Fallback: lineage.py recovers the OUTPUT … INTO target table from tokens."""
        sql = "UPDATE dbo.Orders SET Status = 'X' OUTPUT inserted.Status INTO dbo.AuditLog (A) WHERE OrderId = 1"
        assert raises_strict(sql)
        ret = parse(sql)[0].args["returning"]
        assert ret.args["into"].sql() != "dbo.AuditLog"
