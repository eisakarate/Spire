"""T-SQL parser tests (PLAN.md §8.3-A).

M0: ``TestSqlglotContract`` pins how sqlglot (pyproject pins the version) parses every T-SQL construct the
parser relies on — both the ones handled natively and the ones that need Spire's own fallbacks. A sqlglot
upgrade that changes any of these shapes fails here first, before lineage silently degrades.

M1: ``TestGoSplitting``, ``TestIdentifiers``, ``TestBatchHeader``, ``TestFlags`` (batching.py, identifiers.py,
lexer.py, flags.py). Groups C–M (catalog, alias resolution, ...) are added from M2 onward; M5 adds group M
(``TestBatch2Extractor``), ``TestTypeContacts`` (comparisons / assignments in lineage) and ``TestSqlTypes``.
"""

from __future__ import annotations

import pytest
import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel

from spire.sql.batching import SqlSourceFile, split_go_batches
from spire.sql.flags import FLAG_NAMES, detect_flags
from spire.sql.identifiers import (
    DatabaseContext,
    ObjectName,
    classify_local,
    column_id,
    from_dot,
    from_table,
    global_temp_id,
    local_relation_key,
    node_id,
    ocol_id,
    parse_object_name,
    split_parts,
    table_id,
)
from spire.sql.lexer import database_directives, lex, read_name, sniff_header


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


# ============================================================================================================
# B. Batching & identifiers (M1)
# ============================================================================================================


def _batches(fixtures_dir, rel):
    return split_go_batches(SqlSourceFile.read(fixtures_dir / rel))


class TestGoSplitting:
    def test_tables_fixture_batches_and_lines(self, fixtures_dir):
        res = _batches(fixtures_dir, "batch1/01_tables.sql")
        assert res.warnings == []
        # CREATE DATABASE, USE, 7 tables; the trailing comment-only batch (with GO inside) is dropped
        assert len(res.batches) == 9
        lines = (fixtures_dir / "batch1/01_tables.sql").read_text().split("\n")
        for b in res.batches:
            assert b.text.split("\n")[0] == lines[b.start_line - 1]
            assert b.text.split("\n")[-1] == lines[b.end_line - 1]
        orders = res.batches[3]
        assert orders.text.startswith("CREATE TABLE [dbo].[Orders]") and orders.start_line == 14

    def test_batch_count_per_fixture(self, fixtures_dir):
        counts = {f.name: len(_batches(fixtures_dir, f"batch1/{f.name}").batches)
                  for f in sorted((fixtures_dir / "batch1").glob("*.sql"))}
        assert counts == {"01_tables.sql": 9, "02_functions.sql": 5, "03_views.sql": 2,
                          "04_procedures.sql": 2, "05_triggers_indexes.sql": 2, "06_procedure_chains.sql": 10}
        assert len(_batches(fixtures_dir, "batch2/00_full_migration.sql").batches) == 9

    def test_sqlglot_lines_map_to_file_lines(self, fixtures_dir):
        b = next(b for b in _batches(fixtures_dir, "batch1/06_procedure_chains.sql").batches
                 if "usp_ArchiveClosedOrders" in b.text)
        tbl = next(t for t in parse_one(b.text).find_all(exp.Table) if t.name == "OrderArchive")
        assert b.file_line(tbl.this.meta["line"]) == 120

    @pytest.mark.parametrize("sep, repeat", [("GO", 1), ("go", 1), ("  Go  ", 1), ("GO 3", 3),
                                             ("GO -- next", 1), ("\tGO\t5 -- x", 5)])
    def test_go_variants(self, sep, repeat):
        res = split_go_batches(f"SELECT 1\n{sep}\nSELECT 2")
        assert [b.text for b in res.batches] == ["SELECT 1", "SELECT 2"]
        assert res.batches[0].repeat == repeat
        assert (res.batches[1].start_line, res.batches[1].end_line) == (3, 3)

    @pytest.mark.parametrize("sql", [
        "SELECT 'a\nGO\nb'",                          # inside a multi-line string
        "SELECT 'it''s\nGO\n'",                       # string with '' escape
        "/* outer /* inner */\nGO\n*/ SELECT 1",       # nested block comment
        "SELECT [weird\nGO\ncol] FROM t",              # bracketed identifier
        'SELECT "q\nGO\n" FROM t',                     # quoted identifier
        "SELECT 1 GO",                                 # not alone on its line
        "GOTO done\ndone: SELECT 1",                   # GOTO
        "SELECT 1 -- GO\n-- GO",                       # in line comments
        "SELECT 1\nGO;",                               # not a valid separator line
    ])
    def test_not_a_separator(self, sql):
        assert len(split_go_batches(sql).batches) == 1

    def test_string_closed_then_go_splits(self):
        assert len(split_go_batches("SELECT 'a\nb'\nGO\nSELECT 2").batches) == 2

    def test_empty_and_comment_only(self):
        assert split_go_batches("").batches == []
        assert split_go_batches("\n\n-- nothing\n/* here */\nGO\n  \nGO\n").batches == []

    def test_leading_blank_lines_trimmed(self):
        b = split_go_batches("GO\n\n\n  SELECT 1\n\n").batches[0]
        assert (b.start_line, b.end_line, b.text) == (4, 4, "  SELECT 1")

    def test_unterminated_string_warns(self):
        res = split_go_batches("SELECT 'oops\nGO\nSELECT 2", file="x.sql")
        assert len(res.batches) == 1 and "unterminated string literal" in res.warnings[0]

    def test_encodings_and_line_endings(self):
        text = "SELECT 1\r\nGO\r\nSELECT N'é'\r\n"
        for data in (text.encode("utf-8"), b"\xef\xbb\xbf" + text.encode("utf-8"),
                     b"\xff\xfe" + text.encode("utf-16-le"), text.encode("utf-16-le"), text.encode("cp1252")):
            src = SqlSourceFile.from_bytes("f.sql", data)
            assert "\r" not in src.text and src.text.startswith("SELECT 1\n")
            assert [b.text for b in split_go_batches(src).batches] == ["SELECT 1", "SELECT N'é'"]

    def test_sha_is_stable(self):
        a = split_go_batches("SELECT 1\nGO\nSELECT 2").batches
        b = split_go_batches("SELECT 1\r\nGO\r\nSELECT 2").batches
        assert [x.sha for x in a] == [x.sha for x in b] and a[0].sha != a[1].sha


class TestIdentifiers:
    @pytest.mark.parametrize("text, expected", [
        ("Orders", ObjectName("orders")),
        ("[dbo].[Orders]", ObjectName("orders")),
        ('"Sales"."Orders"', ObjectName("orders", "sales")),
        ("SpireSales.dbo.Orders", ObjectName("orders", "dbo", "spiresales")),
        ("SpireSales..Orders", ObjectName("orders", "dbo", "spiresales")),
        ("[Srv].[Db].[dbo].[T]", ObjectName("t", "dbo", "db", "srv")),
        ("[dbo].[Order.Items]", ObjectName("order.items")),
        ("[dbo].[a]]b]", ObjectName("a]b")),
        ("[My Schema].[My Table]", ObjectName("my table", "my schema")),
    ])
    def test_parse_object_name(self, text, expected):
        assert parse_object_name(text) == expected

    @pytest.mark.parametrize("bad", ["a.b.c.d.e", "dbo.", "[unterminated"])
    def test_parse_object_name_rejects(self, bad):
        with pytest.raises(ValueError):
            parse_object_name(bad)

    def test_split_parts_keeps_empty(self):
        assert split_parts("db..t") == ["db", "", "t"]

    @pytest.mark.parametrize("text, external", [
        ("dbo.Orders", False),
        ("SpireSales.dbo.Orders", False),
        ("[SPIRESALES].[dbo].[Orders]", False),
        ("RemoteDB.dbo.Orders", True),
        ("Srv.SpireSales.dbo.Orders", True),
    ])
    def test_current_database_rule(self, text, external):
        assert parse_object_name(text).is_external("SpireSales") is external

    def test_unknown_current_db_treats_three_part_as_local(self):
        assert parse_object_name("RemoteDB.dbo.Orders").is_external(None) is False
        assert parse_object_name("Srv.Db.dbo.Orders").is_external(None) is True

    def test_database_context_from_fixture(self, fixtures_dir):
        ctx = DatabaseContext()
        for b in _batches(fixtures_dir, "batch1/01_tables.sql").batches:
            for verb, db, _ in database_directives(lex(b.text)):
                ctx.use(db) if verb == "use" else ctx.created(db)
        assert ctx.current == "spiresales"
        assert ctx.is_external(parse_object_name("RemoteDB.dbo.Orders"))
        assert ctx.qualify(ObjectName("orders")).full == "spiresales.dbo.orders"

    def test_created_does_not_override_use(self):
        ctx = DatabaseContext()
        ctx.use("[A]")
        ctx.created("B")
        assert ctx.current == "a"

    def test_node_ids(self):
        o, p = ObjectName("orders"), parse_object_name("dbo.usp_X")
        assert table_id(o) == "table:dbo.orders"
        assert column_id(o, "[Status]") == "column:dbo.orders.status"
        assert ocol_id(p, "rs1", "Status") == "ocol:dbo.usp_x.rs1.status"
        assert ocol_id(p, "@LastStatus") == "ocol:dbo.usp_x.@laststatus"
        assert node_id("proc", p) == "proc:dbo.usp_x"
        assert global_temp_id("##Shared") == "temp:##shared"
        with pytest.raises(ValueError):
            node_id("alias", o)

    def test_local_relations(self):
        assert [classify_local(n) for n in ("#t", "##t", "@t", "t")] == ["temp", "global_temp", "table_var", None]
        assert local_relation_key(ObjectName("usp_p"), "#TempOrders") == "__local__.dbo.usp_p.#temporders"

    def test_from_sqlglot_nodes(self):
        tbl = parse_one("SELECT 1 FROM [SpireSales].[dbo].[Orders] AS o").find(exp.Table)
        assert from_table(tbl) == ObjectName("orders", "dbo", "spiresales")
        dot = parse_one("SELECT dbo.fn_GetCustomerTierDiscount(1)").find(exp.Dot)
        assert from_dot(dot) == ObjectName("fn_getcustomertierdiscount")

    def test_lexer_read_name(self):
        toks = lex("EXEC [SpireSales]..[usp_X] @a = 1; SELECT * FROM #T JOIN ##G ON 1=1 JOIN @tv ON 1=1")
        assert read_name(toks, 1)[0] == ObjectName("usp_x", "dbo", "spiresales")
        names = [t.text for t in toks if t.type in ("TEMP", "GLOBAL_TEMP", "VARIABLE")]
        assert names == ["@a", "#T", "##G", "@tv"]


class TestBatchHeader:
    def test_fixture_headers(self, fixtures_dir):
        got = []
        for f in sorted((fixtures_dir / "batch1").glob("*.sql")):
            for b in _batches(fixtures_dir, f"batch1/{f.name}").batches:
                h = sniff_header(lex(b.text))
                if h and h.kind in ("proc", "view", "func", "trigger", "synonym"):
                    got.append((h.kind, h.name.canonical))
        kinds = {k: sorted(n for kk, n in got if kk == k) for k, _ in got}
        assert len(kinds["proc"]) == 10 and len(kinds["func"]) == 3 and len(kinds["view"]) == 2
        assert kinds["trigger"] == ["dbo.trg_orders_statusaudit"]
        assert kinds["synonym"] == ["dbo.syn_orders", "dbo.syn_remoteorders"]

    @pytest.mark.parametrize("sql, verb, kind, label", [
        ("CREATE OR ALTER PROC [dbo].[p] AS SELECT 1", "CREATE OR ALTER", "proc", "dbo.p"),
        ("SET NOCOUNT ON;\nALTER VIEW v AS SELECT 1", "ALTER", "view", "dbo.v"),
        ("CREATE UNIQUE CLUSTERED INDEX ix ON t(a)", None, None, None),
        ("CREATE DATABASE [Sales]", "CREATE", "database", "sales"),
        ("SELECT 1", None, None, None),
    ])
    def test_inline_headers(self, sql, verb, kind, label):
        h = sniff_header(lex(sql))
        assert (h.verb, h.kind, h.label) == (verb, kind, label) if verb else h is None


SYNONYMS = ["dbo.syn_Orders", "dbo.syn_RemoteOrders"]
EXPECTED_FLAGS = {   # PLAN.md §8.1 "Flags"
    "has_select_star": {"dbo.vw_customerdirectory", "dbo.usp_listcustomerdirectory", "dbo.usp_archiveclosedorders"},
    "has_dynamic_sql": {"dbo.usp_searchcustomers"},
    "uses_temp_tables": {"dbo.usp_runnightlyorderetl", "dbo.usp_processorderbatch", "dbo.usp_archiveclosedorders"},
    "uses_table_vars": {"dbo.usp_runnightlyorderetl"},
    "has_insert_exec": {"dbo.usp_processorderbatch", "dbo.usp_archiveclosedorders"},
    "has_positional_insert": {"dbo.usp_archiveclosedorders"},
    "uses_synonyms": {"dbo.usp_refreshstatusranking"},
    "has_try_catch": {"dbo.usp_runnightlybatch"},
}


class TestFlags:
    def test_fixture_program_flags(self, fixtures_dir):
        got: dict[str, set[str]] = {f: set() for f in FLAG_NAMES}
        for f in sorted((fixtures_dir / "batch1").glob("*.sql")):
            for b in _batches(fixtures_dir, f"batch1/{f.name}").batches:
                h = sniff_header(lex(b.text))
                if not h or h.kind not in ("proc", "view", "func", "trigger"):
                    continue
                for flag in detect_flags(b.text, synonyms=SYNONYMS).set_flags:
                    got[flag].add(h.name.canonical)
        assert got == EXPECTED_FLAGS

    def test_evidence_lines_are_file_absolute(self, fixtures_dir):
        b = next(b for b in _batches(fixtures_dir, "batch1/06_procedure_chains.sql").batches
                 if "usp_ArchiveClosedOrders" in b.text)
        fl = detect_flags(b.text, line_offset=b.start_line - 1)
        assert fl.evidence["has_positional_insert"] == [120]
        assert fl.evidence["has_select_star"] == [121]
        assert fl.evidence["has_insert_exec"] == [126]

    @pytest.mark.parametrize("sql, flag, expected", [
        ("SELECT * FROM t", "has_select_star", True),
        ("SELECT t.* FROM t", "has_select_star", True),
        ("SELECT a, * FROM t", "has_select_star", True),
        ("SELECT TOP (1) * FROM t", "has_select_star", True),
        ("SELECT DISTINCT TOP 10 PERCENT * FROM t", "has_select_star", True),
        ("SELECT COUNT(*) FROM t", "has_select_star", False),
        ("SELECT a * b FROM t", "has_select_star", False),
        ("SELECT (a) * 2 FROM t", "has_select_star", False),
        ("IF EXISTS (SELECT * FROM t) SELECT 1", "has_select_star", False),
        ("SELECT a FROM t WHERE EXISTS(SELECT * FROM u)", "has_select_star", False),
        ("SELECT a FROM (SELECT * FROM u) AS d", "has_select_star", True),
        ("EXEC sp_executesql @s", "has_dynamic_sql", True),
        ("EXEC sys.sp_executesql @s", "has_dynamic_sql", True),
        ("sp_executesql @s", "has_dynamic_sql", True),
        ("EXEC @rc = sp_executesql @s", "has_dynamic_sql", True),
        ("EXEC (@sql)", "has_dynamic_sql", True),
        ("EXECUTE ('SELECT 1')", "has_dynamic_sql", True),
        ("EXEC @procName", "has_dynamic_sql", True),
        ("EXEC @rc = dbo.p @a = 1", "has_dynamic_sql", False),
        ("EXECUTE AS USER = 'x'; SELECT 1; REVERT", "has_dynamic_sql", False),
        ("CREATE PROC p WITH EXECUTE AS OWNER AS SELECT 1", "has_dynamic_sql", False),
        ("SELECT 'EXEC (@sql)'", "has_dynamic_sql", False),
        ("DECLARE @a INT, @t TABLE (x INT)", "uses_table_vars", True),
        ("DECLARE @t AS TABLE (x INT)", "uses_table_vars", True),
        ("DECLARE @n INT", "uses_table_vars", False),
        ("SELECT * INTO ##g FROM t", "uses_temp_tables", True),
        ("INSERT INTO #t (a) EXEC dbo.p", "has_insert_exec", True),
        ("INSERT #t EXECUTE dbo.p", "has_insert_exec", True),
        ("INSERT INTO dbo.T (a) SELECT 1", "has_positional_insert", False),
        ("INSERT INTO dbo.T SELECT 1", "has_positional_insert", True),
        ("INSERT dbo.T VALUES (1)", "has_positional_insert", True),
        ("INSERT INTO dbo.T WITH (TABLOCK) SELECT 1", "has_positional_insert", True),
        ("INSERT INTO dbo.T (a) OUTPUT inserted.a INTO @o SELECT 1", "has_positional_insert", False),
        ("INSERT INTO dbo.T DEFAULT VALUES", "has_positional_insert", False),
        ("INSERT INTO #t SELECT 1", "has_positional_insert", False),
        ("INSERT INTO dbo.T EXEC dbo.p", "has_positional_insert", True),
        ("MERGE dbo.T AS t USING s ON 1=1 WHEN NOT MATCHED THEN INSERT (a) VALUES (1);", "has_positional_insert", False),
        ("CREATE TRIGGER tr ON t AFTER INSERT AS SELECT 1", "has_positional_insert", False),
        ("BEGIN TRY SELECT 1 END TRY BEGIN CATCH END CATCH", "has_try_catch", True),
        ("SELECT * FROM dbo.syn_Orders", "uses_synonyms", True),
        ("SELECT * FROM SpireSales.dbo.syn_Orders", "uses_synonyms", True),
        ("CREATE SYNONYM dbo.syn_Orders FOR dbo.Orders", "uses_synonyms", False),
        ("SELECT syn_Orders FROM dbo.T", "uses_synonyms", True),   # documented false positive (token-level)
    ])
    def test_inline(self, sql, flag, expected):
        assert getattr(detect_flags(sql, synonyms=SYNONYMS), flag) is expected

    def test_tokenizer_error_is_a_warning(self):
        fl = detect_flags("SELECT 'unterminated")
        assert fl.set_flags == set() and fl.warnings


# ============================================================================================================
# M2: segmentation, catalog (C), scoped alias resolution (D), synonyms (E)
# ============================================================================================================

from spire.sql.catalog import build_catalog  # noqa: E402
from spire.sql.lineage import Analyzer  # noqa: E402
from spire.sql.rewrite import extract_output_into, extract_update_checks, fix_delete_from_from  # noqa: E402
from spire.sql.segments import find_body_start, segment  # noqa: E402

ORDERS_STATUS = "column:dbo.orders.status"


def _kinds(sql):
    return [(s.kind, " ".join(s.text.split())) for s in segment(sql).segments]


class TestSegments:
    def test_control_flow_is_dropped(self):
        sql = """BEGIN
            IF @x = 1
                SELECT 1;
            ELSE
            BEGIN
                UPDATE dbo.T SET a = 1
                DELETE FROM dbo.T
            END
            WHILE @i < 3 SET @i += 1
        END"""
        assert _kinds(sql) == [("CONDITION", "@x = 1"), ("SELECT", "SELECT 1"), ("UPDATE", "UPDATE dbo.T SET a = 1"),
                               ("DELETE", "DELETE FROM dbo.T"), ("CONDITION", "@i < 3"), ("SET", "SET @i += 1")]

    def test_try_catch_markers_and_end_quirk(self):
        segs = segment("BEGIN TRY\n EXEC dbo.p\nEND TRY\nBEGIN CATCH\n DECLARE @e INT = ERROR_NUMBER();\n"
                       " THROW;\nEND CATCH").segments
        assert [(s.kind, s.in_try, s.in_catch) for s in segs] == [
            ("EXEC", True, False), ("DECLARE", False, True), ("THROW", False, True)]

    @pytest.mark.parametrize("sql, kinds", [
        ("INSERT INTO t (a) SELECT 1 UNION ALL SELECT 2 SELECT 3", ["INSERT", "SELECT"]),
        ("INSERT INTO #t EXEC dbo.p SELECT * FROM #t", ["INSERT", "SELECT"]),
        ("WITH c AS (SELECT 1 AS a) UPDATE t SET a = c.a FROM c SET @x = 1", ["UPDATE", "SET"]),
        ("WITH c (a) AS (SELECT 1) INSERT INTO t SELECT a FROM c", ["INSERT"]),
        ("MERGE t USING s ON 1=1 WHEN MATCHED THEN UPDATE SET a = 1 WHEN NOT MATCHED THEN INSERT (a) VALUES (1);"
         " SELECT 1", ["MERGE", "SELECT"]),
        ("SELECT CASE WHEN a = 1 THEN 'x' ELSE 'y' END FROM t SELECT 2", ["SELECT", "SELECT"]),
        ("SELECT TOP 5 WITH TIES a FROM t WITH (NOLOCK) ORDER BY a", ["SELECT"]),
        ("DECLARE c CURSOR FOR SELECT a FROM t OPEN c", ["DECLARE", "OPEN"]),
        ("lbl: SELECT 1 GOTO lbl", ["SELECT"]),
        ("IF UPDATE(Status) BEGIN SELECT 1 END", ["CONDITION", "SELECT"]),
    ])
    def test_statement_boundaries(self, sql, kinds):
        assert [k for k, _ in _kinds(sql)] == kinds

    @pytest.mark.parametrize("sql, kind, first", [
        ("CREATE PROC p @a AS INT, @b INT = 1 OUTPUT WITH EXECUTE AS OWNER AS SELECT @a", "proc", "SELECT"),
        ("CREATE FUNCTION f (@a INT) RETURNS @r TABLE (x INT) WITH SCHEMABINDING AS BEGIN RETURN END", "func", "BEGIN"),
        ("CREATE VIEW v (a) WITH SCHEMABINDING AS SELECT 1 AS a", "view", "SELECT"),
        ("CREATE TRIGGER tr ON dbo.T AFTER INSERT, UPDATE AS SET NOCOUNT ON", "trigger", "SET"),
    ])
    def test_find_body_start(self, sql, kind, first):
        toks = lex(sql)
        assert toks[find_body_start(toks, kind)].text.upper() == first

    def test_unbalanced_warns(self):
        assert segment("BEGIN SELECT 1").warnings


class TestRewrite:
    def test_output_into_is_extracted_and_where_survives(self):
        sql = "UPDATE dbo.Orders SET Status = 'X'\nOUTPUT inserted.Status INTO dbo.AuditLog (ChangeNote)\nWHERE OrderId = 1"
        text, into = extract_output_into(sql)
        assert into.target == ObjectName("auditlog") and into.columns == ("changenote",) and into.line == 2
        assert len(text) == len(sql) and text.count("\n") == 2 and "INTO" not in text
        assert parse_one(text).args["where"] is not None

    def test_output_without_into_untouched(self):
        sql = "DELETE FROM dbo.T OUTPUT deleted.a WHERE a = 1"
        assert extract_output_into(sql) == (sql, None)

    def test_delete_from_from(self):
        fixed = fix_delete_from_from("DELETE FROM o FROM dbo.Orders o WHERE o.Status = 'x'")
        d = parse_one(fixed)
        assert d.args["tables"][0].name == "o" and d.this.name == "Orders"
        assert fix_delete_from_from("DELETE FROM dbo.T WHERE a = 1") == "DELETE FROM dbo.T WHERE a = 1"

    def test_update_checks(self):
        text, found = extract_update_checks("UPDATE(Status) OR UPDATE([OrderDate])")
        assert found == [("status", 1), ("orderdate", 1)] and "UPDATE" not in text


class TestCatalog:
    def test_golden(self, batch1_catalog, fixtures_dir):
        import json
        expected = json.loads((fixtures_dir / "expected/batch1_catalog.json").read_text(encoding="utf-8"))
        assert batch1_catalog.warnings == []
        assert batch1_catalog.to_dict() == expected

    def test_counts(self, batch1_catalog):
        from collections import Counter
        cat = batch1_catalog
        assert cat.database == "spiresales"
        assert len(cat.tables) == 7 and sum(len(t.columns) for t in cat.tables.values()) == 37
        assert Counter(c.kind for c in cat.constraints.values()) == {
            "PRIMARY_KEY": 7, "FOREIGN_KEY": 3, "DEFAULT": 7, "CHECK": 2, "INDEX": 1}
        autos = sorted(c.id for c in cat.constraints.values() if c.auto)
        assert autos == ["constraint:dbo.auditlog.$auto_df_loggedat", "constraint:dbo.auditlog.$auto_pk",
                         "constraint:dbo.orderitems.$auto_fk_orderid", "constraint:dbo.orderitems.$auto_pk"]
        kinds = Counter(p.kind for p in cat.programs.values())
        assert kinds == {"proc": 10, "func": 3, "view": 2, "trigger": 1}
        assert {p.name.name: p.func_type for p in cat.programs.values() if p.kind == "func"} == {
            "fn_getcustomertierdiscount": "scalar", "fn_getactiveordersbycustomer": "inline_tvf",
            "fn_buildordersummary": "multi_tvf"}
        assert {p.name.name for p in cat.programs.values() if p.schemabound} == {
            "fn_getcustomertierdiscount", "vw_orderfinancials"}

    def test_effective_ddl_folds_alters_and_indexes(self, batch1_catalog):
        ddl = batch1_catalog.effective_ddl("dbo.orders")
        assert "NetAmount AS (SubTotal * (1 - dbo.fn_GetCustomerTierDiscount(CustomerId)))" in ddl
        assert "CONSTRAINT CK_Orders_DiscountCap CHECK" in ddl
        assert "INCLUDE (Status)" in ddl and "CONSTRAINT DF_Orders_Status DEFAULT ('Open') FOR Status" in ddl
        orders = batch1_catalog.table("dbo.orders")
        assert [c.name for c in orders.insertable_columns()] == ["customerid", "orderdate", "status", "subtotal"]

    def test_shuffled_file_order_same_catalog(self, batch1_sources, batch1_catalog):
        shuffled = build_catalog(list(reversed(batch1_sources)))
        assert shuffled.to_dict() == batch1_catalog.to_dict() and shuffled.warnings == []

    def test_proc_signature(self, batch1_catalog):
        p = batch1_catalog.program("dbo.usp_processorderbatch")
        assert [(x.name, x.data_type, x.direction) for x in p.params] == [
            ("@status", "varchar(20)", "in"), ("@laststatus", "varchar(20)", "out"), ("@processedcount", "int", "out")]
        s = batch1_catalog.program("dbo.usp_searchcustomers")
        assert s.params[1].default == "N'FullName'"

    def test_batch1_inline_variants(self):
        cat = build_catalog([SqlSourceFile.from_text("x.sql", """CREATE TABLE dbo.T (
    A INT NOT NULL, B INT NULL, C AS (A + B) PERSISTED,
    CONSTRAINT PK_T PRIMARY KEY CLUSTERED (A, B), UNIQUE (B));
GO
ALTER TABLE dbo.T ADD CONSTRAINT DF_T_B DEFAULT (0) FOR B;
GO
CREATE UNIQUE INDEX UX_T ON dbo.T (C) WHERE B > 0;
GO
CREATE PROCEDURE dbo.p (@tvp dbo.IdList READONLY, @x INT = NULL OUT) AS SELECT 1;
""")])
        t = cat.table("dbo.t")
        assert t.columns["c"].persisted and t.columns["a"].is_pk and not t.columns["b"].nullable
        kinds = {c.kind: c for c in cat.constraints.values()}
        assert kinds["PRIMARY_KEY"].columns == ["a", "b"] and kinds["UNIQUE"].id == "constraint:dbo.t.$auto_uq_b"
        assert kinds["DEFAULT"].expression == "(0)" and kinds["INDEX"].filter == "B > 0"
        assert kinds["INDEX"].index_type.startswith("UNIQUE")
        p = cat.program("dbo.p")
        assert [(x.name, x.readonly, x.direction, x.default) for x in p.params] == [
            ("@tvp", True, "in", None), ("@x", False, "out", "NULL")]


def _refs(an, program, text=None, clause=None):
    pl = an.program(program)
    return [r for r in pl.refs if (text is None or r.text == text) and (clause is None or r.clause == clause)]


def _reads(an, program, ref):
    return an.program(program).reads().get(ref)


class TestScopedAliasResolution:
    @pytest.mark.parametrize("program, text, expected", [
        ("dbo.usp_processorderbatch", "o.Status", ORDERS_STATUS),
        ("dbo.usp_processorderbatch", "s.ShippedAt", "column:dbo.shipments.shippedat"),     # alias without AS
        ("dbo.usp_refreshstatusranking", "ls.CurrentStatus", ORDERS_STATUS),                 # 2 CTE levels + synonym
        ("dbo.usp_refreshstatusranking", "r.CurrentStatus", ORDERS_STATUS),
        ("dbo.usp_getcustomerstatusreport", "sub.CurrentStatus", "column:dbo.ordersummary.currentstatus"),
        ("dbo.usp_getcustomerstatusreport", "ship.LastShippedAt", "column:dbo.shipments.shippedat"),
        ("dbo.usp_getcustomerstatusreport", "c.CustomerId", "column:dbo.customers.customerid"),  # correlated in APPLY
        ("dbo.usp_runnightlyorderetl", "f.OrderTotal", "ocol:dbo.fn_getactiveordersbycustomer.ordertotal"),
        ("dbo.usp_runnightlyorderetl", "v.DiscountRate", "ocol:dbo.vw_orderfinancials.discountrate"),
        ("dbo.usp_runnightlyorderetl", "sm.LastStatus", "ocol:dbo.fn_buildordersummary.laststatus"),
        ("dbo.fn_buildordersummary", "x.Status", ORDERS_STATUS),
        ("dbo.trg_orders_statusaudit", "i.Status", ORDERS_STATUS),                           # inserted
        ("dbo.trg_orders_statusaudit", "d.Status", ORDERS_STATUS),                           # deleted
        ("dbo.usp_archiveclosedorders", "Status", ORDERS_STATUS),                            # unqualified
    ])
    def test_binding(self, batch1_analyzer, program, text, expected):
        refs = _refs(batch1_analyzer, program, text)
        assert refs, f"{text} not found in {program}"
        assert all(r.binds_to == frozenset({expected}) for r in refs if r.clause != "set_target")

    def test_correlated_apply_binds_outer_customer(self, batch1_analyzer):
        r = [x for x in _refs(batch1_analyzer, "dbo.usp_getcustomerstatusreport", "c.CustomerId") if x.line == 90]
        assert r and r[0].binds_to == {"column:dbo.customers.customerid"}

    def test_update_alias_writes_base_column(self, batch1_analyzer):
        w = batch1_analyzer.program("dbo.usp_processorderbatch").writes()[ORDERS_STATUS]
        assert w.ops == {"update"} and w.lines == {41} and w.derives == set()   # literal 'Shipped'
        tgt = _refs(batch1_analyzer, "dbo.usp_processorderbatch", "o.Status", "set_target")
        assert tgt[0].binds_to == {ORDERS_STATUS} and tgt[0].alias == "o"

    def test_cte_chain_reaches_where_line(self, batch1_analyzer):
        u = _reads(batch1_analyzer, "dbo.usp_refreshstatusranking", ORDERS_STATUS)
        assert {58, 68, 72} <= u.lines and "where" in u.clauses and "cte" in u.via
        w = batch1_analyzer.program("dbo.usp_refreshstatusranking").writes()["column:dbo.ordersummary.currentstatus"]
        assert w.derives == {ORDERS_STATUS} and w.ops == {"update"}

    def test_temp_table_data_flow(self, batch1_analyzer):
        pl = batch1_analyzer.program("dbo.usp_processorderbatch")
        assert pl.locals["#temporders"].columns["status"].derives == {ORDERS_STATUS}
        assert pl.writes()["column:dbo.ordersummary.currentstatus"].derives == {ORDERS_STATUS}
        assert "local" in _reads(batch1_analyzer, "dbo.usp_processorderbatch", ORDERS_STATUS).via

    def test_derived_table_aggregate(self, batch1_analyzer):
        rs = batch1_analyzer.program("dbo.usp_getcustomerstatusreport").result_sets()[0]
        last = next(c for c in rs if c.name == "lastshippedat")
        assert last.refs == {"column:dbo.shipments.shippedat"} and last.transform == "aggregate"

    def test_tvf_output_columns(self, batch1_analyzer):
        itvf = {c.name: c for c in batch1_analyzer.program("dbo.fn_getactiveordersbycustomer").output_columns}
        assert itvf["ordertotal"].refs == {"column:dbo.orders.subtotal"}
        mtvf = {c.name: c for c in batch1_analyzer.program("dbo.fn_buildordersummary").output_columns}
        assert mtvf["laststatus"].refs == {ORDERS_STATUS}          # via UPDATE r SET r.LastStatus = x.Status
        assert mtvf["grosstotal"].transform == "expression"

    def test_view_output_columns(self, batch1_analyzer):
        cols = batch1_analyzer.program("dbo.vw_customerdirectory").output_columns
        assert [c.name for c in cols] == ["customerid", "customercode", "fullname", "email", "loyaltytier", "createdat"]
        assert all(c.wildcard for c in cols)

    def test_positional_insert_maps_ordinals(self, batch1_analyzer):
        w = batch1_analyzer.program("dbo.usp_archiveclosedorders").writes()
        archive = {k: v for k, v in w.items() if k.startswith("column:dbo.orderarchive.")}
        assert len(archive) == 6 and all(v.positional for v in archive.values())
        assert archive["column:dbo.orderarchive.netamount"].derives == {"column:dbo.orders.netamount"}

    def test_trigger_update_check(self, batch1_analyzer):
        r = _refs(batch1_analyzer, "dbo.trg_orders_statusaudit", clause="update_check")
        assert [(x.column, x.line, x.binds_to) for x in r] == [("status", 7, frozenset({ORDERS_STATUS}))]

    def test_all_fixture_programs_resolve_cleanly(self, batch1_analyzer, batch1_catalog):
        for p in batch1_catalog.programs.values():
            pl = batch1_analyzer.program(p)
            assert pl.unresolved == [] and pl.warnings == [], p.id
            assert all(not s.warnings for s in pl.statements), (p.id, [s.warnings for s in pl.statements])

    def test_no_phantom_nodes(self, batch1_analyzer, batch1_catalog):
        known = set(batch1_catalog.node_ids())
        for p in batch1_catalog.programs.values():
            pl = batch1_analyzer.program(p)
            known |= {f"ocol:{p.name.canonical}.{c.name}" for c in pl.output_columns or []}
            known |= {f"ocol:{p.name.canonical}.{rs}.{c.name}" for rs, cols in pl.result_set_columns() for c in cols}
            known |= {f"ocol:{p.name.canonical}.{c.name}" for c in pl.output_params}
        phantoms = {"o", "o2", "s", "b", "t", "os", "ls", "r", "sub", "ship", "rankedorders", "lateststatus",
                    "#temporders", "#batch", "#dir", "#staging", "@processed", "@result"}
        for p in batch1_catalog.programs.values():
            pl = batch1_analyzer.program(p)
            used = set(pl.reads()) | set(pl.object_reads()) | set(pl.writes())
            used |= {d for w in pl.writes().values() for d in w.derives}
            used |= {b for r in pl.refs for b in r.binds_to}
            assert used <= known, (p.id, used - known)
            for ref in used:
                parts = ref.split(":", 1)[1].split(".")
                assert not (set(parts) & phantoms), (p.id, ref)

    # --- inline cases -------------------------------------------------------------------------------------
    def _one(self, an, sql, **kw):
        stmts = an.analyze_sql(sql, **kw)
        return stmts[-1]

    def test_ambiguous_unqualified(self, batch1_analyzer):
        st = self._one(batch1_analyzer, "SELECT CustomerId FROM dbo.Orders o JOIN dbo.Customers c ON c.CustomerId = o.CustomerId")
        r = next(x for x in st.refs if x.text == "CustomerId")
        assert r.binds_to == {"column:dbo.orders.customerid", "column:dbo.customers.customerid"}
        assert "ambiguous" in r.via and any("ambiguous" in w for w in st.warnings)

    def test_order_by_select_alias(self, batch1_analyzer):
        st = self._one(batch1_analyzer, "SELECT o.Status AS S FROM dbo.Orders o ORDER BY S")
        r = next(x for x in st.refs if x.clause == "order_by")
        assert r.binds_to == {ORDERS_STATUS} and "select_alias" in r.via

    def test_cte_column_list(self, batch1_analyzer):
        st = self._one(batch1_analyzer, "WITH X (a, b) AS (SELECT o.Status, o.OrderId FROM dbo.Orders o) SELECT a, b FROM X")
        assert [c.refs for c in st.result_set] == [{ORDERS_STATUS}, {"column:dbo.orders.orderid"}]

    def test_recursive_cte(self, batch1_analyzer):
        st = self._one(batch1_analyzer, "WITH r (id, lvl) AS (SELECT o.OrderId, 0 FROM dbo.Orders o UNION ALL "
                                        "SELECT r.id, r.lvl + 1 FROM r WHERE r.lvl < 3) SELECT id FROM r")
        assert st.result_set[0].refs == {"column:dbo.orders.orderid"} and not st.unresolved

    def test_updatable_cte_writes_through(self, batch1_analyzer):
        st = self._one(batch1_analyzer, "WITH x AS (SELECT o.Status FROM dbo.Orders o) UPDATE x SET Status = 'X'")
        assert set(st.writes) == {ORDERS_STATUS}

    def test_merge(self, batch1_analyzer):
        st = self._one(batch1_analyzer, """MERGE dbo.OrderSummary AS tgt USING dbo.Orders AS src ON tgt.OrderId = src.OrderId
WHEN MATCHED AND src.Status <> tgt.CurrentStatus THEN UPDATE SET tgt.CurrentStatus = src.Status
WHEN NOT MATCHED THEN INSERT (OrderId, CustomerId, CurrentStatus, StatusRank) VALUES (src.OrderId, src.CustomerId, src.Status, 1)
WHEN NOT MATCHED BY SOURCE THEN DELETE;""")
        w = st.writes["column:dbo.ordersummary.currentstatus"]
        assert w.ops == {"merge_update", "merge_insert"} and w.derives == {ORDERS_STATUS}
        assert "merge_delete" in st.writes["table:dbo.ordersummary"].ops
        assert "merge_on" in st.reads[ORDERS_STATUS].clauses

    def test_output_into(self, batch1_analyzer):
        st = self._one(batch1_analyzer, "UPDATE dbo.Orders SET Status = 'X'\n"
                                        "OUTPUT inserted.Status INTO dbo.AuditLog (ChangeNote)\nWHERE OrderId = 1")
        assert st.writes["column:dbo.auditlog.changenote"].derives == {ORDERS_STATUS}
        assert st.writes["column:dbo.auditlog.changenote"].lines == {2}
        assert "where" in st.reads["column:dbo.orders.orderid"].clauses     # WHERE survived the OUTPUT fix

    @pytest.mark.parametrize("sql", ["DELETE o FROM dbo.Orders o WHERE o.Status = 'x'",
                                     "DELETE FROM o FROM dbo.Orders o WHERE o.Status = 'x'"])
    def test_delete_alias(self, batch1_analyzer, sql):
        st = self._one(batch1_analyzer, sql)
        assert st.writes["table:dbo.orders"].ops == {"delete"} and ORDERS_STATUS in st.reads

    def test_shadowing(self, batch1_analyzer):
        st = self._one(batch1_analyzer, "SELECT o.OrderId FROM dbo.Orders o WHERE EXISTS "
                                        "(SELECT 1 FROM dbo.Customers o WHERE o.CustomerId = 1)")
        inner = next(r for r in st.refs if r.text == "o.CustomerId")
        assert inner.binds_to == {"column:dbo.customers.customerid"}

    def test_bare_and_schema_qualified_table_qualifier(self, batch1_analyzer):
        st = self._one(batch1_analyzer, "SELECT Orders.Status, dbo.Orders.OrderId FROM dbo.Orders")
        assert [c.refs for c in st.result_set] == [{ORDERS_STATUS}, {"column:dbo.orders.orderid"}]

    def test_locals_persist_across_statements(self, batch1_analyzer):
        stmts = batch1_analyzer.analyze_sql("SELECT o.Status INTO #t FROM dbo.Orders o;\n"
                                            "INSERT INTO dbo.OrderSummary (CurrentStatus) SELECT t.Status FROM #t t")
        assert stmts[1].writes["column:dbo.ordersummary.currentstatus"].derives == {ORDERS_STATUS}

    def test_unknown_column_and_table_are_unresolved(self, batch1_analyzer):
        st = self._one(batch1_analyzer, "SELECT o.Nope, x.y FROM dbo.Orders o JOIN dbo.Missing x ON 1 = 1")
        assert st.unresolved == ["dbo.missing", "dbo.orders.nope", "dbo.missing.y"]
        assert st.reads == {} and "unknown object dbo.missing" in st.warnings


class TestSynonyms:
    def test_local_synonym_binds_with_via(self, batch1_analyzer):
        u = _reads(batch1_analyzer, "dbo.usp_refreshstatusranking", ORDERS_STATUS)
        assert "synonym" in u.via
        obj = batch1_analyzer.program("dbo.usp_refreshstatusranking").object_reads()["table:dbo.orders"]
        assert "synonym" in obj.via

    def test_remote_synonym_is_unresolved(self, batch1_analyzer):
        st = batch1_analyzer.analyze_sql("SELECT r.Status FROM dbo.syn_RemoteOrders AS r")[0]
        assert "remotedb.dbo.orders" in st.unresolved and st.reads == {}

    def test_catalog_resolve(self, batch1_catalog):
        r = batch1_catalog.resolve(ObjectName("syn_orders"))
        assert (r.kind, r.id, r.via_synonym) == ("table", "table:dbo.orders", "synonym:dbo.syn_orders")
        r = batch1_catalog.resolve(parse_object_name("dbo.syn_RemoteOrders"))
        assert r.kind == "external" and r.name.full == "remotedb.dbo.orders"


# ============================================================================================================
# M3 — program lineage: UDFs, procedures, local relations, variables, dynamic SQL (groups F–L)
# ============================================================================================================

TIER_FN = "func:dbo.fn_getcustomertierdiscount"
PROCESS = "proc:dbo.usp_processorderbatch"
NIGHTLY = "proc:dbo.usp_runnightlybatch"
ARCHIVE = "proc:dbo.usp_archiveclosedorders"
WRITE_AUDIT = "proc:dbo.usp_writeauditentry"

M3_EXTRA_SQL = """
CREATE TYPE dbo.IdList AS TABLE (Id INT);
GO
CREATE PROCEDURE dbo.usp_Child AS
BEGIN
    INSERT INTO dbo.AuditLog (EntityName, EntityId) SELECT N'w', w.CustomerId FROM #Work AS w;
END;
GO
CREATE PROCEDURE dbo.usp_Parent AS
BEGIN
    SELECT c.CustomerId INTO #Work FROM dbo.Customers AS c;
    EXEC dbo.usp_Child;
END;
GO
CREATE PROCEDURE dbo.usp_Orphan AS
    SELECT x.CustomerId FROM #NoCreator AS x;
GO
CREATE PROCEDURE dbo.usp_GlobalReader AS
    SELECT g.Code FROM ##Shared AS g;
GO
CREATE PROCEDURE dbo.usp_GlobalWriter AS
BEGIN
    SELECT c.CustomerCode AS Code INTO ##Shared FROM dbo.Customers AS c;
END;
GO
CREATE SYNONYM dbo.syn_Child FOR dbo.usp_Child;
GO
CREATE PROCEDURE dbo.usp_ViaSynonym AS
    EXEC dbo.syn_Child;
GO
CREATE PROCEDURE dbo.usp_Dyn @col SYSNAME, @proc SYSNAME, @ids dbo.IdList READONLY, @d INT = 5 AS
BEGIN
    DECLARE @sql NVARCHAR(MAX) = N'SELECT Email';
    SET @sql += N' FROM dbo.Customers WHERE ' + QUOTENAME(@col) + N' = 1';
    EXEC (@sql);
    EXEC ('SELECT Carrier FROM dbo.Shipments');
    EXEC @proc;
    EXEC dbo.usp_Dyn N'x', N'y', DEFAULT;
    EXEC sp_executesql N'SELECT nope FROM';
END;
GO
"""


@pytest.fixture(scope="session")
def m3_model(batch1_sources):
    from spire.sql.batch1_loader import load_batch1

    return load_batch1([batch1_sources[0], SqlSourceFile.from_text("m3_extra.sql", M3_EXTRA_SQL)])


class TestBatch1Loader:
    def test_clean_load(self, batch1_model):
        assert batch1_model.warnings == []
        assert len(batch1_model.programs) == 16

    def test_flags_match_plan(self, batch1_model):
        got = {f: {pid.split(":", 1)[1] for pid, fl in batch1_model.flags.items() if getattr(fl, f)}
               for f in FLAG_NAMES}
        assert got == {f: set(EXPECTED_FLAGS.get(f, ())) for f in FLAG_NAMES}

    def test_ocol_counts(self, batch1_model):
        from collections import Counter

        oc = batch1_model.ocols()
        assert Counter(o.ocol_kind for o in oc.values()) == {"view": 12, "tvf": 8, "result_set": 14,
                                                              "output_param": 2}
        assert len(oc) == 36

    def test_program_lookup(self, batch1_model):
        assert batch1_model.program("[dbo].[usp_ProcessOrderBatch]") is batch1_model.program(PROCESS)


# --- F: scalar UDF call sites -----------------------------------------------------------------------------
class TestScalarUdf:
    def test_view_select_list_call_sites(self, batch1_analyzer):
        inv = batch1_analyzer.program("dbo.vw_orderfinancials").invokes
        assert [(u.func_id, u.clause, u.line) for u in inv] == [(TIER_FN, "select", 5), (TIER_FN, "select", 6)]
        assert all([(a.param, a.derives) for a in u.args] == [("@customerid", {"column:dbo.orders.customerid"})]
                   for u in inv)

    def test_computed_and_check_links(self, batch1_model):
        links = {l.consumer: l for l in batch1_model.expression_links}
        net = links["column:dbo.orders.netamount"]
        assert net.clause == "computed"
        assert net.computes == {"column:dbo.orders.subtotal", "column:dbo.orders.customerid"}
        assert [(u.func_id, u.clause, u.line) for u in net.invokes] == [(TIER_FN, "computed", 11)]
        ck = links["constraint:dbo.ck_orders_discountcap"]
        assert [(u.func_id, u.clause, u.line) for u in ck.invokes] == [(TIER_FN, "check", 13)]
        assert ck.invokes[0].args[0].derives == {"column:dbo.orders.customerid"}

    def test_defaults_without_udf_not_linked(self, batch1_model):
        assert {l.clause for l in batch1_model.expression_links} == {"computed", "check"}

    def test_return_refs(self, batch1_analyzer):
        pl = batch1_analyzer.program("dbo.fn_getcustomertierdiscount")
        assert pl.return_refs == {"column:dbo.customers.loyaltytier"}
        assert pl.variables["@tier"].derives == {"column:dbo.customers.loyaltytier"}

    def test_where_and_set_call_sites(self, batch1_analyzer):
        stmts = batch1_analyzer.analyze_sql(
            "DECLARE @r DECIMAL(5,4);\n"
            "SET @r = dbo.fn_GetCustomerTierDiscount(1);\n"
            "SELECT o.OrderId FROM dbo.Orders o\nWHERE dbo.fn_GetCustomerTierDiscount(o.CustomerId) > 0.1")
        calls = [(u.func_id, u.clause, u.line) for s in stmts for u in s.invokes]
        assert calls == [(TIER_FN, "set", 2), (TIER_FN, "where", 4)]

    def test_builtins_are_not_udfs(self, batch1_analyzer):
        st = batch1_analyzer.analyze_sql("SELECT ISNULL(o.Status, ''), CONCAT(o.Status, 'x'), SYSUTCDATETIME(), "
                                         "UPPER(o.Status) FROM dbo.Orders o")[0]
        assert st.invokes == [] and not st.unresolved


# --- G: inline TVF ----------------------------------------------------------------------------------------
class TestInlineTvf:
    def test_output_columns(self, batch1_analyzer):
        cols = batch1_analyzer.program("dbo.fn_getactiveordersbycustomer").output_columns
        assert [(c.name, c.refs, c.data_type) for c in cols] == [
            ("orderid", {"column:dbo.orders.orderid"}, "int"),
            ("orderdate", {"column:dbo.orders.orderdate"}, "datetime2(0)"),
            ("status", {ORDERS_STATUS}, "varchar(20)"),
            ("ordertotal", {"column:dbo.orders.subtotal"}, "decimal(12,2)")]

    def test_predicate_only_columns_not_projected(self, batch1_analyzer):
        cols = batch1_analyzer.program("dbo.fn_getactiveordersbycustomer").output_columns
        assert all("column:dbo.customers.customercode" not in c.refs for c in cols)

    def test_apply_arg_read(self, batch1_analyzer):
        u = _reads(batch1_analyzer, "dbo.usp_runnightlyorderetl", "column:dbo.customers.customercode")
        assert "apply_arg" in u.clauses and 11 in u.lines

    def test_consumer_binds_to_ocol(self, batch1_analyzer):
        r = _refs(batch1_analyzer, "dbo.usp_runnightlyorderetl", "f.OrderTotal")[0]
        assert r.binds_to == {"ocol:dbo.fn_getactiveordersbycustomer.ordertotal"}


# --- H: multi-statement TVF -------------------------------------------------------------------------------
class TestMultiStatementTvf:
    def test_result_columns(self, batch1_analyzer):
        cols = batch1_analyzer.program("dbo.fn_buildordersummary").output_columns
        assert [(c.name, c.refs, c.data_type) for c in cols] == [
            ("customerid", {"column:dbo.orders.customerid"}, "int"),
            ("ordercount", {"column:dbo.orders.orderid"}, "int"),
            ("grosstotal", {"column:dbo.orderitems.quantity", "column:dbo.orderitems.unitprice"}, "decimal(18,2)"),
            ("laststatus", {ORDERS_STATUS}, "varchar(20)")]

    def test_result_is_local_not_node(self, batch1_analyzer):
        pl = batch1_analyzer.program("dbo.fn_buildordersummary")
        assert "@result" in pl.locals and not any("@result" in w for w in pl.writes())

    def test_consumer_reads_ocols(self, batch1_analyzer):
        u = _reads(batch1_analyzer, "dbo.usp_runnightlyorderetl", "ocol:dbo.fn_buildordersummary.laststatus")
        assert u is not None and u.lines == {25}


# --- I: procedure signatures & output parameters ----------------------------------------------------------
class TestProcedureSignatures:
    @pytest.mark.parametrize("proc, params", [
        ("dbo.usp_writeauditentry", [("@entityname", "sysname", "in", None), ("@entityid", "int", "in", None),
                                     ("@note", "nvarchar(400)", "in", None)]),
        ("dbo.usp_getordersbystatus", [("@status", "varchar(20)", "in", None)]),
        ("dbo.usp_processorderbatch", [("@status", "varchar(20)", "in", None),
                                       ("@laststatus", "varchar(20)", "out", None),
                                       ("@processedcount", "int", "out", None)]),
        ("dbo.usp_searchcustomers", [("@namepattern", "nvarchar(100)", "in", None),
                                     ("@sortcolumn", "sysname", "in", "N'FullName'")]),
        ("dbo.usp_runnightlyorderetl", [("@since", "date", "in", None)]),
        ("dbo.usp_getcustomerstatusreport", [("@customerid", "int", "in", None)]),
        ("dbo.usp_refreshstatusranking", []),
        ("dbo.usp_runnightlybatch", []),
        ("dbo.usp_listcustomerdirectory", []),
        ("dbo.usp_archiveclosedorders", []),
    ])
    def test_params(self, batch1_catalog, proc, params):
        assert [(p.name, p.data_type, p.direction, p.default) for p in batch1_catalog.program(proc).params] == params

    def test_readonly_tvp(self, m3_model):
        ids = next(p for p in m3_model.catalog.program("dbo.usp_dyn").params if p.name == "@ids")
        assert ids.readonly and ids.data_type == "dbo.idlist"

    def test_output_param_ocols(self, batch1_analyzer):
        outs = {c.name: c for c in batch1_analyzer.program("dbo.usp_processorderbatch").output_params}
        assert outs["@laststatus"].refs == {ORDERS_STATUS}                  # via #TempOrders
        assert outs["@laststatus"].data_type == "varchar(20)"
        assert outs["@processedcount"].refs == frozenset()                  # COUNT(*)

    def test_caller_variable_derives_from_output_param(self, batch1_analyzer):
        v = batch1_analyzer.program("dbo.usp_runnightlybatch").variables
        assert v["@last"].derives == {"ocol:dbo.usp_processorderbatch.@laststatus"}
        assert v["@cnt"].derives == {"ocol:dbo.usp_processorderbatch.@processedcount"}


# --- J: procedure calls -----------------------------------------------------------------------------------
EXPECTED_EXEC_BY = {   # (callee, caller): [(line, in_try_catch, insert_exec_target)]
    ("proc:dbo.usp_getordersbystatus", PROCESS): [(29, False, "#batch")],
    ("proc:dbo.usp_listcustomerdirectory", ARCHIVE): [(126, False, "#dir")],
    (PROCESS, NIGHTLY): [(101, True, None)],
    ("proc:dbo.usp_refreshstatusranking", NIGHTLY): [(102, True, None)],
    (WRITE_AUDIT, ARCHIVE): [(127, False, None)],
    (WRITE_AUDIT, PROCESS): [(50, False, None)],
    (WRITE_AUDIT, NIGHTLY): [(104, True, None), (108, True, None)],
}


class TestProcedureCalls:
    def test_exec_by_pairs(self, batch1_model):
        got = {k: [(s.line, s.in_try_catch, s.insert_exec_target) for s in v]
               for k, v in batch1_model.exec_edges().items()}
        assert got == EXPECTED_EXEC_BY
        assert sum(len(v) for v in got.values()) == 8

    def _site(self, model, caller, line):
        return next(c for c in model.programs[caller].calls if c.line == line)

    def test_named_args_and_output_bindings(self, batch1_model):
        s = self._site(batch1_model, NIGHTLY, 101)
        assert s.return_var == "@rc" and s.in_try and not s.in_catch
        assert s.output_bindings == {"@laststatus": "@last", "@processedcount": "@cnt"}
        assert [(a.param, a.kind, a.value or a.var, a.arg_type, a.param_type, a.output) for a in s.args] == [
            ("@status", "literal", "'Open'", "varchar", "varchar(20)", False),
            ("@laststatus", "variable", "@last", "varchar(20)", "varchar(20)", True),
            ("@processedcount", "variable", "@cnt", "int", "int", True)]

    def test_positional_args(self, batch1_model):
        s = self._site(batch1_model, NIGHTLY, 104)
        assert [(a.param, a.kind) for a in s.args] == [("@entityname", "literal"), ("@entityid", "variable"),
                                                       ("@note", "literal")]
        assert s.args[1].derives == {"ocol:dbo.usp_processorderbatch.@processedcount"}

    def test_catch_block(self, batch1_model):
        s = self._site(batch1_model, NIGHTLY, 108)
        assert s.in_catch and not s.in_try and s.args[2].var == "@err"

    def test_variable_arg(self, batch1_model):
        s = self._site(batch1_model, PROCESS, 50)
        assert (s.args[2].kind, s.args[2].var, s.args[2].arg_type) == ("variable", "@note", "nvarchar(400)")

    def test_three_part_local_call(self, batch1_model):
        s = self._site(batch1_model, NIGHTLY, 102)
        assert s.callee_id == "proc:dbo.usp_refreshstatusranking" and not s.external

    def test_default_arg(self, m3_model):
        s = next(c for c in m3_model.program("dbo.usp_dyn").calls if c.callee_id == "proc:dbo.usp_dyn")
        assert [(a.param, a.kind) for a in s.args] == [("@col", "literal"), ("@proc", "literal"), ("@ids", "default")]

    def test_exec_variable_proc_is_dynamic(self, m3_model):
        pl = m3_model.program("dbo.usp_dyn")
        s = next(c for c in pl.calls if c.dynamic)
        assert (s.callee, s.callee_id) == ("@proc", None)
        assert ("proc:dbo.usp_dyn", "proc:dbo.usp_dyn") in m3_model.exec_edges()
        assert all(k[0] is not None for k in m3_model.exec_edges())
        assert "exec_variable_proc" in [d.kind for d in pl.dynamic]

    def test_sp_executesql_is_not_a_proc_call(self, batch1_model):
        pl = batch1_model.program("dbo.usp_searchcustomers")
        assert pl.calls == [] and [d.kind for d in pl.dynamic] == ["sp_executesql"]

    def test_exec_through_synonym(self, m3_model):
        s = m3_model.program("dbo.usp_viasynonym").calls[0]
        assert s.callee_id == "proc:dbo.usp_child" and s.via_synonym == "synonym:dbo.syn_child"

    def test_unknown_callee_is_unresolved(self, batch1_analyzer):
        st = batch1_analyzer.analyze_sql("EXEC dbo.usp_DoesNotExist 1")[0]
        assert st.calls[0].callee_id is None and "dbo.usp_doesnotexist" in st.unresolved

    def test_system_and_external_callees(self, batch1_analyzer):
        st = batch1_analyzer.analyze_sql("EXEC sp_help 'dbo.Orders';\nEXEC RemoteDB.dbo.usp_X")
        assert st[0].calls[0].system and not st[0].unresolved
        assert st[1].calls[0].external and st[1].unresolved == ["remotedb.dbo.usp_x"]


# --- K: result sets & positional contracts ----------------------------------------------------------------
class TestResultSetsAndPositional:
    @pytest.mark.parametrize("proc, cols, wildcard", [
        ("dbo.usp_getordersbystatus", [("orderid", "int"), ("customerid", "int"), ("status", "varchar(20)"),
                                       ("subtotal", "decimal(12,2)")], False),
        ("dbo.usp_listcustomerdirectory", [("customerid", "int"), ("customercode", "varchar(20)"),
                                           ("fullname", "nvarchar(100)"), ("email", "varchar(200)"),
                                           ("loyaltytier", "tinyint"), ("createdat", "datetime2(0)")], True),
        ("dbo.usp_getcustomerstatusreport", [("fullname", "nvarchar(100)"), ("currentstatus", "varchar(20)"),
                                             ("statusrank", "int"), ("lastshippedat", None)], False),
    ])
    def test_result_sets(self, batch1_analyzer, proc, cols, wildcard):
        pl = batch1_analyzer.program(proc)
        sets = pl.result_set_columns()
        assert [rs for rs, _ in sets] == ["rs1"]
        assert [(c.name, c.data_type) for c in sets[0][1]] == cols
        assert pl.rs_wildcard is wildcard

    @pytest.mark.parametrize("proc", ["dbo.usp_processorderbatch", "dbo.usp_runnightlyorderetl",
                                      "dbo.usp_searchcustomers", "dbo.usp_writeauditentry"])
    def test_no_static_result_set(self, batch1_analyzer, proc):
        assert batch1_analyzer.program(proc).result_set_columns() == []   # SELECT INTO / @v = … don't count

    def test_insert_exec_batch(self, batch1_analyzer):
        rel = batch1_analyzer.program("dbo.usp_processorderbatch").locals["#batch"]
        assert {c.name: c.derives for c in rel.columns.values()} == {
            c: {f"ocol:dbo.usp_getordersbystatus.rs1.{c}"} for c in ("orderid", "customerid", "status", "subtotal")}

    def test_insert_exec_dir(self, batch1_analyzer):
        rel = batch1_analyzer.program("dbo.usp_archiveclosedorders").locals["#dir"]
        assert [(c.name, c.derives) for c in rel.columns.values()] == [
            (c, {f"ocol:dbo.usp_listcustomerdirectory.rs1.{c}"})
            for c in ("customerid", "customercode", "fullname", "email", "loyaltytier", "createdat")]

    def test_positional_insert_select_star(self, batch1_analyzer):
        w = batch1_analyzer.program("dbo.usp_archiveclosedorders").writes()
        cols = ("orderid", "customerid", "orderdate", "status", "subtotal", "netamount")
        for c in cols:
            assert w[f"column:dbo.orderarchive.{c}"].derives == {f"column:dbo.orders.{c}"}
            assert w[f"column:dbo.orderarchive.{c}"].positional

    def test_insert_exec_count_mismatch(self, batch1_analyzer):
        st = batch1_analyzer.analyze_sql(
            "CREATE TABLE #two (a INT, b INT);\nINSERT INTO #two EXEC dbo.usp_GetOrdersByStatus 'Open'")[1]
        assert any(w.startswith("insert_exec_count_mismatch") for w in st.warnings)
        assert st.calls[0].insert_exec_target == "#two"

    def test_insert_exec_into_table(self, batch1_analyzer):
        st = batch1_analyzer.analyze_sql(
            "INSERT INTO dbo.OrderSummary (OrderId, CustomerId, CurrentStatus, StatusRank)\n"
            "EXEC dbo.usp_GetOrdersByStatus @Status = 'Open'")[0]
        w = st.writes["column:dbo.ordersummary.currentstatus"]
        assert w.derives == {"ocol:dbo.usp_getordersbystatus.rs1.status"} and "insert_exec" in w.ops
        assert st.calls[0].insert_exec_target == "table:dbo.ordersummary"


# --- L: local relations, variables, dynamic SQL -----------------------------------------------------------
class TestLocalRelationsAndVariables:
    def test_select_into_temp(self, batch1_analyzer):
        rel = batch1_analyzer.program("dbo.usp_processorderbatch").locals["#temporders"]
        assert [c.name for c in rel.columns.values()] == ["orderid", "customerid", "status", "shippedat"]
        assert rel.key == "__local__.dbo.usp_processorderbatch.#temporders"

    def test_transitive_temp_to_persisted(self, batch1_analyzer):
        w = batch1_analyzer.program("dbo.usp_processorderbatch").writes()
        assert w["column:dbo.ordersummary.currentstatus"].derives == {ORDERS_STATUS}

    def test_same_temp_name_isolated(self, batch1_analyzer):
        an = batch1_analyzer
        a = an.analyze_sql("SELECT o.Status INTO #t FROM dbo.Orders o", program=ObjectName("p1"))
        b = an.analyze_sql("SELECT c.Email AS Status INTO #t FROM dbo.Customers c;\n"
                           "INSERT INTO dbo.OrderSummary (CurrentStatus) SELECT t.Status FROM #t t",
                           program=ObjectName("p2"))
        assert b[1].writes["column:dbo.ordersummary.currentstatus"].derives == {"column:dbo.customers.email"}
        assert a[0].local_writes.keys() != b[0].local_writes.keys()

    def test_table_variable(self, batch1_analyzer):
        rel = batch1_analyzer.program("dbo.usp_runnightlyorderetl").locals["@processed"]
        assert rel.kind == "table_var"
        assert rel.columns["orderid"].derives == {"ocol:dbo.fn_getactiveordersbycustomer.orderid"}

    def test_inherited_temp(self, m3_model):
        child = m3_model.program("dbo.usp_child")
        assert child.inherited == {"#work"} and child.missing_locals == set() and child.unresolved == []
        w = child.writes()["column:dbo.auditlog.entityid"]
        assert w.derives == {"column:dbo.customers.customerid"}
        assert "inherited" in child.reads()["column:dbo.customers.customerid"].via

    def test_temp_without_creator_is_unresolved(self, m3_model):
        pl = m3_model.program("dbo.usp_orphan")
        assert pl.missing_locals == {"#nocreator"} and "#nocreator" in pl.unresolved

    def test_global_temp_links_writer_and_reader(self, m3_model):
        writer, reader = m3_model.program("dbo.usp_globalwriter"), m3_model.program("dbo.usp_globalreader")
        assert writer.writes()["temp:##shared.code"].derives == {"column:dbo.customers.customercode"}
        assert "temp:##shared" in writer.writes()
        assert "temp:##shared.code" in reader.reads() and reader.unresolved == []   # reader sorts before writer
        assert m3_model.analyzer.globals.get("##shared").created_by == "dbo.usp_globalwriter"

    def test_scalar_variable_lineage(self, batch1_analyzer):
        v = batch1_analyzer.program("dbo.usp_processorderbatch").variables
        assert v["@laststatus"].derives == {ORDERS_STATUS}
        assert v["@note"].data_type == "nvarchar(400)" and v["@status"].direction == "in"

    def test_variable_flows_into_write(self, batch1_analyzer):
        stmts = batch1_analyzer.analyze_sql(
            "DECLARE @s VARCHAR(20);\nSELECT @s = o.Status FROM dbo.Orders o;\n"
            "UPDATE dbo.OrderSummary SET CurrentStatus = @s")
        assert stmts[2].writes["column:dbo.ordersummary.currentstatus"].derives == {ORDERS_STATUS}

    def test_dynamic_assembly(self, m3_model):
        d = next(x for x in m3_model.program("dbo.usp_dyn").dynamic if x.kind == "exec_string" and x.placeholders)
        assert d.text == "SELECT Email FROM dbo.Customers WHERE  __dyn_1__  = 1" and d.parsed

    def test_dynamic_reads(self, m3_model):
        pl = m3_model.program("dbo.usp_dyn")
        assert "dynamic" in pl.reads()["column:dbo.customers.email"].via
        assert {"dynamic", "dynamic_unresolved"} <= pl.object_reads()["table:dbo.customers"].via
        assert "dynamic" in pl.reads()["column:dbo.shipments.carrier"].via        # EXEC ('literal')

    def test_unparseable_dynamic_falls_back_to_literal_scan(self, batch1_analyzer):
        st = batch1_analyzer.analyze_sql("EXEC sp_executesql N'DBCC CHECKTABLE (''Orders'')'")[0]
        d = st.dynamic[0]
        assert not d.parsed and "table:dbo.orders" in d.literal_mentions
        assert "literal" in st.object_reads["table:dbo.orders"].via

    def test_search_customers(self, batch1_analyzer):
        pl = batch1_analyzer.program("dbo.usp_searchcustomers")
        d = pl.dynamic[0]
        assert d.placeholders == 1 and d.parsed and d.line == 41
        assert {"dynamic", "dynamic_unresolved"} <= pl.object_reads()["table:dbo.customers"].via
        assert pl.reads()["column:dbo.customers.fullname"].clauses >= {"select", "where"}


# ============================================================================================================
# M5 — Batch 2 extractor (group M), type contacts, SQL types
# ============================================================================================================

import json  # noqa: E402
from pathlib import Path  # noqa: E402

from spire.sql import sqltypes  # noqa: E402
from spire.sql.batch2_extractor import extract_events  # noqa: E402

B2 = Path(__file__).parent / "fixtures" / "batch2"


def _events(model, sql: str):
    return extract_events(model, [SqlSourceFile.from_text("m.sql", sql)])


class TestBatch2Extractor:
    @pytest.mark.parametrize("name", ["b2_01", "b2_02", "b2_03", "b2_04", "b2_05", "b2_06"])
    def test_fixture_events(self, batch1_model, fixtures_dir, name):
        want = json.loads((fixtures_dir / "expected" / f"{name}.json").read_text(encoding="utf-8"))
        res = extract_events(batch1_model, [B2 / want["file"]])
        assert [(e.type, e.target, sorted(e.flags)) for e in res.events] == [
            (w["type"], w["target"], sorted(w["flags"])) for w in want["events"]]
        assert all(e.resolved for e in res.events) and not res.warnings

    def test_full_migration(self, batch1_model):
        res = extract_events(batch1_model, [B2 / "00_full_migration.sql"])
        assert [e.type for e in res.events] == [
            "DROP_COLUMN", "TYPE_CHANGE", "RENAME_COLUMN", "TYPE_CHANGE", "DROP_COLUMN", "NULLABILITY_TIGHTENED",
            "DROP_CONSTRAINT", "OBJECT_REDEFINED", "TYPE_CHANGE"]
        assert len({e.id for e in res.events}) == 9 and [e.index for e in res.events] == list(range(9))
        # Status was renamed to OrderStatus earlier in the same migration
        assert "target_renamed_earlier" in res.events[-1].flags

    def test_lines_are_file_absolute(self, batch1_model):
        evs = extract_events(batch1_model, [B2 / "04_schemabound_lock.sql"]).events
        assert [(e.start_line, e.source_file) for e in evs] == [(1, "04_schemabound_lock.sql"),
                                                                (3, "04_schemabound_lock.sql")]
        assert evs[0].statement == "ALTER TABLE dbo.Orders ALTER COLUMN SubTotal DECIMAL(18,2) NOT NULL;"

    def test_type_change_details(self, batch1_model):
        ev = extract_events(batch1_model, [B2 / "06_status_to_int.sql"]).events[0]
        assert ev.before["data_type"] == "varchar(20)" and ev.before["nullable"] is False
        assert ev.after == {"table": "table:dbo.orders", "column": "status", "data_type": "int", "nullable": True}

    @pytest.mark.parametrize("sql,type_,flags", [
        ("ALTER TABLE dbo.Orders ALTER COLUMN Status VARCHAR(10) NOT NULL", "TYPE_CHANGE",
         ["data_conversion_risk", "narrowing"]),
        ("ALTER TABLE dbo.Orders ALTER COLUMN Status VARCHAR(40) NOT NULL", "TYPE_CHANGE", ["widening"]),
        ("ALTER TABLE dbo.Orders ALTER COLUMN Status VARCHAR(20) NULL", "TYPE_CHANGE", ["nullability_relaxed"]),
        ("ALTER TABLE dbo.Orders ALTER COLUMN Status VARCHAR(20)", "TYPE_CHANGE",
         ["implicit_nullability_change", "nullability_relaxed"]),
        ("ALTER TABLE dbo.Customers ALTER COLUMN Email VARCHAR(200) NOT NULL", "NULLABILITY_TIGHTENED",
         ["data_validation_required"]),
        ("ALTER TABLE dbo.Customers ALTER COLUMN Email VARCHAR(300) NOT NULL", "TYPE_CHANGE",
         ["data_validation_required", "widening"]),
        ("ALTER TABLE dbo.Orders ADD Region VARCHAR(10) NULL", "ADD_COLUMN", []),
        ("DROP TABLE dbo.Shipments", "DROP_TABLE", []),
        ("DROP PROCEDURE dbo.usp_WriteAuditEntry", "DROP_OBJECT", []),
        ("ALTER TABLE dbo.Orders DROP CONSTRAINT IX_Orders_CustomerId_OrderDate", "DROP_CONSTRAINT", []),
    ])
    def test_statement_kinds(self, batch1_model, sql, type_, flags):
        ev = _events(batch1_model, sql).events[0]
        assert (ev.type, sorted(ev.flags), ev.resolved) == (type_, flags, True)

    @pytest.mark.parametrize("sql", [
        "EXEC sp_rename N'[dbo].[Orders].[Status]', N'OrderStatus', N'COLUMN'",
        "EXEC sp_rename 'Orders.Status', 'OrderStatus', 'column'",
        "EXECUTE sp_rename @objname = N'dbo.Orders.Status', @newname = N'OrderStatus', @objtype = N'COLUMN'",
        "EXEC sp_rename @newname = 'OrderStatus', @objname = 'SpireSales.dbo.Orders.Status', @objtype = 'COLUMN'",
    ])
    def test_sp_rename_column_variants(self, batch1_model, sql):
        ev = _events(batch1_model, sql).events[0]
        assert (ev.type, ev.target, ev.after) == ("RENAME_COLUMN", "column:dbo.orders.status", {"column": "orderstatus"})

    def test_sp_rename_table_and_index(self, batch1_model):
        res = _events(batch1_model, "EXEC sp_rename 'dbo.Orders', 'SalesOrders'\nGO\n"
                                    "EXEC sp_rename N'dbo.Orders.IX_Orders_CustomerId_OrderDate', N'IX_x', N'INDEX'")
        assert [(e.type, e.target) for e in res.events] == [("RENAME_TABLE", "table:dbo.orders")]
        assert any("INDEX" in w for w in res.warnings)

    def test_rolling_catalog(self, batch1_model):
        res = _events(batch1_model, "EXEC sp_rename 'dbo.Orders', 'SalesOrders';\nGO\n"
                                    "EXEC sp_rename 'dbo.SalesOrders.Status', 'OrderStatus', 'COLUMN';\nGO\n"
                                    "ALTER TABLE dbo.SalesOrders ALTER COLUMN OrderStatus INT NOT NULL;\nGO\n"
                                    "ALTER TABLE dbo.SalesOrders DROP COLUMN OrderStatus;")
        assert [(e.type, e.target) for e in res.events] == [
            ("RENAME_TABLE", "table:dbo.orders"), ("RENAME_COLUMN", "column:dbo.orders.status"),
            ("TYPE_CHANGE", "column:dbo.orders.status"), ("DROP_COLUMN", "column:dbo.orders.status")]
        assert all(e.resolved for e in res.events) and not any("renamed" in f for e in res.events for f in e.flags)

    def test_synonym_alter_table_target(self, batch1_model):
        res = _events(batch1_model, "ALTER TABLE dbo.syn_Orders DROP COLUMN SubTotal, OrderDate")
        assert [(e.type, e.target, e.via_synonym) for e in res.events] == [
            ("DROP_COLUMN", "column:dbo.orders.subtotal", "synonym:dbo.syn_orders"),
            ("DROP_COLUMN", "column:dbo.orders.orderdate", "synonym:dbo.syn_orders")]
        assert len({e.id for e in res.events}) == 2
        ev = _events(batch1_model, "ALTER TABLE dbo.syn_RemoteOrders DROP COLUMN Status").events[0]
        assert not ev.resolved

    def test_unresolved_targets(self, batch1_model):
        res = _events(batch1_model, "ALTER TABLE dbo.Nope DROP COLUMN X\nGO\n"
                                    "ALTER TABLE dbo.Orders ALTER COLUMN Nope INT\nGO\n"
                                    "ALTER TABLE dbo.Orders DROP CONSTRAINT DF_Nope")
        assert [e.resolved for e in res.events] == [False, False, False]

    def test_redefinition_contract_diff(self, batch1_model):
        ev = _events(batch1_model, "ALTER PROCEDURE dbo.usp_GetOrdersByStatus @Status VARCHAR(20), @Limit INT AS\n"
                                   "    SELECT o.OrderId, o.Status FROM dbo.Orders AS o WHERE o.Status = @Status;").events[0]
        assert (ev.type, ev.target) == ("OBJECT_REDEFINED", "proc:dbo.usp_getordersbystatus")
        d = ev.diff
        assert d["signature"] == {"added": ["@limit"], "removed": [], "changed": [], "added_required": ["@limit"]}
        assert d["result_sets"]["after"] == [["orderid", "status"]] and d["result_sets"]["changed"]
        assert d["reads"]["removed"] == ["column:dbo.orders.customerid", "column:dbo.orders.subtotal"]
        assert set(ev.flags) == {"signature_changed", "result_sets_changed"}

    def test_redefinition_radius(self, batch1_model, batch1_graph):
        from spire.graph.cascade import blast_radius

        ev = _events(batch1_model, "ALTER PROCEDURE dbo.usp_GetOrdersByStatus @Status VARCHAR(20) AS\n"
                                   "    SELECT o.OrderId, o.Status FROM dbo.Orders AS o WHERE o.Status = @Status;").events[0]
        br = blast_radius(batch1_graph, batch1_model, ev)
        x = br.node("proc:dbo.usp_processorderbatch")   # INSERT INTO #Batch EXEC …: 4 columns → 2
        assert x.severity == "hard" and "insert_exec_count_mismatch" in x.flags
        assert "proc:dbo.usp_runnightlybatch" in br   # a hard callee inside TRY
        assert br.node("proc:dbo.usp_runnightlybatch").severity == "soft"

    def test_new_object_and_data_statements_are_not_events(self, batch1_model):
        res = _events(batch1_model, "CREATE PROCEDURE dbo.usp_New AS SELECT 1;\nGO\n"
                                    "UPDATE dbo.Orders SET Status = 'Open';\nGO\nCREATE TABLE dbo.T2 (a INT);")
        assert res.events == [] and len(res.warnings) == 3


class TestTypeContacts:
    def _cmp(self, model, pid):
        return [(c.op, c.left.kind, c.left.text, c.right.kind, c.right.text, c.line)
                for c in model.programs[pid].comparisons]

    def test_literal_through_cte_alias_chain(self, batch1_model):
        c = next(c for c in batch1_model.programs["proc:dbo.usp_refreshstatusranking"].comparisons
                 if c.right.kind == "literal" and c.right.text == "Closed")
        assert c.left.refs == {"column:dbo.orders.status"} and c.left.direct and c.op == "<>" and c.line == 72

    def test_set_assignment_and_parameter(self, batch1_model):
        got = self._cmp(batch1_model, "proc:dbo.usp_processorderbatch")
        assert ("set", "column", "o.Status", "literal", "Shipped", 41) in got
        assert ("=", "column", "o.Status", "variable", "@status", 44) in got
        assert ("assign", "variable", "@laststatus", "column", "t.Status", 47) in got

    def test_tvf_argument_contact(self, batch1_model):
        c = next(c for c in batch1_model.programs["proc:dbo.usp_runnightlyorderetl"].comparisons if c.op == "arg")
        assert c.left.kind == "parameter" and c.left.data_type == "varchar(20)"
        assert c.right.refs == {"column:dbo.customers.customercode"} and c.clause == "apply_arg"

    def test_insert_values_and_in_list(self, batch1_analyzer):
        st = batch1_analyzer.analyze_sql(
            "INSERT INTO dbo.Orders (CustomerId, Status, SubTotal) VALUES (1, 'Open', 0);\n"
            "SELECT o.OrderId FROM dbo.Orders o WHERE o.Status IN ('Open', 'Closed') AND o.CustomerId > 3;")
        vals = [(c.left.refs, c.right.text) for c in st[0].comparisons]
        assert (frozenset({"column:dbo.orders.status"}), "Open") in vals and len(vals) == 3
        ins = [(c.op, c.right.text) for c in st[1].comparisons]
        assert ins == [("in", "Open"), ("in", "Closed"), (">", "3")]

    def test_variable_compare_is_not_a_column(self, batch1_model):
        c = next(c for c in batch1_model.programs["proc:dbo.usp_runnightlybatch"].comparisons)
        assert c.left.kind == "variable" and c.left.refs == {"ocol:dbo.usp_processorderbatch.@laststatus"}

    def test_select_into_relation_is_inferred(self, batch1_model):
        locs = batch1_model.programs["proc:dbo.usp_processorderbatch"].locals
        assert locs["#temporders"].inferred and not locs["#batch"].inferred


class TestSqlTypes:
    @pytest.mark.parametrize("old,new,want", [
        ("varchar(20)", "int", "family_change"), ("decimal(12,2)", "decimal(18,2)", "widening"),
        ("decimal(18,2)", "decimal(12,2)", "narrowing"), ("varchar(20)", "varchar(10)", "narrowing"),
        ("varchar(20)", "varchar(max)", "widening"), ("int", "bigint", "widening"), ("int", "int", "same"),
        ("bigint", "int", "narrowing"), ("int", "decimal(5,2)", "narrowing"), ("datetime2(0)", "date", "narrowing"),
        ("nvarchar(100)", "varchar(100)", "widening"), (None, "int", "unknown"),
    ])
    def test_compare(self, old, new, want):
        assert sqltypes.compare(old, new) == want

    @pytest.mark.parametrize("value,is_string,target,ok", [
        ("Shipped", True, "int", False), ("", True, "int", True), ("42", True, "int", True),
        ("4.2", True, "decimal(5,2)", True), ("x", True, "decimal(5,2)", False), ("3", False, "int", True),
        ("2024-01-31", True, "datetime2(0)", True), ("soon", True, "date", False), ("1", False, "varchar(5)", True),
        ("abc", True, "varchar(2)", True),
    ])
    def test_literal_converts(self, value, is_string, target, ok):
        assert sqltypes.literal_converts(value, is_string, target) is ok

    def test_conflicts_and_narrower(self):
        assert sqltypes.conflicts("int", "varchar(20)") and not sqltypes.conflicts("int", "bigint")
        assert sqltypes.conflicts("varchar(40)", "varchar(20)") and not sqltypes.conflicts("varchar(20)", "nvarchar(40)")
        assert sqltypes.narrower("decimal(12,2)", "decimal(18,2)") and not sqltypes.narrower("decimal(18,2)", "int")
        assert sqltypes.narrower("varchar(20)", "varchar(max)") and sqltypes.narrower("int", "float")
