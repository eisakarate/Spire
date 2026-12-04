"""T-SQL parser tests (PLAN.md §8.3-A).

M0: ``TestSqlglotContract`` pins how sqlglot (pyproject pins the version) parses every T-SQL construct the
parser relies on — both the ones handled natively and the ones that need Spire's own fallbacks. A sqlglot
upgrade that changes any of these shapes fails here first, before lineage silently degrades.

M1: ``TestGoSplitting``, ``TestIdentifiers``, ``TestBatchHeader``, ``TestFlags`` (batching.py, identifiers.py,
lexer.py, flags.py). Groups C–M (catalog, alias resolution, ...) are added from M2 onward.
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
