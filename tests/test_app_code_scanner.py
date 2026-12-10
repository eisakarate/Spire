"""Application code (PLAN.md §10): scanners (M11, groups A–E of §10.7, plus discovery and settings), the
app graph, cascade and ranking (M12, groups F–H), and the Qdrant index and LLM audit of app candidates
(M13, group I: fake Ollama; the three app ``audit_cases`` also run ``live``).
"""

from __future__ import annotations

import textwrap
from importlib.metadata import version
from pathlib import Path

import pytest

from spire.code.app_loader import scan_app
from spire.code.csharp_scanner import LANGUAGE, parser
from spire.code.embedded_sql import Piece, exec_args, normalize, rewrite_odbc_call
from spire.code.models import CONFIDENCE_WEIGHTS, AppModel
from spire.code.sources import CodeSource, discover, glob_match, python_module
from spire.config import load_settings
from spire.sql.batch1_loader import load_batch1

APP = Path(__file__).parent / "fixtures" / "app"
REPO = "cs_method:SpireSales.Data.OrderRepository."
SVC = "py_function:order_service."


# ------------------------------------------------------------------------------------------------ helpers


@pytest.fixture(scope="module")
def fixture_app(batch1_model) -> AppModel:
    return scan_app(batch1_model, discover([APP]).code)


@pytest.fixture
def scan(batch1_model):
    def run(code: str, name: str = "Snippet.cs", module: str | None = None) -> AppModel:
        src = CodeSource.from_text(name, textwrap.dedent(code).lstrip("\n"), module=module)
        return scan_app(batch1_model, [src])
    return run


def line_of(code: str, needle: str, nth: int = 1) -> int:
    lines = textwrap.dedent(code).lstrip("\n").splitlines()
    hits = [i + 1 for i, ln in enumerate(lines) if needle in ln]
    return hits[nth - 1]


def sources(app: AppModel, kind: str, target: str) -> set[str]:
    return {r.source for r in app.edges(kind, target=target)}


def no_phantoms(app: AppModel, model) -> None:
    known = model.catalog.node_ids() | set(model.ocols())
    assert {r.source for r in app.refs.values()} <= known
    assert all(r.target in app.nodes for r in app.refs.values())


CTX = """
using Microsoft.EntityFrameworkCore;
namespace Shop.Data
{
    public class ShopContext : DbContext
    {
        public DbSet<Invoice> Orders { get; set; }
    }
    public class Invoice
    {
        public int OrderId { get; set; }
        public string Status { get; set; }
        [NotMapped] public string Display { get; set; }
        public Customer Buyer { get; set; }
        public ICollection<Customer> Others { get; set; }
        public decimal Total => SubTotal;
    }
}
"""


# ================================================================================================ A


class TestTreeSitterContract:
    """Locks the tree-sitter-c-sharp node types and field names the scanner relies on."""

    SRC = textwrap.dedent('''
        namespace A.B;
        [Table("Orders", Schema = "dbo")]
        public class C : DbContext {
            public DbSet<Order> Orders { get; set; }
            public string? Name { get; set; }
            private const string T = "dbo.Orders";
            void M(int x) {
                var a = "x\\n" + T;
                var b = @"multi
                line";
                var c = $"SELECT {x}";
                var d = """
                    raw
                    """;
                var e = new SqlCommand("dbo.p", conn) { CommandType = CommandType.StoredProcedure };
                var f = new { P = 1, Q };
                var g = reader["Col"];
                var h = _db.Orders.Where(o => o.Status == "Open").ToList();
                var q = from o in _db.Orders where o.Status == "x" select o;
            }
        }
    ''')

    @pytest.fixture(scope="class")
    @classmethod
    def tree(cls):
        return parser().parse(cls.SRC.encode())

    @staticmethod
    def types_and_fields(tree) -> tuple[set[str], set[str]]:
        types, fields, stack = set(), set(), [tree.root_node]
        while stack:
            n = stack.pop()
            types.add(n.type)
            for i, c in enumerate(n.children):
                f = n.field_name_for_child(i)
                if f:
                    fields.add(f"{n.type}.{f}")
                stack.append(c)
        return types, fields

    def test_pinned_versions(self):
        assert version("tree-sitter") == "0.27.0"
        assert version("tree-sitter-c-sharp") == "0.24.0"
        assert LANGUAGE.abi_version >= 14

    def test_parses_without_errors(self, tree):
        assert not tree.root_node.has_error

    def test_node_types(self, tree):
        types, _ = self.types_and_fields(tree)
        assert {
            "file_scoped_namespace_declaration", "class_declaration", "base_list", "attribute_list", "attribute",
            "attribute_argument_list", "attribute_argument", "property_declaration", "accessor_list", "generic_name",
            "type_argument_list", "nullable_type", "field_declaration", "modifier", "method_declaration",
            "variable_declarator", "string_literal", "string_literal_content", "escape_sequence",
            "verbatim_string_literal", "interpolated_string_expression", "interpolation", "string_content",
            "raw_string_literal", "raw_string_content", "binary_expression", "object_creation_expression",
            "initializer_expression", "assignment_expression", "anonymous_object_creation_expression",
            "element_access_expression", "bracketed_argument_list", "invocation_expression", "argument_list",
            "argument", "member_access_expression", "lambda_expression", "implicit_parameter", "query_expression",
            "from_clause", "where_clause", "select_clause",
        } <= types

    def test_field_names(self, tree):
        _, fields = self.types_and_fields(tree)
        assert {
            "file_scoped_namespace_declaration.name", "class_declaration.name", "class_declaration.body",
            "attribute.name", "attribute_argument.name", "property_declaration.type", "property_declaration.name",
            "property_declaration.accessors", "method_declaration.name", "method_declaration.body",
            "variable_declarator.name", "invocation_expression.function", "invocation_expression.arguments",
            "member_access_expression.expression", "member_access_expression.name",
            "object_creation_expression.type", "object_creation_expression.arguments",
            "object_creation_expression.initializer", "assignment_expression.left", "assignment_expression.right",
            "binary_expression.left", "binary_expression.operator", "binary_expression.right",
            "lambda_expression.parameters", "lambda_expression.body", "element_access_expression.subscript",
            "from_clause.name",
        } <= fields


# ================================================================================================ B


class TestCSharpMappings:
    def test_attribute_mapping(self, fixture_app):
        order = "cs_class:SpireSales.Data.Order"
        t = fixture_app.edge("app_maps_entity", "table:dbo.orders", order)
        assert t.attrs["mapping"] == "attribute" and t.lines == {9} and t.weight == 1.0
        st = fixture_app.edge("app_maps_entity", "column:dbo.orders.status", order)
        assert st.attrs == {"property": "OrderStatus", "clr_type": "string", "nullable": False, "mapping": "attribute"}
        assert st.lines == {14}
        assert sources(fixture_app, "app_maps_entity", order) == {
            "table:dbo.orders", "column:dbo.orders.orderid", "column:dbo.orders.customerid",
            "column:dbo.orders.status", "column:dbo.orders.subtotal", "column:dbo.orders.orderdate"}
        assert fixture_app.nodes[order].class_role == "entity"

    def test_fluent_and_convention_mapping(self, fixture_app):
        cust = "cs_class:SpireSales.Data.Customer"
        assert fixture_app.edge("app_maps_entity", "table:dbo.customers", cust).attrs["mapping"] == "fluent"
        full = fixture_app.edge("app_maps_entity", "column:dbo.customers.fullname", cust)
        assert full.attrs["property"] == "Name" and full.attrs["mapping"] == "fluent" and 36 in full.lines
        code = fixture_app.edge("app_maps_entity", "column:dbo.customers.customercode", cust)
        assert code.attrs["mapping"] == "convention"
        assert fixture_app.edge("app_maps_entity", "column:dbo.customers.email", cust).attrs["nullable"] is True
        mapped = sources(fixture_app, "app_maps_entity", cust)
        assert "column:dbo.customers.loyaltytier" not in mapped and "column:dbo.customers.createdat" not in mapped

    def test_roles_ids_and_structure(self, fixture_app):
        n = fixture_app.nodes
        assert n["cs_class:SpireSales.Data.SalesContext"].class_role == "context"
        repo = n["cs_class:SpireSales.Data.OrderRepository"]
        assert repo.class_role == "repository" and repo.framework_tags == {"ef_core", "dapper", "ado_net"}
        assert fixture_app.children(repo.id) == sorted(REPO + m for m in (
            "GetOpenOrdersAsync", "FindByCodeAsync", "CloseOrderAsync", "CountShipped", "ProcessBatchAsync",
            "SearchCustomersAsync", "GetCurrentStatusAsync"))
        m = n[REPO + "CountShipped"]
        assert (m.start_line, m.end_line, m.file_path, m.language) == (64, 73, "csharp/OrderRepository.cs", "csharp")
        assert m.signature == "public int CountShipped()" and m.parent == repo.id

    def test_dbset_convention_and_skipped_properties(self, scan, batch1_model):
        app = scan(CTX)
        inv = "cs_class:Shop.Data.Invoice"
        t = app.edge("app_maps_entity", "table:dbo.orders", inv)
        assert t.attrs["mapping"] == "convention"                    # DbSet<Invoice> Orders → dbo.Orders
        assert sources(app, "app_maps_entity", inv) == {"table:dbo.orders", "column:dbo.orders.orderid",
                                                        "column:dbo.orders.status"}
        assert app.nodes["cs_class:Shop.Data.ShopContext"].class_role == "context"
        no_phantoms(app, batch1_model)

    def test_class_name_convention_via_fluent_entity(self, scan):
        app = scan("""
            class Ctx : DbContext {
                protected override void OnModelCreating(ModelBuilder b) {
                    b.Entity<Customers>(e => { e.Property(c => c.Display).HasColumnName("FullName"); });
                }
            }
            class Customers { public int CustomerId { get; set; } public string Display { get; set; } }
        """)
        assert app.edge("app_maps_entity", "table:dbo.customers", "cs_class:Customers").attrs["mapping"] == "convention"
        assert app.edge("app_maps_entity", "column:dbo.customers.fullname", "cs_class:Customers") \
                  .attrs["mapping"] == "fluent"

    def test_unresolved_names_never_create_nodes(self, scan, batch1_model):
        app = scan("""
            [Table("Nope")] public class Ghost { public int Id { get; set; } }
            [Table("Orders")] public class Ord { [Column("NoSuchCol")] public int X { get; set; } }
        """)
        assert "dbo.nope" in app.nodes["cs_class:Ghost"].unresolved_refs
        assert "dbo.orders.nosuchcol" in app.nodes["cs_class:Ord"].unresolved_refs
        assert not app.edges(target="cs_class:Ghost")
        no_phantoms(app, batch1_model)

    def test_ids_keep_case_overloads_and_block_namespaces(self, scan):
        code = """
            namespace Shop.Data {
                public class Repo {
                    public class Inner {
                        public int Count(int a) => new SqlCommand("SELECT COUNT(*) FROM dbo.Orders", c).ExecuteNonQuery();
                    }
                    public int Load(int a) { var cmd = new SqlCommand("SELECT Status FROM dbo.Orders", c); return 1; }
                    public int Load(string a) { var cmd = new SqlCommand("SELECT OrderId FROM dbo.Orders", c); return 1; }
                }
            }
        """
        app = scan(code)
        assert {"cs_method:Shop.Data.Repo.Load", "cs_method:Shop.Data.Repo.Load#2",
                "cs_method:Shop.Data.Repo.Inner.Count", "cs_class:Shop.Data.Repo.Inner"} <= set(app.nodes)
        assert app.nodes["cs_method:Shop.Data.Repo.Load#2"].start_line == line_of(code, "Load(string a)")
        assert app.edge("app_reads", "column:dbo.orders.orderid", "cs_method:Shop.Data.Repo.Load#2")
        assert not app.edge("app_reads", "column:dbo.orders.orderid", "cs_method:Shop.Data.Repo.Load")


# ================================================================================================ C


class TestCSharpDataAccess:
    def test_linq_whole_entity_and_literal(self, fixture_app):
        m = REPO + "GetOpenOrdersAsync"
        reads = fixture_app.edges("app_reads", target=m)
        assert {r.source for r in reads} == {"table:dbo.orders", "column:dbo.orders.orderid",
                                             "column:dbo.orders.customerid", "column:dbo.orders.status",
                                             "column:dbo.orders.subtotal", "column:dbo.orders.orderdate"}
        assert all(r.attrs["whole_entity"] and r.attrs["via_entity"] == "Order" and r.weight == 1.0 for r in reads)
        (cmp,) = fixture_app.nodes[m].comparisons
        assert (cmp.left.refs, cmp.left.data_type, cmp.op, cmp.right.kind, cmp.right.text, cmp.right.is_string,
                cmp.line) == (frozenset({"column:dbo.orders.status"}), "varchar(20)", "=", "literal", "Open", True, 53)

    def test_from_sql_select_star_entity(self, fixture_app):
        m = REPO + "FindByCodeAsync"
        reads = fixture_app.edges("app_reads", target=m)
        assert {r.source for r in reads} >= {f"column:dbo.customers.{c}" for c in (
            "customerid", "customercode", "fullname", "email", "loyaltytier", "createdat")}
        assert all(r.weight == 0.85 and r.attrs["select_star_entity"] for r in reads)
        assert "select_star_entity" in fixture_app.nodes[m].flags
        cmp = fixture_app.nodes[m].comparisons[0]
        assert cmp.right.kind == "variable" and cmp.right.text == "@__p0"      # interpolation → parameter

    def test_raw_sql_write_and_verbatim_lines(self, fixture_app):
        w = fixture_app.edge("app_writes", "column:dbo.orders.status", REPO + "CloseOrderAsync")
        assert w.attrs["op"] == {"update"} and w.weight == 0.85 and w.lines == {61}
        r = fixture_app.edge("app_reads", "column:dbo.orders.status", REPO + "CountShipped")
        assert r.lines == {70} and r.api == "SqlCommand"                  # the WHERE line of the verbatim string
        assert fixture_app.nodes[REPO + "CountShipped"].comparisons[0].line == 70

    def test_stored_procedures(self, fixture_app):
        p = fixture_app.edge("app_calls_proc", "proc:dbo.usp_processorderbatch", REPO + "ProcessBatchAsync")
        assert p.weight == 1.0 and p.attrs["param_bindings"] == {"@status", "@laststatus", "@processedcount"}
        assert p.attrs["output_params"] == {"@laststatus", "@processedcount"} and p.lines == {83}
        s = fixture_app.edge("app_calls_proc", "proc:dbo.usp_searchcustomers", REPO + "SearchCustomersAsync")
        assert s.attrs["param_bindings"] == {"@namepattern", "@sortcolumn"} and s.weight == 1.0
        g = fixture_app.edge("app_calls_proc", "proc:dbo.usp_getcustomerstatusreport", REPO + "GetCurrentStatusAsync")
        assert g.attrs["param_bindings"] == {"@customerid"} and g.attrs["output_params"] == set()

    def test_reader_heuristic(self, fixture_app):
        r = fixture_app.edge("app_reads", "ocol:dbo.usp_getcustomerstatusreport.rs1.currentstatus",
                             REPO + "GetCurrentStatusAsync")
        assert r.weight == 0.5 and r.confidence_source == "heuristic" and r.lines == {107}
        assert r.attrs["clr_type"] == "string"

    def test_no_phantoms_and_weights(self, fixture_app, batch1_model):
        no_phantoms(fixture_app, batch1_model)
        assert {r.weight for r in fixture_app.refs.values()} == set(CONFIDENCE_WEIGHTS.values())

    def test_raw_string_const_and_concatenation(self, scan):
        code = '''
            class R {
                private const string T = "dbo.Orders";
                void A() {
                    var cmd = new SqlCommand("""
                        SELECT OrderId
                        FROM dbo.Orders
                        WHERE CustomerId = @c
                        """, conn);
                }
                void B() {
                    var sql = "SELECT Status FROM " + T;
                    sql += " WHERE SubTotal > 10";
                    var cmd = new SqlCommand(sql, conn);
                }
            }
        '''
        app = scan(code)
        a = app.edge("app_reads", "column:dbo.orders.customerid", "cs_method:R.A")
        assert a.lines == {line_of(code, "WHERE CustomerId")}
        assert app.edge("app_reads", "column:dbo.orders.orderid", "cs_method:R.A").lines == {line_of(code, "SELECT OrderId")}
        assert app.edge("app_reads", "column:dbo.orders.status", "cs_method:R.B").weight == 0.85
        assert app.edge("app_reads", "column:dbo.orders.subtotal", "cs_method:R.B")

    def test_command_text_parameters_and_directions(self, scan):
        app = scan("""
            class R {
                void A() {
                    using var cmd = conn.CreateCommand();
                    cmd.CommandText = "dbo.usp_ProcessOrderBatch";
                    cmd.CommandType = CommandType.StoredProcedure;
                    cmd.Parameters.AddWithValue("@Status", "x");
                    var last = new SqlParameter("@LastStatus", SqlDbType.VarChar, 20);
                    last.Direction = ParameterDirection.Output;
                    cmd.Parameters.Add(last);
                    cmd.Parameters.Add("ProcessedCount", SqlDbType.Int).Direction = ParameterDirection.Output;
                }
            }
        """)
        p = app.edge("app_calls_proc", "proc:dbo.usp_processorderbatch", "cs_method:R.A")
        assert p.attrs["param_bindings"] == {"@status", "@laststatus", "@processedcount"}
        assert p.attrs["output_params"] == {"@laststatus", "@processedcount"}
        assert "ado_net" in app.nodes["cs_method:R.A"].framework_tags

    def test_linq_query_syntax_projection_writes_and_set(self, scan):
        app = scan(CTX + """
            class R {
                void Q() { var q = from o in _db.Orders where o.Status == "Open" select o; }
                void P() { var ids = _db.Orders.Select(o => o.OrderId).ToList(); }
                void W(Invoice i) { _db.Orders.Add(i); _db.SaveChanges(); }
                void S() { var n = _db.Set<Invoice>().Count(o => o.Status != "x"); }
            }
        """)
        q = app.edges("app_reads", target="cs_method:R.Q")
        assert {r.source for r in q} == {"table:dbo.orders", "column:dbo.orders.orderid", "column:dbo.orders.status"}
        assert app.edge("app_reads", "table:dbo.orders", "cs_method:R.Q").attrs["whole_entity"] is True
        assert app.nodes["cs_method:R.Q"].comparisons[0].right.text == "Open"
        p = {r.source for r in app.edges("app_reads", target="cs_method:R.P")}
        assert p == {"table:dbo.orders", "column:dbo.orders.orderid"}          # projection: not the whole entity
        assert app.edge("app_reads", "table:dbo.orders", "cs_method:R.P").attrs["whole_entity"] is False
        w = app.edges("app_writes", target="cs_method:R.W")
        assert {r.source for r in w} == {"table:dbo.orders", "column:dbo.orders.orderid", "column:dbo.orders.status"}
        assert all(r.attrs["op"] == {"insert"} for r in w)
        s = app.nodes["cs_method:R.S"]
        assert app.edge("app_reads", "column:dbo.orders.status", s.id) and s.comparisons[0].op == "<>"

    def test_dapper_text_query_and_dynamic_sql(self, scan):
        code = """
            class R {
                IEnumerable<Order> A(string s) =>
                    conn.Query<Order>("SELECT OrderId FROM dbo.Orders WHERE Status = @Status", new { Status = s });
                void B(string table) { var cmd = new SqlCommand($"SELECT Status FROM {table}", conn); }
                void C(string sql) { var cmd = new SqlCommand(sql, conn); }
                void D() { conn.Execute("dbo.usp_DoesNotExist", commandType: CommandType.StoredProcedure); }
            }
        """
        app = scan(code)
        a = app.edge("app_reads", "column:dbo.orders.status", "cs_method:R.A")
        assert a.weight == 0.85 and "dapper" in app.nodes["cs_method:R.A"].framework_tags
        assert app.nodes["cs_method:R.A"].comparisons[0].right.kind == "variable"
        b = app.nodes["cs_method:R.B"]
        assert {"dynamic_unresolved", "needs_review"} <= b.flags
        assert all(r.weight == 0.5 for r in app.edges(target=b.id))
        c = app.nodes["cs_method:R.C"]
        assert {"dynamic_sql", "needs_review"} <= c.flags and c.unresolved_refs[0].startswith("<dynamic SQL")
        d = app.nodes["cs_method:R.D"]
        assert d.unresolved_refs == ["dbo.usp_doesnotexist"] and not app.edges(target=d.id)


# ================================================================================================ D


class TestPythonMappings:
    def test_sqlalchemy_declarative(self, fixture_app):
        order = "py_class:order_service.Order"
        assert fixture_app.edge("app_maps_entity", "table:dbo.orders", order).lines == {13}
        st = fixture_app.edge("app_maps_entity", "column:dbo.orders.status", order)
        assert st.attrs == {"property": "status", "orm_type": "String(20)", "nullable": False, "mapping": "attribute"}
        assert sources(fixture_app, "app_maps_entity", order) == {
            "table:dbo.orders", "column:dbo.orders.orderid", "column:dbo.orders.customerid",
            "column:dbo.orders.status", "column:dbo.orders.subtotal"}
        assert sources(fixture_app, "app_maps_entity", "py_class:order_service.OrderSummary") == {
            "table:dbo.ordersummary", "column:dbo.ordersummary.orderid", "column:dbo.ordersummary.currentstatus",
            "column:dbo.ordersummary.statusrank"}
        mod = "py_module:order_service"
        assert fixture_app.nodes[mod].framework_tags == {"sqlalchemy", "pyodbc", "pymssql"}
        assert len(fixture_app.children(mod)) == 9                              # 2 classes + 7 functions

    def test_mapped_column_and_table_args_tuple(self, scan):
        app = scan('''
            class Status(Base):
                __tablename__ = "Orders"
                __table_args__ = (Index("ix"), {"schema": "dbo"})
                order_id: Mapped[int] = mapped_column("OrderId", primary_key=True)
                status: Mapped[Optional[str]] = mapped_column(String(20))
                notes = relationship("Note")
        ''', "m.py", "m")
        cls = "py_class:m.Status"
        st = app.edge("app_maps_entity", "column:dbo.orders.status", cls)
        assert st.attrs["orm_type"] == "String(20)" and st.attrs["nullable"] is True
        assert app.edge("app_maps_entity", "column:dbo.orders.orderid", cls).attrs["nullable"] is False

    def test_django_and_sqlmodel(self, scan):
        app = scan('''
            from django.db import models
            from sqlmodel import SQLModel, Field
            class Cust(models.Model):
                name = models.CharField(db_column="FullName", max_length=100)
                customer_code = models.CharField(max_length=20, db_column="CustomerCode")
                class Meta:
                    db_table = "Customers"
            class Ord(SQLModel, table=True):
                __tablename__ = "Orders"
                OrderId: int = Field(primary_key=True)
                Status: str = Field(sa_column=Column("Status", String(20)))
                SubTotal: Optional[float]
                lines: list["Line"] = Relationship()
        ''', "dj.py", "dj")
        assert app.edge("app_maps_entity", "column:dbo.customers.fullname", "py_class:dj.Cust").attrs[
            "orm_type"].startswith("models.CharField")
        assert app.nodes["py_class:dj.Cust"].framework_tags == {"django"}
        assert sources(app, "app_maps_entity", "py_class:dj.Ord") == {
            "table:dbo.orders", "column:dbo.orders.orderid", "column:dbo.orders.status", "column:dbo.orders.subtotal"}
        assert app.edge("app_maps_entity", "column:dbo.orders.subtotal", "py_class:dj.Ord").attrs["nullable"] is True

    def test_plain_classes_are_not_mapped(self, scan):
        app = scan('''
            from dataclasses import dataclass
            from pydantic import BaseModel
            @dataclass
            class Orders:
                Status: str
            class OrderDto(BaseModel):
                Status: str
        ''', "dto.py", "dto")
        assert not app.nodes and not app.refs

    def test_unresolved_columns(self, scan, batch1_model):
        app = scan('''
            class O(Base):
                __tablename__ = "Orders"
                ghost = Column("NoSuch", Integer)
            class G(Base):
                __tablename__ = "Ghosts"
        ''', "u.py", "u")
        assert "dbo.orders.nosuch" in app.nodes["py_class:u.O"].unresolved_refs
        assert "dbo.ghosts" in app.nodes["py_class:u.G"].unresolved_refs
        no_phantoms(app, batch1_model)


# ================================================================================================ E


class TestPythonDataAccess:
    def test_orm_whole_entity(self, fixture_app):
        reads = fixture_app.edges("app_reads", target=SVC + "latest_status")
        assert {r.source for r in reads} == {"table:dbo.orders", "column:dbo.orders.orderid",
                                             "column:dbo.orders.customerid", "column:dbo.orders.status",
                                             "column:dbo.orders.subtotal"}
        assert all(r.attrs["whole_entity"] and r.weight == 1.0 for r in reads)

    def test_embedded_sql(self, fixture_app):
        st = fixture_app.edge("app_reads", "column:dbo.orders.status", SVC + "open_orders")
        assert st.weight == 0.85 and st.lines == {37, 38}                       # adjacent literals keep their lines
        cmps = {(c.left.text, c.op, c.right.kind) for c in fixture_app.nodes[SVC + "open_orders"].comparisons}
        assert cmps == {("o.Status", "<>", "literal"), ("o.CustomerId", "=", "variable")}
        w = fixture_app.edge("app_writes", "column:dbo.orders.status", SVC + "mark_shipped")
        assert w.attrs["op"] == {"update"} and w.lines == {55}
        assert sources(fixture_app, "app_reads", SVC + "customer_report") == {
            "table:dbo.ordersummary", "column:dbo.ordersummary.currentstatus", "column:dbo.ordersummary.statusrank",
            "column:dbo.ordersummary.customerid"}                               # local constant propagated

    def test_procedures(self, fixture_app):
        o = fixture_app.edge("app_calls_proc", "proc:dbo.usp_getordersbystatus", SVC + "orders_by_status")
        assert o.weight == 0.85 and o.attrs["param_bindings"] == {"@status"}
        row = fixture_app.edge("app_reads", "ocol:dbo.usp_getordersbystatus.rs1.status", SVC + "orders_by_status")
        assert row.weight == 0.5 and row.lines == {46}
        r = fixture_app.edge("app_calls_proc", "proc:dbo.usp_refreshstatusranking", SVC + "refresh_rankings")
        assert r.weight == 0.85                                                 # ODBC {CALL} escape
        s = fixture_app.edge("app_calls_proc", "proc:dbo.usp_searchcustomers", SVC + "search_customers")
        assert s.weight == 1.0 and s.attrs["positional_args"] == 2
        assert fixture_app.nodes[SVC + "search_customers"].framework_tags == {"pymssql"}

    @pytest.mark.parametrize("call", [
        'cur.execute("SELECT OrderId FROM dbo.Orders WHERE Status = ?", s)',
        'cur.execute("SELECT OrderId FROM dbo.Orders WHERE Status = %s", (s,))',
        'cur.execute("SELECT OrderId FROM dbo.Orders WHERE Status = %(st)s", {"st": s})',
        'session.execute(text("SELECT OrderId FROM dbo.Orders WHERE Status = :st"), {"st": s})',
        'cur.execute(f"SELECT OrderId FROM dbo.Orders WHERE Status = {s}")',
    ])
    def test_placeholder_styles_are_parameters(self, scan, call):
        app = scan(f"def f(cur, session, s):\n    {call}\n", "p.py", "p")
        f = app.nodes["py_function:p.f"]
        assert app.edge("app_reads", "column:dbo.orders.status", f.id).weight == 0.85
        (cmp,) = f.comparisons
        assert cmp.right.kind == "variable" and cmp.right.text == "@__p0"     # never a literal conflict

    def test_name_holes_format_and_unparsed(self, scan):
        app = scan('''
            def a(cur, table):
                cur.execute(f"SELECT Status FROM {table} WHERE OrderId = ?", 1)
            def b(cur, col):
                cur.execute("SELECT {} FROM dbo.Orders".format(col))
            def c(cur):
                cur.execute("SELEKT Status FROM dbo.Orders WHERE")
        ''', "h.py", "h")
        a = app.nodes["py_function:h.a"]
        assert {"dynamic_unresolved", "needs_review"} <= a.flags
        assert all(r.weight == 0.5 for r in app.edges(target=a.id))
        assert app.edge("app_reads", "table:dbo.orders", "py_function:h.b").weight == 0.85
        c = app.edges(target="py_function:h.c")
        assert c and all(r.weight == 0.5 for r in c) and "needs_review" in app.nodes["py_function:h.c"].flags

    def test_odbc_call_and_callproc(self, scan):
        app = scan('''
            def a(cur):
                cur.execute("{CALL dbo.usp_GetOrdersByStatus(?)}", "x")
            def b(cur, args):
                cur.callproc("dbo.usp_SearchCustomers", args)
            def c(cur):
                cur.callproc("dbo.usp_Missing", ())
        ''', "o.py", "o")
        a = app.edge("app_calls_proc", "proc:dbo.usp_getordersbystatus", "py_function:o.a")
        assert a.attrs["positional_args"] == 1 and a.weight == 0.85
        assert app.edge("app_calls_proc", "proc:dbo.usp_searchcustomers", "py_function:o.b").attrs[
            "positional_args"] is None
        assert app.nodes["py_function:o.c"].unresolved_refs == ["dbo.usp_missing"]

    def test_orm_reads_writes_and_comparisons(self, scan):
        app = scan('''
            class Order(Base):
                __tablename__ = "Orders"
                order_id = Column("OrderId", Integer, primary_key=True)
                status = Column("Status", String(20))
            def q(session):
                return session.execute(select(Order).where(Order.status == "Shipped")).scalars()
            def w(session):
                session.add(Order(status="Open"))
            def t(conn):
                conn.execute(Order.__table__.insert(), [])
            class Repo:
                def ids(self, session):
                    return session.query(Order.order_id).all()
            rows = session_factory().query(Order).all()
        ''', "orm.py", "orm")
        q = "py_function:orm.q"
        assert app.edge("app_reads", "column:dbo.orders.status", q).attrs["whole_entity"] is True
        assert app.nodes[q].comparisons[0].right.text == "Shipped"
        assert {r.attrs["op"] == {"insert"} for r in app.edges("app_writes", target="py_function:orm.w")} == {True}
        assert app.edge("app_writes", "column:dbo.orders.status", "py_function:orm.t")
        ids = app.edges("app_reads", target="py_function:orm.Repo.ids")
        assert {r.source for r in ids} == {"column:dbo.orders.orderid"}
        assert app.nodes["py_function:orm.Repo.ids"].parent == "py_module:orm"
        assert app.edge("app_reads", "column:dbo.orders.status", "py_module:orm")        # module-level code

    def test_django_queries(self, scan):
        app = scan('''
            from django.db import models
            class Cust(models.Model):
                name = models.CharField(db_column="FullName", max_length=100)
                class Meta:
                    db_table = "Customers"
            def a():
                return list(Cust.objects.filter(name="x"))
            def b():
                return Cust.objects.values_list("name")
            def c():
                Cust.objects.create(name="y")
        ''', "dq.py", "dq")
        assert app.edge("app_reads", "column:dbo.customers.fullname", "py_function:dq.a").attrs["whole_entity"]
        assert not app.edge("app_reads", "column:dbo.customers.fullname", "py_function:dq.b")
        assert app.edge("app_writes", "column:dbo.customers.fullname", "py_function:dq.c").attrs["op"] == {"insert"}


# ================================================================================================ embedded SQL


class TestEmbeddedSql:
    def test_line_map_and_inserted_newlines(self):
        n = normalize([Piece("SELECT a ", 10), Piece("FROM t ", 11), Piece("WHERE b = 1", 12)])
        assert n.sql.splitlines() == ["SELECT a ", "FROM t ", "WHERE b = 1"]
        assert n.line_map == [10, 11, 12]
        v = normalize([Piece("\n  SELECT a\n  FROM t", 5)])
        assert v.line_map == [5, 6, 7]

    def test_placeholders_respect_quotes(self):
        n = normalize([Piece("SELECT '?', '%s', ':x', [a?] FROM t WHERE a = ? AND b = %s AND c = :c "
                             "AND d LIKE '50%%' AND e = {0}", 1)], ("qmark", "format", "named", "dotnet"))
        assert n.sql == ("SELECT '?', '%s', ':x', [a?] FROM t WHERE a = @__p0 AND b = @__p1 AND c = @__p2 "
                         "AND d LIKE '50%%' AND e = @__p3")
        assert normalize([Piece("SELECT 100%% FROM t", 1)], ("format",)).sql == "SELECT 100% FROM t"

    def test_value_and_name_holes(self):
        n = normalize([Piece("SELECT a FROM ", 1), Piece(None, 1, "t"), Piece(" WHERE b = ", 1), Piece(None, 1, "x"),
                       Piece(" AND c = '", 1), Piece(None, 1, "y"), Piece("'", 1)])
        assert n.sql == "SELECT a FROM __dyn_1__ WHERE b = @__p0 AND c = ''"
        assert (n.name_holes, n.value_holes, n.quoted_holes) == (1, 1, 1)
        assert normalize([Piece(None, 1, "s"), Piece(".Orders", 1)]).sql == "__dyn_1__.Orders"

    def test_odbc_and_exec_args(self):
        assert rewrite_odbc_call([Piece("{ CALL dbo.p(?, ?) }", 3)]) == [Piece("EXEC dbo.p ?, ?", 3)]
        assert rewrite_odbc_call([Piece("{? = CALL dbo.p}", 3)]) == [Piece("EXEC dbo.p", 3)]
        assert exec_args("EXEC dbo.p @A = 1, @B = @x OUTPUT") == (None, {"@a", "@b"}, {"@b"})
        assert exec_args("EXEC dbo.p 1, 'a,b', f(2, 3)") == (3, set(), set())
        assert exec_args("EXEC dbo.p") == (0, set(), set())


# ================================================================================================ discovery & settings


class TestSourcesAndSettings:
    def test_glob_match(self):
        assert glob_match("bin/Debug/x.cs", "**/bin/**")
        assert glob_match("src/bin/x.cs", "**/bin/**")
        assert glob_match("a/Migrations/2024_init.cs", "**/Migrations/**")
        assert not glob_match("src/binary/x.cs", "**/bin/**")
        assert glob_match(".venv313/lib/x.py", "**/.venv*/**")
        assert glob_match("x.py", "*.py") and not glob_match("a/x.py", "*.py")

    def test_discover(self, tmp_path):
        def put(rel: str, text: str = "x = 1\n") -> None:
            p = tmp_path / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(text.encode())
        put("db/schema.sql", "CREATE TABLE t (a INT);")
        put("Data/Repo.cs", "class R {}")
        put("Data/Migrations/20240101_Init.cs", "class M {}")
        put("bin/Debug/Gen.cs", "class G {}")
        put(".venv/lib/site.py")
        put("app/__init__.py")
        put("app/db/__init__.py")
        put("app/db/repo.py")
        put("scripts/tool.py")
        put("README.md", "# hi")
        put("big.py", "x" * 50)
        found = discover([tmp_path], load_settings(env={}, dotenv_path=None, yaml_path=None,
                                                   code__max_file_bytes=40).code)
        assert [p.name for p in found.sql] == ["schema.sql"]
        assert sorted(s.rel for s in found.code) == ["Data/Repo.cs", "app/__init__.py", "app/db/__init__.py",
                                                     "app/db/repo.py", "scripts/tool.py"]
        assert {s.module for s in found.code if s.language == "python"} == {"app", "app.db", "app.db.repo", "tool"}
        reasons = dict(found.skipped)
        assert reasons["Data/Migrations/20240101_Init.cs"] == "excluded" and reasons["bin/Debug/Gen.cs"] == "excluded"
        assert reasons["README.md"] == "unsupported extension" and reasons["big.py"] == "too large"
        assert any("big.py" in w for w in found.warnings)
        py_only = discover([tmp_path], load_settings(env={"SPIRE_CODE_LANGUAGES": "python"}, dotenv_path=None,
                                                     yaml_path=None).code)
        assert {s.language for s in py_only.code} == {"python"}

    def test_python_module_names(self, tmp_path):
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "__init__.py").write_bytes(b"")
        (tmp_path / "pkg" / "repo.py").write_bytes(b"")
        assert python_module(tmp_path / "pkg" / "repo.py") == "pkg.repo"
        assert python_module(APP / "python" / "order_service.py") == "order_service"
        assert CodeSource.from_text("x/order_service.py", "").module == "order_service"
        with pytest.raises(ValueError):
            CodeSource.from_text("a.js", "")

    def test_settings(self):
        s = load_settings(env={"SPIRE_CODE_EXCLUDE": "**/Generated/**, **/*.g.cs", "SPIRE_CODE_LANGUAGES": "csharp"},
                          dotenv_path=None, yaml_path=None)
        assert s.code.languages == ["csharp"]
        assert s.code.excludes[-2:] == ["**/Generated/**", "**/*.g.cs"] and "**/bin/**" in s.code.excludes
        assert s.code.max_file_bytes == 2 * 1024 * 1024
        prov = {k: src for k, _, src in s.describe()}
        assert prov["code.extra_exclude_globs"] == "env" and prov["code.max_file_bytes"] == "default"

    def test_load_batch1_routes_app_code(self, batch1_sources):
        model = load_batch1([*batch1_sources, APP])
        assert model.app is not None and len(model.app.nodes) == 21
        assert REPO + "CountShipped" in model.app.nodes and SVC + "open_orders" in model.app.nodes
        sql_only = load_batch1(batch1_sources)
        assert sql_only.app is None
        assert set(model.programs) == set(sql_only.programs)


# ================================================================================================ F–H (M12)

import dataclasses  # noqa: E402
import json  # noqa: E402

from spire.graph.builder import build_graph  # noqa: E402
from spire.graph.cascade import blast_radius  # noqa: E402
from spire.graph.model import APP_EDGES, APP_KINDS  # noqa: E402
from spire.graph.ranking import rank_graph  # noqa: E402
from spire.graph.snapshot import hits_snapshot  # noqa: E402
from spire.sql.batch2_extractor import MutationEvent, extract_events  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
APP_EXPECTED = sorted((FIXTURES / "expected").glob("app_b2_*.json"))


@pytest.fixture(scope="module")
def app_model(batch1_sources):
    return load_batch1([*batch1_sources, APP])


@pytest.fixture(scope="module")
def app_graph(app_model):
    sg = build_graph(app_model)
    rank_graph(sg)
    return sg


@pytest.fixture(scope="module")
def app_blast(app_graph, app_model):
    memo: dict = {}

    def get(file: str, index: int = 0):
        if (file, index) not in memo:
            ev = extract_events(app_model, [FIXTURES / "batch2" / file]).events[index]
            memo[(file, index)] = blast_radius(app_graph, app_model, ev)
        return memo[(file, index)]
    return get


def sql_events(model) -> list[tuple[str, int]]:
    out = []
    for f in sorted((FIXTURES / "batch2").glob("0[1-9]_*.sql")):
        out += [(f.name, i) for i in range(len(extract_events(model, [f]).events))]
    return out


def is_app(node_id: str) -> bool:
    return node_id.split(":", 1)[0] in APP_KINDS


# ------------------------------------------------------------------------------------------------ F
class TestAppGraph:
    def test_nodes_and_no_phantom_sql_nodes(self, app_graph, app_model):
        known = app_model.catalog.node_ids() | set(app_model.ocols())
        sql = {n for n in app_graph.g.nodes if not is_app(n)}
        assert sql == known
        apps = {n for n in app_graph.g.nodes if is_app(n)}
        assert apps == set(app_model.app.nodes) and len(apps) == 21
        cs = app_graph.node(REPO + "CountShipped")
        assert cs["partition"] == "program" and cs["language"] == "csharp"
        assert cs["file_path"] == "csharp/OrderRepository.cs" and cs["source_file"] == cs["file_path"]
        assert cs["parent"] == "cs_class:SpireSales.Data.OrderRepository"
        assert app_graph.node("cs_class:SpireSales.Data.OrderRepository")["class_role"] == "repository"
        assert app_graph.node("py_module:order_service")["framework_tags"] == {"sqlalchemy", "pyodbc", "pymssql"}

    def test_app_edges_point_sql_to_app_with_exact_weights(self, app_graph, app_model):
        edges = list(app_graph.edges_of(*APP_EDGES))
        assert len(edges) == len(app_model.app.refs)
        for u, v, d in edges:
            assert not is_app(u) and is_app(v), (u, v)
            ref = app_model.app.edge(d["kind"], u, v)
            assert d["weight"] == ref.weight and d["confidence_source"] == ref.confidence_source
        assert {d["weight"] for _, _, d in edges} == {1.0, 0.85, 0.5}
        for f in APP_EXPECTED:
            g = json.loads(f.read_text(encoding="utf-8"))["graph"]
            for kind, u, v, w in g["edges"]:
                assert app_graph.edge(u, v, kind)["weight"] == w, (f.name, kind, u, v)
            for kind, u, v in g["absent"]:
                assert app_graph.edge(u, v, kind) is None, (f.name, kind, u, v)
        p = app_graph.edge("proc:dbo.usp_processorderbatch", REPO + "ProcessBatchAsync", "app_calls_proc")
        assert p["param_bindings"] == {"@status", "@laststatus", "@processedcount"}
        assert app_graph.edge("proc:dbo.usp_searchcustomers", SVC + "search_customers",
                              "app_calls_proc")["positional_args"] == 2
        assert app_graph.edge("column:dbo.orders.status", REPO + "CountShipped", "app_reads")["lines"] == {70}

    def test_app_contains(self, app_graph):
        repo = "cs_class:SpireSales.Data.OrderRepository"
        assert len(app_graph.consumers(repo, "app_contains")) == 7
        assert len(app_graph.consumers("py_module:order_service", "app_contains")) == 9
        for u, v, _ in app_graph.edges_of("app_contains"):
            assert is_app(u) and is_app(v) and app_graph.node(v)["parent"] == u

    def test_excludes_honoured(self, batch1_sources, tmp_path):
        (tmp_path / "Migrations").mkdir()
        (tmp_path / "Migrations" / "Init.cs").write_bytes(
            (APP / "csharp" / "OrderRepository.cs").read_bytes().replace(b"SpireSales.Data", b"Old.Data"))
        (tmp_path / "Repo.cs").write_bytes((APP / "csharp" / "OrderRepository.cs").read_bytes())
        sg = build_graph(load_batch1([*batch1_sources, tmp_path]))
        assert not any(n.startswith(("cs_class:Old.", "cs_method:Old.")) for n in sg.g.nodes)
        assert REPO + "CountShipped" in sg

    def test_without_app_files_graph_is_unchanged(self, batch1_graph, app_graph):
        sql = {n for n in app_graph.g.nodes if not is_app(n)}
        assert set(batch1_graph.g.nodes) == sql
        sql_edges = {(u, v, k) for u, v, k in app_graph.g.edges(keys=True) if not is_app(u) and not is_app(v)}
        assert set(batch1_graph.g.edges(keys=True)) == sql_edges
        for u, v, k in batch1_graph.g.edges(keys=True):
            assert batch1_graph.g.edges[u, v, k] == app_graph.g.edges[u, v, k]
        assert not any(is_app(n) for n in batch1_graph.g.nodes)


# ------------------------------------------------------------------------------------------------ G
def _app_cases():
    for f in APP_EXPECTED:
        data = json.loads(f.read_text(encoding="utf-8"))
        for e in data["events"]:
            yield pytest.param(data["file"], e, id=f"{f.stem}[{e['index']}]")


class TestAppCascade:
    @pytest.mark.parametrize(("file", "exp"), list(_app_cases()))
    def test_expected(self, app_blast, file, exp):
        br = app_blast(file, exp["index"])
        assert (br.event.type, br.event.target) == (exp["type"], exp["target"])
        hops = {}
        for n in br.nodes.values():
            if is_app(n.node_id):
                hops.setdefault(str(n.hop), set()).add(n.node_id)
        assert hops == {h: set(ids) for h, ids in exp["hops"].items()}
        for nid, sev in exp["severity"].items():
            assert br.node(nid).severity == sev, nid
        for nid, flags in exp["flags_required"].items():
            assert set(flags) <= br.node(nid).flags, (nid, br.node(nid).flags)
        review = {n.node_id for n in br.nodes.values() if is_app(n.node_id) and n.needs_review}
        assert review == set(exp["needs_review"])
        for nid, up in exp["upstream_kind"].items():
            assert br.node(nid).upstream_kind == up and br.node(nid).path_kind == "app", nid
        for nid, causes in exp["causes_required"].items():
            assert set(causes) <= br.node(nid).causes, nid
        for nid, ev in exp.get("evidence", {}).items():
            for flag, lines in ev.items():
                assert set(lines) <= br.node(nid).evidence[flag], (nid, flag)
        for nid in exp["forbidden"]:
            assert nid not in br, nid

    def test_app_nodes_are_leaves_and_paths_start_at_the_target(self, app_blast, app_graph):
        br = app_blast("06_status_to_int.sql")
        for n in br.nodes.values():
            for p in n.paths:
                assert p.nodes[0] == br.event.target
                assert not any(is_app(x) for x in p.nodes[:-1]), p.nodes    # nothing continues from app code
                assert (p.kind == "app") == is_app(n.node_id)
        d = br.to_dict(app_graph)
        card = next(c for c in d["hops"]["1"] if c["node_id"] == REPO + "CountShipped")
        assert card["language"] == "csharp" and card["upstream_kind"] == "schema" and card["path_kind"] == "app"
        assert card["source_file"] == "csharp/OrderRepository.cs"
        sql_card = next(c for c in d["hops"]["1"] if c["node_id"] == "proc:dbo.usp_processorderbatch")
        assert sql_card["language"] == "sql" and sql_card["upstream_kind"] is None

    def test_sql_results_identical_with_and_without_app_files(self, app_blast, blast, app_model):
        events = sql_events(app_model)
        assert len(events) == 9
        for file, i in events:
            with_app, sql_only = app_blast(file, i), blast(file, i)
            sql_nodes = {k: v for k, v in with_app.nodes.items() if not is_app(k)}
            assert set(sql_nodes) == set(sql_only.nodes), (file, i)
            for k, n in sql_only.nodes.items():
                m = sql_nodes[k]
                assert (m.hop, m.severity, m.flags, m.needs_review, m.paths, m.causes) == \
                       (n.hop, n.severity, n.flags, n.needs_review, n.paths, n.causes), (file, i, k)
            assert [b.to_dict() for b in with_app.blockers] == [b.to_dict() for b in sql_only.blockers]
            assert with_app.affected == sql_only.affected

    def _with_app(self, batch1_model, code: str, name: str, module: str | None = None):
        src = CodeSource.from_text(name, textwrap.dedent(code).lstrip("\n"), module=module)
        model = dataclasses.replace(batch1_model, app=scan_app(batch1_model, [src]))
        sg = build_graph(model)
        return model, sg

    @staticmethod
    def _event(model, sql: str):
        from spire.sql.batching import SqlSourceFile
        return extract_events(model, [SqlSourceFile.from_text("m.sql", sql)]).events[0]

    PY = """
        def add_customer(conn, code, name):
            conn.cursor().execute("INSERT INTO dbo.Customers (CustomerCode, FullName) VALUES (?, ?)", code, name)

        def touch(conn, cid):
            conn.cursor().execute("UPDATE dbo.Customers SET Email = ? WHERE CustomerId = ?", None, cid)

        def names(conn):
            return conn.cursor().execute("SELECT FullName FROM dbo.Customers").fetchall()
    """

    def test_add_column_not_null_without_default(self, batch1_model):
        model, sg = self._with_app(batch1_model, self.PY, "crm.py", "crm")
        br = blast_radius(sg, model, self._event(model, "ALTER TABLE dbo.Customers ADD Region INT NOT NULL;"))
        n = br.node("py_function:crm.add_customer")
        assert n.severity == "hard" and "missing_required_column" in n.flags and n.hop == 1
        assert "py_function:crm.names" not in br and "py_function:crm.touch" not in br
        ok = blast_radius(sg, model, self._event(model, "ALTER TABLE dbo.Customers ADD Region INT NOT NULL DEFAULT 0;"))
        assert "py_function:crm.add_customer" not in ok
        nullable = blast_radius(sg, model, self._event(model, "ALTER TABLE dbo.Customers ADD Region INT NULL;"))
        assert not any(is_app(k) for k in nullable.nodes)

    def test_drop_table_reaches_every_reference_hard(self, batch1_model):
        model, sg = self._with_app(batch1_model, self.PY, "crm.py", "crm")
        ev = MutationEvent("e1", "DROP_TABLE", "table:dbo.customers", "DROP TABLE dbo.Customers", "m.sql", 1, 1)
        br = blast_radius(sg, model, ev)
        for f in ("add_customer", "touch", "names"):
            assert br.node(f"py_function:crm.{f}").severity == "hard"

    def test_nullability_tightened_null_write_risk(self, batch1_model):
        model, sg = self._with_app(batch1_model, self.PY, "crm.py", "crm")
        br = blast_radius(sg, model, self._event(model, "ALTER TABLE dbo.Customers ALTER COLUMN Email VARCHAR(200) NOT NULL;"))
        n = br.node("py_function:crm.touch")
        assert n.severity == "soft" and "null_write_risk" in n.flags
        assert "py_function:crm.names" not in br

    def test_heuristic_only_edges_cap_at_soft(self, app_blast):
        br = app_blast("06_status_to_int.sql")
        n = br.node(REPO + "GetCurrentStatusAsync")
        assert n.reach_weight == 0.5 and n.severity == "soft" and n.needs_review


# ------------------------------------------------------------------------------------------------ H
class TestAppRanking:
    def test_container_hubs(self, app_graph):
        hub = lambda n: app_graph.node(n)["hits_hub"]  # noqa: E731
        repo = "cs_class:SpireSales.Data.OrderRepository"
        for m in app_graph.consumers(repo, "app_contains"):
            assert hub(repo) > hub(m), m
        assert hub(repo) > hub("proc:dbo.usp_writeauditentry")
        mod = "py_module:order_service"
        for f in app_graph.consumers(mod, "app_contains"):
            if f.startswith("py_function:"):
                assert hub(mod) > hub(f), f

    def test_orders_stays_top_authority(self, app_graph):
        top = max(app_graph.g.nodes, key=lambda n: app_graph.node(n)["hits_authority"])
        assert top == "table:dbo.orders"

    def test_sql_only_hits_unchanged(self, batch1_graph, fixtures_dir):
        golden = json.loads((fixtures_dir / "expected" / "hits_scores.json").read_text(encoding="utf-8"))
        snap = hits_snapshot(batch1_graph)
        assert set(snap) == set(golden)
        for n, sc in golden.items():
            assert snap[n] == pytest.approx(sc, abs=1e-5), n


class TestCliAppNodes:
    def test_cli_lists_app_nodes(self, capsys):
        from spire.__main__ import main

        rc = main(["analyze", str(FIXTURES / "batch1"), str(APP), "-m", str(FIXTURES / "batch2" / "05_misc.sql")])
        out = capsys.readouterr().out
        assert rc == 0
        assert "21 app objects (2 files)" in out
        assert "C# SpireSales.Data.OrderRepository.SearchCustomersAsync (app via call)  signature_change" in out
        assert "Py order_service.search_customers" in out and "param_count_mismatch" in out



# ------------------------------------------------------------------------------------------------ I (M13)
import httpx  # noqa: E402

from spire.config import load_settings as _load_settings  # noqa: E402
from spire.llm.auditor import Auditor  # noqa: E402
from spire.llm.fake import FakeOllama  # noqa: E402
from spire.llm.ollama_client import OllamaClient  # noqa: E402
from spire.llm.prompts import PROMPT_VERSION  # noqa: E402
from spire.llm.schema import app_fix_parses, audit_format, parse_verdict  # noqa: E402
from spire.llm.slicer import slice_app  # noqa: E402
from spire.vector import HashEmbedder, QdrantStore, SearchFilters, build_documents  # noqa: E402
from spire.vector.qdrant_store import KEYWORD_FIELDS  # noqa: E402

APP_CASES = ["app_cs_clr_type_mismatch", "app_py_signature_change", "app_cs_select_star_fp"]
APP_SRC = {"csharp/OrderRepository.cs": (APP / "csharp" / "OrderRepository.cs").read_text(encoding="utf-8").split("\n"),
           "python/order_service.py": (APP / "python" / "order_service.py").read_text(encoding="utf-8").split("\n")}


def _ollama():
    return _load_settings(env={}, dotenv_path=None, yaml_path=None).ollama


@pytest.fixture(scope="module")
def app_store(app_graph, app_model):
    import asyncio

    store = QdrantStore.in_memory(dim=64)
    asyncio.run(store.index_graph(app_graph, app_model, HashEmbedder(64)))
    return store


class TestAppIndexAndAudit:
    # --- Qdrant ---------------------------------------------------------------------------------------
    def test_app_documents(self, app_graph, app_model):
        docs = {d.node_id: d for d in build_documents(app_graph, app_model)}
        cs = docs[REPO + "CountShipped"].payload
        assert cs["object_type"] == "CS_METHOD" and cs["language"] == "csharp"
        assert cs["object_name"] == "SpireSales.Data.OrderRepository.CountShipped"
        assert cs["reads_tables"] == ["dbo.orders"] and "dbo.orders.status" in cs["reads_columns"]
        assert cs["orm_framework"] == ["ado_net"] and cs["parent"] == "cs_class:SpireSales.Data.OrderRepository"
        assert "SqlCommand" in docs[REPO + "CountShipped"].definition
        pb = docs[REPO + "ProcessBatchAsync"].payload
        assert pb["calls_procs"] == ["dbo.usp_processorderbatch"]
        close = docs[REPO + "CloseOrderAsync"].payload
        assert close["writes_columns"] == ["dbo.orders.status"] and close["writes_tables"] == ["dbo.orders"]
        assert docs["py_class:order_service.Order"].payload["object_type"] == "PY_CLASS"
        assert docs[SVC + "search_customers"].payload["object_type"] == "PY_FUNC"
        assert docs["py_module:order_service"].payload["object_type"] == "PY_MODULE"
        assert docs["cs_class:SpireSales.Data.Order"].payload["object_type"] == "CS_CLASS"
        assert docs["proc:dbo.usp_processorderbatch"].payload["language"] == "sql"
        assert "language: csharp" in docs[REPO + "CountShipped"].embed_header()
        assert len([d for d in docs if is_app(d)]) == 21

    async def test_filters_by_language_and_type(self, app_store, app_graph):
        cs = {n for n in app_graph.g.nodes if n.startswith(("cs_class:", "cs_method:"))}
        assert set(app_store.find(SearchFilters(languages=["csharp"]))) == cs
        py = set(app_store.find(SearchFilters(languages=["python"])))
        assert py == {n for n in app_graph.g.nodes if n.startswith("py_")}
        assert set(app_store.find(SearchFilters(types=["CS_METHOD"]))) == {n for n in cs if n.startswith("cs_method:")}
        sql = set(app_store.find(SearchFilters(languages=["sql"])))
        assert "proc:dbo.usp_processorderbatch" in sql and not any(is_app(n) for n in sql)
        orm = set(app_store.find(SearchFilters(fields={"orm_framework": "sqlalchemy"})))
        assert "py_class:order_service.Order" in orm and SVC + "latest_status" in orm
        readers = set(app_store.find(SearchFilters(languages=["csharp", "python"],
                                                    fields={"reads_columns": "dbo.orders.status"})))
        assert {REPO + "CountShipped", SVC + "open_orders", "cs_class:SpireSales.Data.Order"} <= readers
        with pytest.raises(ValueError):
            SearchFilters(languages=["java"]).conditions()
        assert {"language", "orm_framework", "parent"} <= set(KEYWORD_FIELDS)    # keyword payload indexes

    async def test_exact_search_on_app_names(self, app_store):
        by_name = await app_store.search("SpireSales.Data.OrderRepository.CountShipped", mode="exact")
        assert by_name.ids() == [REPO + "CountShipped"]
        by_id = await app_store.search(SVC + "open_orders", mode="exact")
        assert by_id.ids() == [SVC + "open_orders"]
        sql = await app_store.search("[dbo].[usp_ProcessOrderBatch]", mode="exact")
        assert sql.ids() == ["proc:dbo.usp_processorderbatch"]

    async def test_semantic_search_reaches_app_code(self, app_store):
        res = await app_store.search("callproc usp_SearchCustomers", mode="semantic", embedder=HashEmbedder(64),
                                     filters=SearchFilters(languages=["python"]), limit=3)
        assert res.ids()[0] == SVC + "search_customers"

    # --- slicer ---------------------------------------------------------------------------------------
    def test_slicer_keeps_signatures_attributes_and_data_access(self, app_model):
        app = app_model.app
        repo = app.nodes["cs_class:SpireSales.Data.OrderRepository"]
        sts = [st for c in app.children(repo.id) for st in app.nodes[c].statements]
        res = slice_app(repo, {"column:dbo.orders.status"}, budget_tokens=1100, context_lines=1, force=True,
                        statements=sts, target_label="dbo.orders.status")
        kept = {n for a, b in res.kept for n in range(a, b + 1)}
        assert res.sliced and not res.truncated and res.tokens <= 1100
        assert {40, 52, 64, 76, 88, 97} <= kept                 # class + method signatures
        assert {53, 61, 70} <= kept                             # statements reaching dbo.orders.status
        assert {80, 81, 82, 83, 104} <= kept                    # DynamicParameters.Add / SqlParameter lines
        assert "// … lines" in res.text and "omitted (none reference dbo.orders.status)" in res.text
        order = app.nodes["cs_class:SpireSales.Data.Order"]
        res = slice_app(order, {"column:dbo.orders.status"}, budget_tokens=120, context_lines=0, force=True)
        kept = {n for a, b in res.kept for n in range(a, b + 1)}
        assert {9, 10, 14, 15} <= kept                          # [Table], class line, [Column] + property
        mod = app.nodes["py_module:order_service"]
        sts = [st for c in app.children(mod.id) for st in app.nodes[c].statements]
        res = slice_app(mod, {"proc:dbo.usp_searchcustomers"}, budget_tokens=700, context_lines=0, force=True,
                        statements=sts)
        kept = {n for a, b in res.kept for n in range(a, b + 1)}
        assert {4, 5, 6, 7, 67, 69} <= kept and "# … lines" in res.text and res.tokens <= 700
        small = slice_app(app.nodes[SVC + "search_customers"], set())
        assert not small.sliced and small.kept == [(67, 70)]

    def test_slicer_truncates_to_budget(self, app_model):
        repo = app_model.app.nodes["cs_class:SpireSales.Data.OrderRepository"]
        sts = [st for c in app_model.app.children(repo.id) for st in app_model.app.nodes[c].statements]
        res = slice_app(repo, {"column:dbo.orders.status"}, budget_tokens=450, context_lines=15, force=True,
                        statements=sts, priority_lines={70})
        kept = {n for a, b in res.kept for n in range(a, b + 1)}
        assert res.truncated and res.ladder[-1] == "truncated target statements" and res.tokens <= 450
        assert {67, 68, 69, 70} <= kept and 61 not in kept      # the priority statement (CountShipped) first

    # --- prompts --------------------------------------------------------------------------------------
    def test_app_prompt_mapping_facts(self, app_graph, app_model, app_blast):
        req = Auditor(_ollama(), None, app_graph, app_model).prepare(app_blast("06_status_to_int.sql"),
                                                                     "cs_class:SpireSales.Data.Order")
        p = req.prompt
        assert req.language == "csharp" and req.line_range == (9, 18)
        assert "C#/.NET engineer" in p.system and "suggested_app_fix: a minimal C# change" in p.system
        assert "Candidate C# CLASS SpireSales.Data.Order (csharp/OrderRepository.cs, lines 9–18)" in p.user
        assert "```csharp" in p.user and "   15:     public string OrderStatus" in p.user
        assert any("property OrderStatus (string, not nullable) ↔ dbo.orders.status; the column becomes int NULL"
                   in f for f in p.facts)
        assert "Batch 1 definition of dbo.orders" in p.user

    def test_app_prompt_binding_facts(self, app_graph, app_model, app_blast):
        req = Auditor(_ollama(), None, app_graph, app_model).prepare(app_blast("05_misc.sql", 2),
                                                                     SVC + "search_customers")
        facts = "\n".join(req.prompt.facts)
        assert req.language == "python" and "```python" in req.prompt.user and "Python engineer" in req.prompt.system
        assert "passes 2 positional arguments" in facts
        assert "after: @namepattern nvarchar(100) (removed: @sortcolumn)" in facts
        assert "param_count_mismatch at line 69" in facts

    def test_app_prompt_has_no_callee_sql(self, app_graph, app_model, app_blast):
        req = Auditor(_ollama(), None, app_graph, app_model).prepare(app_blast("06_status_to_int.sql"),
                                                                     REPO + "ProcessBatchAsync")
        user = req.prompt.user
        assert "Calls dbo.usp_processorderbatch (ExecuteAsync, line 83; predicted hard after the migration)" in user
        assert "CREATE PROC" not in user.upper().replace("PROCEDURE", "PROC") and "#temporders" not in user.lower()
        assert "p.Add(\"@Status\", status);" in user

    def test_app_prompt_embedded_sql_and_heuristic_note(self, app_graph, app_model, app_blast):
        a = Auditor(_ollama(), None, app_graph, app_model)
        fp = a.prepare(app_blast("01_drop_loyaltytier.sql"), REPO + "FindByCodeAsync").prompt.facts
        assert any("SELECT * is materialized into entity Customer. Customer maps only CustomerCode, CustomerId, "
                   "Email, Name → fullname; it has no property for dbo.customers.loyaltytier" in f for f in fp)
        assert any(f.startswith("Embedded SQL (FromSqlInterpolated, line 57): `SELECT * FROM dbo.Customers WHERE "
                                "CustomerCode = @__p0`") for f in fp)
        weak = a.prepare(app_blast("06_status_to_int.sql"), SVC + "orders_by_status").prompt.facts
        assert any("name-based heuristic" in f for f in weak)
        assert any("reads result column status of dbo.usp_getordersbystatus (accessor `Status`), which now carries "
                   "int values" in f for f in weak)

    def test_sql_prompt_unchanged_shape(self, app_graph, app_model, app_blast):
        req = Auditor(_ollama(), None, app_graph, app_model).prepare(app_blast("06_status_to_int.sql"),
                                                                     "proc:dbo.usp_refreshstatusranking")
        assert req.language is None and "```sql" in req.prompt.user and "suggested_app_fix: null" in req.prompt.system

    # --- verdicts and cache ---------------------------------------------------------------------------
    def test_verdict_schema_and_app_fix_checks(self):
        assert "suggested_app_fix" in audit_format()["required"]
        base = {"severity": "HARD_BREAK", "confidence": 0.9, "affected_lines": [69], "reason": "r",
                "suggested_tsql_fix": None}
        v, w, fl = parse_verdict({**base, "suggested_app_fix": "cur.callproc('dbo.x', (a,))"}, language="python")
        assert v.suggested_app_fix and fl == [] and w == []
        _, _, fl = parse_verdict({**base, "suggested_app_fix": "cur.callproc(('dbo.x'"}, language="python")
        assert fl == ["app_fix_unparsed"]
        _, _, fl = parse_verdict({**base, "suggested_app_fix": "public int? OrderStatus { get; set; }"},
                                 language="csharp")
        assert fl == []
        _, _, fl = parse_verdict({**base, "suggested_app_fix": "```csharp\nvar n = (int)cmd.ExecuteScalar();\n```"},
                                 language="csharp")
        assert fl == []
        _, _, fl = parse_verdict({**base, "suggested_app_fix": "public int? OrderStatus { get; set"}, language="csharp")
        assert fl == ["app_fix_unparsed"]
        v, w, fl = parse_verdict({**base, "suggested_app_fix": "x = 1"})       # SQL candidate
        assert v.suggested_app_fix is None and any("dropped" in x for x in w)
        v, _, _ = parse_verdict(base)                                           # older answers stay valid
        assert v.suggested_app_fix is None
        assert app_fix_parses("def f():\n    return 1", "python") and not app_fix_parses("def f(:", "python")

    def test_cache_key_and_prompt_version(self, app_graph, app_model, app_blast, monkeypatch):
        import spire.llm.auditor as auditor_mod

        assert PROMPT_VERSION == "audit-v2"
        br = app_blast("06_status_to_int.sql")
        node = REPO + "CountShipped"
        key = Auditor(_ollama(), None, app_graph, app_model).prepare(br, node).cache_key
        assert key == Auditor(_ollama(), None, app_graph, app_model).prepare(br, node).cache_key
        monkeypatch.setattr(auditor_mod, "PROMPT_VERSION", "audit-v1")
        assert key != Auditor(_ollama(), None, app_graph, app_model).prepare(br, node).cache_key

    @pytest.mark.parametrize("name", APP_CASES)
    async def test_app_audit_cases_canned(self, app_graph, app_model, app_blast, audit_cases, name):
        case = audit_cases[name]
        br = app_blast(case["event_file"], case["event_index"])
        node = case["candidate_node"]
        assert node in br.nodes
        fake = FakeOllama(responses={node: case["canned_response"]}, chunk_size=7)
        s = _ollama()
        events = []
        async with OllamaClient(s, transport=fake.transport) as client:
            rec = await Auditor(s, client, app_graph, app_model).audit(br, node, lambda n, d: events.append(n))
        assert rec.status == "done" and rec.verdict.severity == case["expected_severity"]
        assert events.index("severity") < events.index("reason_delta")
        assert rec.verdict.affected_lines == case["canned_response"]["affected_lines"]
        assert rec.verdict.suggested_app_fix == case["canned_response"]["suggested_app_fix"]
        assert "app_fix_unparsed" not in rec.flags and rec.prompt_version == "audit-v2"
        src = APP_SRC[case["source_file"]]
        assert case["expected_line_contains"] in src[rec.verdict.affected_lines[0] - 1]
        body = fake.requests[0]
        assert body["format"]["properties"]["suggested_app_fix"] and "engineer" in body["messages"][0]["content"]


def _ollama_up(s) -> bool:
    try:
        with httpx.Client(timeout=3) as c:
            return c.get(f"{s.ollama.url}/api/version").status_code == 200
    except httpx.HTTPError:
        return False


@pytest.mark.live
@pytest.mark.parametrize("name", APP_CASES)
async def test_live_app_audit_cases(app_graph, app_model, app_blast, audit_cases, name):
    """The three app cases against the real model: majority of 3 runs (§10.6 LLM goldens)."""
    s = _load_settings()
    if not _ollama_up(s):
        pytest.skip("Ollama not reachable")
    case = audit_cases[name]
    br = app_blast(case["event_file"], case["event_index"])
    runs = []
    async with OllamaClient(s.ollama) as client:
        tags = {t["name"]: t.get("digest", "") for t in await client.tags()}
        for _ in range(3):
            auditor = Auditor(s.ollama, client, app_graph, app_model, model_digest=tags.get(s.ollama.models.audit, ""))
            runs.append(await auditor.audit(br, case["candidate_node"]))
    limit = s.ollama.chat.num_ctx - s.ollama.chat.num_predict
    for rec in runs:
        assert rec.status == "done", rec.error
        assert rec.prompt_eval_count is not None and rec.prompt_eval_count <= limit
    sevs = [r.verdict.severity for r in runs]
    assert sevs.count(case["expected_severity"]) >= 2, [(r.verdict.severity, r.verdict.reason) for r in runs]
