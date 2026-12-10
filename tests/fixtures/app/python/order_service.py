"""Order service: SQLAlchemy models + raw DB-API access to SpireSales (Spire app-code fixture)."""
from __future__ import annotations

import pymssql
import pyodbc
from sqlalchemy import Column, Integer, Numeric, String, text
from sqlalchemy.orm import Session, declarative_base

Base = declarative_base()


class Order(Base):
    __tablename__ = "Orders"
    __table_args__ = {"schema": "dbo"}

    order_id = Column("OrderId", Integer, primary_key=True)
    customer_id = Column("CustomerId", Integer, nullable=False)
    status = Column("Status", String(20), nullable=False)
    sub_total = Column("SubTotal", Numeric(12, 2), nullable=False)


class OrderSummary(Base):
    __tablename__ = "OrderSummary"
    __table_args__ = {"schema": "dbo"}

    order_id = Column("OrderId", Integer, primary_key=True)
    current_status = Column("CurrentStatus", String(20), nullable=False)
    status_rank = Column("StatusRank", Integer, nullable=False)


def latest_status(session: Session, order_id: int) -> str:                  # ORM whole-entity read
    return session.get(Order, order_id).status


def open_orders(session: Session, customer_id: int):                        # text(), adjacent literals
    return session.execute(
        text("SELECT o.OrderId, o.Status FROM dbo.Orders AS o "
             "WHERE o.Status <> 'Closed' AND o.CustomerId = :customer_id"),
        {"customer_id": customer_id},
    ).all()


def orders_by_status(conn: pyodbc.Connection, status: str) -> list[str]:   # EXEC + row accessor
    cur = conn.cursor()
    cur.execute("EXEC dbo.usp_GetOrdersByStatus @Status = ?", status)
    return [row.Status for row in cur.fetchall()]


def refresh_rankings(conn: pyodbc.Connection) -> None:                     # ODBC call escape
    conn.cursor().execute("{CALL dbo.usp_RefreshStatusRanking}")


def mark_shipped(conn: pyodbc.Connection, order_ids: list[int]) -> int:   # f-string write
    placeholders = ", ".join("?" for _ in order_ids)
    sql = f"UPDATE dbo.Orders SET Status = 'Shipped' WHERE OrderId IN ({placeholders})"
    cur = conn.cursor()
    cur.execute(sql, *order_ids)
    return cur.rowcount


def customer_report(conn: pyodbc.Connection, customer_id: int):            # concatenation + local constant
    table = "dbo.OrderSummary"
    sql = "SELECT CurrentStatus, StatusRank FROM " + table + " WHERE CustomerId = ?"
    return conn.cursor().execute(sql, customer_id).fetchall()


def search_customers(conn: pymssql.Connection, pattern: str, sort: str = "FullName"):   # positional callproc
    cur = conn.cursor()
    cur.callproc("dbo.usp_SearchCustomers", (pattern, sort))
    return cur.fetchall()
