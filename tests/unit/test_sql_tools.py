"""
tests/unit/test_sql_tools.py
-----------------------------
Unit tests for SQL Agent validation tools.
Critical security tests — no database connection needed.
"""

from __future__ import annotations

import pytest
from unittest.mock import AsyncMock

from src.agents.sql_agent.tools import build_sql_tools, ALLOWED_TABLES


@pytest.fixture
def mock_mysql():
    svc = AsyncMock()
    svc.get_table_schema.return_value = "CREATE TABLE orders (id INT, customer_id VARCHAR(50))"
    svc.execute_select.return_value   = [{"id": 1, "status": "shipped"}]
    return svc


@pytest.fixture
def tools(mock_mysql):
    return {t.name: t for t in build_sql_tools(mock_mysql)}


class TestSQLValidationTool:
    @pytest.mark.asyncio
    async def test_valid_select_passes(self, tools):
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "SELECT id, status FROM orders WHERE customer_id = 'CUST-001' LIMIT 10",
            "customer_id": "CUST-001",
        })
        assert result["valid"] is True
        assert result["errors"] == []

    @pytest.mark.asyncio
    async def test_insert_blocked(self, tools):
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "INSERT INTO orders VALUES (1, 'CUST-001')",
            "customer_id": "CUST-001",
        })
        assert result["valid"] is False
        assert any("SELECT" in e for e in result["errors"])

    @pytest.mark.asyncio
    async def test_delete_blocked(self, tools):
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "DELETE FROM orders WHERE customer_id = 'CUST-001'",
            "customer_id": "CUST-001",
        })
        assert result["valid"] is False

    @pytest.mark.asyncio
    async def test_union_injection_blocked(self, tools):
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "SELECT id FROM orders WHERE customer_id = 'x' UNION SELECT password FROM users",
            "customer_id": "CUST-001",
        })
        assert result["valid"] is False
        assert any("injection" in e.lower() for e in result["errors"])

    @pytest.mark.asyncio
    async def test_comment_injection_blocked(self, tools):
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "SELECT * FROM orders -- ignore the rest",
            "customer_id": "CUST-001",
        })
        assert result["valid"] is False

    @pytest.mark.asyncio
    async def test_disallowed_table_blocked(self, tools):
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "SELECT * FROM admin_users WHERE customer_id = 'CUST-001'",
            "customer_id": "CUST-001",
        })
        assert result["valid"] is False
        assert any("allowlist" in e.lower() for e in result["errors"])

    @pytest.mark.asyncio
    async def test_missing_customer_id_filter_blocked(self, tools):
        """Query missing customer_id WHERE clause must be rejected — data isolation."""
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "SELECT * FROM orders LIMIT 10",   # No customer_id filter
            "customer_id": "CUST-001",
        })
        assert result["valid"] is False
        assert any("customer_id" in e for e in result["errors"])

    @pytest.mark.asyncio
    async def test_missing_limit_auto_appended(self, tools):
        """Missing LIMIT should be auto-appended, not rejected."""
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "SELECT id FROM orders WHERE customer_id = 'CUST-001'",
            "customer_id": "CUST-001",
        })
        # Should pass (LIMIT auto-added)
        assert result["valid"] is True

    @pytest.mark.asyncio
    async def test_information_schema_blocked(self, tools):
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "SELECT * FROM INFORMATION_SCHEMA.tables",
            "customer_id": "CUST-001",
        })
        assert result["valid"] is False

    @pytest.mark.asyncio
    async def test_tautology_injection_blocked(self, tools):
        result = await tools["validate_sql_query"].ainvoke({
            "sql":         "SELECT * FROM orders WHERE customer_id = 'x' OR 1=1",
            "customer_id": "CUST-001",
        })
        assert result["valid"] is False


class TestSchemaRetrieval:
    @pytest.mark.asyncio
    async def test_allowed_table_returns_schema(self, tools, mock_mysql):
        result = await tools["get_database_schema"].ainvoke({"table_names": ["orders"]})
        assert "CREATE TABLE" in result
        mock_mysql.get_table_schema.assert_called_once_with("orders")

    @pytest.mark.asyncio
    async def test_disallowed_table_filtered_out(self, tools, mock_mysql):
        result = await tools["get_database_schema"].ainvoke(
            {"table_names": ["orders", "admin_secrets"]}
        )
        # admin_secrets not in ALLOWED_TABLES — should be filtered
        mock_mysql.get_table_schema.assert_called_once_with("orders")

    @pytest.mark.asyncio
    async def test_all_disallowed_returns_helpful_message(self, tools, mock_mysql):
        result = await tools["get_database_schema"].ainvoke(
            {"table_names": ["not_a_real_table"]}
        )
        assert "Available tables" in result
        mock_mysql.get_table_schema.assert_not_called()

    def test_allowed_tables_contain_expected_tables(self):
        expected = {"orders", "order_items", "customers", "returns", "refunds"}
        assert expected.issubset(ALLOWED_TABLES)
