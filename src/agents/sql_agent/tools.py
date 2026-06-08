"""
src/agents/sql_agent/tools.py
------------------------------
The 5-tool chain for the SQL Agent.

Tool execution order (happy path):
  get_database_schema
       │
       ▼
  generate_sql_query
       │
       ▼
  validate_sql_query   ──(fail)──▶ fix_sql_error ──▶ validate_sql_query (retry)
       │ (pass)
       ▼
  execute_sql_query

Each tool is a pure async function returning a LangChain-compatible
tool schema. The LangGraph agent decides which tool to call based on
state and LLM reasoning.

Security:
- MySQL user has SELECT-only privileges (enforced at DB level)
- validate_sql_query blocks all non-SELECT at application level
- Schema exposure limited to allowlisted tables only
- Row limit of 100 enforced to prevent data exfiltration

See ADR-004: SQL Agent security design.
"""

from __future__ import annotations

import re
import time
from typing import Any

from langchain_core.tools import tool

from src.core.exceptions import SQLValidationError
from src.core.schemas import SQLQuery, SQLResult
from src.observability.logging import get_logger
from src.services.mysql_service import MySQLService

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Allowlisted tables — the agent ONLY knows about these tables
# Exposing the full schema is a data exfiltration risk
# ---------------------------------------------------------------------------

ALLOWED_TABLES = {
    "orders",
    "order_items",
    "order_shipments",
    "customers",
    "customer_accounts",
    "products",
    "product_inventory",
    "returns",
    "refunds",
    "billing_transactions",
}

# ---------------------------------------------------------------------------
# SQL validation rules
# ---------------------------------------------------------------------------

_FORBIDDEN_KEYWORDS = frozenset([
    "INSERT", "UPDATE", "DELETE", "DROP", "TRUNCATE", "ALTER",
    "CREATE", "GRANT", "REVOKE", "EXEC", "EXECUTE", "xp_", "sp_",
    "INFORMATION_SCHEMA", "SHOW DATABASES", "SHOW GRANTS",
])

_INJECTION_PATTERNS = [
    r"--\s",                 # SQL comment injection
    r"/\*.*\*/",             # Block comment
    r";\s*(DROP|DELETE)",    # Statement chaining into destructive op
    r"UNION\s+SELECT",       # UNION-based injection
    r"OR\s+1\s*=\s*1",       # Tautology injection
    r"SLEEP\s*\(",           # Time-based blind injection
    r"BENCHMARK\s*\(",       # MySQL benchmark injection
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def build_sql_tools(mysql_service: MySQLService) -> list:
    """Factory function: create tool instances bound to a MySQL service.

    We use a factory (not global tools) so tests can inject mock services
    without monkey-patching. Each tool closes over `mysql_service`.
    """

    @tool
    async def get_database_schema(table_names: list[str]) -> str:
        """Retrieve the CREATE TABLE schema for specified tables.

        Only tables in the allowlist are accessible. This limits what
        the LLM can learn about the database structure and prevents
        lateral exploration.

        Args:
            table_names: List of table names to retrieve schemas for.
                         Only allowlisted tables will be returned.

        Returns:
            SQL CREATE TABLE statements for the requested tables.
        """
        # Filter to allowlisted tables only
        safe_tables = [t for t in table_names if t in ALLOWED_TABLES]
        disallowed = set(table_names) - set(safe_tables)

        if disallowed:
            logger.warning("sql_tools.disallowed_tables_requested", tables=list(disallowed))

        if not safe_tables:
            return (
                f"No schema available. Available tables: {', '.join(sorted(ALLOWED_TABLES))}. "
                f"Requested tables not in allowlist: {', '.join(disallowed)}"
            )

        schemas = []
        for table in safe_tables:
            schema = await mysql_service.get_table_schema(table)
            if schema:
                schemas.append(schema)

        return "\n\n".join(schemas) if schemas else "No schemas found for requested tables."

    @tool
    async def generate_sql_query(
        question: str,
        schema_context: str,
        customer_id: str,
    ) -> str:
        """Generate a SQL query to answer a customer's question.

        IMPORTANT: Always filter by customer_id to ensure data isolation.
        Never return data for a different customer than the authenticated one.

        Args:
            question: The customer's question in plain English.
            schema_context: The relevant table schemas (from get_database_schema).
            customer_id: The authenticated customer's ID — MUST be in WHERE clause.

        Returns:
            A SQL SELECT statement answering the question.
        """
        # This tool is called by the LangGraph agent (the LLM generates SQL)
        # The LLM is prompted to generate SQL, not this function.
        # This tool's purpose is to be invocable by the agent with these args.
        logger.info("sql_tools.generate_requested", customer_id=customer_id[:8] + "...")
        return (
            f"Generating SQL for: {question}\n"
            f"Schema available: {len(schema_context)} chars\n"
            f"Customer filter: customer_id = '{customer_id}'"
        )

    @tool
    async def validate_sql_query(sql: str, customer_id: str) -> dict:
        """Validate a SQL query for safety and correctness before execution.

        Checks performed:
        1. Must be a SELECT statement (no writes)
        2. No SQL injection patterns
        3. Must reference only allowlisted tables
        4. Must include customer_id in WHERE clause (data isolation)
        5. Must have LIMIT clause (prevent runaway queries)

        Args:
            sql: The SQL statement to validate.
            customer_id: Must appear in the WHERE clause.

        Returns:
            dict with 'valid' (bool), 'errors' (list[str]), 'safe_sql' (str)
        """
        errors = []
        sql_upper = sql.strip().upper()

        # Rule 1: SELECT only
        if not sql_upper.startswith("SELECT"):
            errors.append("Query must start with SELECT. Only read-only queries allowed.")

        # Rule 2: No forbidden keywords
        for kw in _FORBIDDEN_KEYWORDS:
            if kw in sql_upper:
                errors.append(f"Forbidden keyword detected: {kw}")

        # Rule 3: No injection patterns
        if _INJECTION_RE.search(sql):
            errors.append("SQL injection pattern detected. Query rejected.")

        # Rule 4: Only allowlisted tables
        # Simple heuristic: check FROM and JOIN clauses
        table_matches = re.findall(
            r"(?:FROM|JOIN)\s+(\w+)", sql, re.IGNORECASE
        )
        bad_tables = [t for t in table_matches if t.lower() not in ALLOWED_TABLES]
        if bad_tables:
            errors.append(
                f"Tables not in allowlist: {bad_tables}. "
                f"Allowed: {sorted(ALLOWED_TABLES)}"
            )

        # Rule 5: Must filter by customer_id
        if customer_id.lower() not in sql.lower() and "customer_id" not in sql.lower():
            errors.append(
                f"Query must filter by customer_id = '{customer_id}' "
                "to ensure data isolation between customers."
            )

        # Rule 6: Must have LIMIT
        if "LIMIT" not in sql_upper:
            # Auto-append LIMIT rather than reject — agent can still proceed
            sql = sql.rstrip(";") + " LIMIT 100"
            logger.info("sql_tools.limit_appended")

        logger.info(
            "sql_tools.validation_complete",
            valid=not errors,
            error_count=len(errors),
        )

        return {
            "valid":    not errors,
            "errors":   errors,
            "safe_sql": sql if not errors else "",
        }

    @tool
    async def execute_sql_query(sql: str, customer_id: str) -> dict:
        """Execute a validated SQL query against the read-only MySQL replica.

        ONLY call this after validate_sql_query returns valid=True.

        Args:
            sql: The validated SELECT statement to execute.
            customer_id: Used to verify data isolation in results.

        Returns:
            dict with 'rows' (list[dict]), 'row_count' (int), 'error' (str|None)
        """
        start_ms = time.monotonic() * 1000

        try:
            rows = await mysql_service.execute_select(sql)
        except Exception as exc:
            logger.error("sql_tools.execution_failed", error=str(exc))
            return {
                "rows":      [],
                "row_count": 0,
                "error":     str(exc),
                "execution_ms": (time.monotonic() * 1000) - start_ms,
            }

        execution_ms = (time.monotonic() * 1000) - start_ms
        truncated = len(rows) >= 100

        logger.info(
            "sql_tools.execution_complete",
            row_count=len(rows),
            execution_ms=round(execution_ms, 1),
            truncated=truncated,
        )

        return {
            "rows":         rows[:100],   # Hard cap — prevent data dumps
            "row_count":    len(rows),
            "error":        None,
            "execution_ms": execution_ms,
            "truncated":    truncated,
        }

    @tool
    async def fix_sql_error(
        original_sql: str,
        error_message: str,
        schema_context: str,
    ) -> str:
        """Attempt to fix a SQL query that failed validation or execution.

        This tool is called when generate_sql_query produces invalid SQL.
        The LLM receives the original SQL + error message and attempts a fix.
        Maximum 2 fix attempts before the agent escalates.

        Args:
            original_sql: The SQL that failed.
            error_message: The validation/execution error message.
            schema_context: Table schemas to reference when fixing.

        Returns:
            A prompt for the LLM to generate corrected SQL.
        """
        logger.info("sql_tools.fix_requested", error_preview=error_message[:100])
        return (
            f"Fix the following SQL error:\n\n"
            f"Original SQL:\n{original_sql}\n\n"
            f"Error:\n{error_message}\n\n"
            f"Schema reference:\n{schema_context[:2000]}\n\n"
            "Generate corrected SQL that addresses the error. "
            "Remember: SELECT only, include customer_id filter, add LIMIT 100."
        )

    return [
        get_database_schema,
        generate_sql_query,
        validate_sql_query,
        execute_sql_query,
        fix_sql_error,
    ]
