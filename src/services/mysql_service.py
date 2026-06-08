"""
src/services/mysql_service.py
------------------------------
Async MySQL service with connection pooling via aiomysql.

Security:
- Read-only MySQL user enforced at the database level (CREATE USER ... GRANT SELECT)
- Connection pool prevents connection exhaustion
- SSL enforced in production (ssl_ca config)
- Hard row cap of 100 prevents data-dump via excessively broad queries

See ADR-004: SQL Agent security framework.
"""

from __future__ import annotations

from typing import Any

from src.observability.logging import get_logger

logger = get_logger(__name__)

try:
    import aiomysql
    AIOMYSQL_AVAILABLE = True
except ImportError:
    AIOMYSQL_AVAILABLE = False
    logger.warning("mysql_service.aiomysql_not_installed_mock_mode_active")


class MySQLService:
    """Async MySQL adapter with connection pooling."""

    ROW_HARD_CAP = 100    # Absolute maximum rows returned per query

    def __init__(
        self,
        host: str,
        port: int,
        database: str,
        user: str,
        password: str,
        pool_size: int = 10,
        ssl_ca: str | None = None,
    ) -> None:
        self._config = dict(
            host=host, port=port, db=database,
            user=user, password=password,
            autocommit=True,
            charset="utf8mb4",
        )
        if ssl_ca:
            self._config["ssl"] = {"ca": ssl_ca}

        self._pool_size = pool_size
        self._pool: Any  = None

    async def connect(self) -> None:
        """Initialise the connection pool. Called once at application startup."""
        if not AIOMYSQL_AVAILABLE:
            logger.warning("mysql_service.skipping_pool_creation_no_aiomysql")
            return

        self._pool = await aiomysql.create_pool(
            **self._config,
            minsize=2,
            maxsize=self._pool_size,
        )
        logger.info("mysql_service.pool_created", pool_size=self._pool_size)

    async def execute_select(self, sql: str) -> list[dict[str, Any]]:
        """Execute a pre-validated SELECT query and return rows as dicts.

        Only call this AFTER validate_sql_query returns valid=True.
        The SQL tool chain enforces this ordering.

        Args:
            sql: Validated SELECT statement.

        Returns:
            List of row dicts, capped at ROW_HARD_CAP (100 rows).
        """
        if not self._pool:
            logger.warning("mysql_service.no_pool_returning_mock")
            return self._mock_result(sql)

        async with self._pool.acquire() as conn:
            async with conn.cursor(aiomysql.DictCursor) as cur:
                await cur.execute(sql)
                rows = await cur.fetchmany(self.ROW_HARD_CAP)
                return [dict(row) for row in rows]

    async def get_table_schema(self, table_name: str) -> str:
        """Retrieve CREATE TABLE statement for the schema tool.

        The table_name has already been validated against the allowlist
        in the SQL tool before this is called.
        """
        if not self._pool:
            return self._mock_schema(table_name)

        async with self._pool.acquire() as conn:
            async with conn.cursor() as cur:
                await cur.execute(f"SHOW CREATE TABLE `{table_name}`")
                row = await cur.fetchone()
                return row[1] if row else f"-- Table `{table_name}` not found"

    async def health_check(self) -> bool:
        """Ping the database. Used by the readiness probe."""
        if not self._pool:
            return False
        try:
            async with self._pool.acquire() as conn:
                await conn.ping()
            return True
        except Exception as exc:
            logger.error("mysql_service.health_check_failed", error=str(exc))
            return False

    async def close(self) -> None:
        """Close the pool gracefully at application shutdown."""
        if self._pool:
            self._pool.close()
            await self._pool.wait_closed()
            logger.info("mysql_service.pool_closed")

    # ------------------------------------------------------------------
    # Mock data for development/testing without a real database
    # ------------------------------------------------------------------

    @staticmethod
    def _mock_result(sql: str) -> list[dict[str, Any]]:
        sql_upper = sql.upper()
        if "ORDER" in sql_upper or "SHIPMENT" in sql_upper:
            return [{
                "order_id":         "ORD-2026-001234",
                "status":           "shipped",
                "total":            129.99,
                "created_at":       "2026-05-15 09:23:00",
                "tracking_number":  "1Z999AA10123456784",
                "carrier":          "UPS",
                "estimated_delivery": "2026-06-10",
            }]
        if "REFUND" in sql_upper:
            return [{"refund_id": "REF-001", "amount": 49.99, "status": "processed"}]
        if "BILLING" in sql_upper:
            return [{"transaction_id": "TXN-9999", "amount": 129.99,
                     "type": "charge", "date": "2026-05-15"}]
        return [{"result": "no_matching_mock", "sql_preview": sql[:80]}]

    @staticmethod
    def _mock_schema(table: str) -> str:
        schemas = {
            "orders": (
                "CREATE TABLE `orders` (\n"
                "  `id` int NOT NULL AUTO_INCREMENT,\n"
                "  `customer_id` varchar(50) NOT NULL,\n"
                "  `status` enum('pending','processing','shipped','delivered','cancelled'),\n"
                "  `total` decimal(10,2),\n"
                "  `created_at` datetime,\n"
                "  `updated_at` datetime,\n"
                "  PRIMARY KEY (`id`),\n"
                "  KEY `idx_customer_id` (`customer_id`)\n"
                ") ENGINE=InnoDB"
            ),
            "order_shipments": (
                "CREATE TABLE `order_shipments` (\n"
                "  `id` int NOT NULL AUTO_INCREMENT,\n"
                "  `order_id` int NOT NULL,\n"
                "  `tracking_number` varchar(100),\n"
                "  `carrier` varchar(50),\n"
                "  `status` varchar(50),\n"
                "  `estimated_delivery` date,\n"
                "  PRIMARY KEY (`id`)\n"
                ") ENGINE=InnoDB"
            ),
            "customers": (
                "CREATE TABLE `customers` (\n"
                "  `id` varchar(50) NOT NULL,\n"
                "  `email` varchar(255),\n"
                "  `name` varchar(100),\n"
                "  `created_at` datetime,\n"
                "  PRIMARY KEY (`id`)\n"
                ") ENGINE=InnoDB"
            ),
            "returns": (
                "CREATE TABLE `returns` (\n"
                "  `id` int NOT NULL AUTO_INCREMENT,\n"
                "  `order_id` int NOT NULL,\n"
                "  `customer_id` varchar(50),\n"
                "  `reason` varchar(255),\n"
                "  `status` enum('requested','approved','received','refunded'),\n"
                "  `created_at` datetime,\n"
                "  PRIMARY KEY (`id`)\n"
                ") ENGINE=InnoDB"
            ),
        }
        return schemas.get(table, f"-- Schema not available for `{table}`")
