"""MongoDB connection, collection accessors, and multi-vendor index management."""

import logging
from typing import Optional

from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import PyMongoError

from .config import get_settings

logger = logging.getLogger("app.database")


class DatabaseManager:
    """Singleton MongoDB client and database manager."""

    def __init__(self) -> None:
        self.client: Optional[MongoClient] = None
        self.db: Optional[Database] = None
        self.connected: bool = False
        self.last_error: Optional[str] = None

    def connect(self) -> bool:
        settings = get_settings()
        try:
            self.client = MongoClient(
                settings.MONGODB_URL,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
            )
            self.client.admin.command("ping")
            self.db = self.client[settings.DATABASE_NAME]
            self.connected = True
            self.last_error = None
            self._ensure_indexes()
            logger.info("Connected to MongoDB database '%s'", settings.DATABASE_NAME)
            return True
        except PyMongoError as exc:
            self.connected = False
            self.last_error = str(exc)
            logger.warning("MongoDB connection unavailable: %s", exc)
            return False

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
            self.db = None
            self.connected = False
            logger.info("Closed MongoDB connection")

    def _ensure_indexes(self) -> None:
        if self.db is None:
            return
        try:
            # users
            self.db["users"].create_index([("email", ASCENDING)], unique=True)
            self.db["users"].create_index([("id", ASCENDING)], unique=True)
            self.db["users"].create_index([("role", ASCENDING)])

            # seller_profiles
            self.db["seller_profiles"].create_index([("seller_id", ASCENDING)], unique=True)
            self.db["seller_profiles"].create_index([("store_id", ASCENDING)], unique=True)
            self.db["seller_profiles"].create_index([("user_id", ASCENDING)], unique=True)
            self.db["seller_profiles"].create_index([("status", ASCENDING)])

            # products
            self.db["products"].create_index([("id", ASCENDING)], unique=True)
            self.db["products"].create_index([("seller_id", ASCENDING), ("sku", ASCENDING)], unique=True, sparse=True)
            self.db["products"].create_index([("gender", ASCENDING), ("category", ASCENDING), ("status", ASCENDING)])
            self.db["products"].create_index([("created_at", DESCENDING)])
            self.db["products"].create_index([("name", "text"), ("description", "text"), ("brand", "text")])

            # product_variants
            self.db["product_variants"].create_index([("id", ASCENDING)], unique=True)
            self.db["product_variants"].create_index([("product_id", ASCENDING), ("size", ASCENDING), ("color", ASCENDING)], unique=True)
            self.db["product_variants"].create_index([("seller_id", ASCENDING), ("sku", ASCENDING)], unique=True)

            # categories
            self.db["categories"].create_index([("slug", ASCENDING)], unique=True)
            self.db["categories"].create_index([("gender", ASCENDING), ("name", ASCENDING)], unique=True)

            # carts & wishlists & addresses
            self.db["carts"].create_index([("user_id", ASCENDING)], unique=True)
            self.db["wishlists"].create_index([("user_id", ASCENDING)], unique=True)
            self.db["addresses"].create_index([("id", ASCENDING)], unique=True)
            self.db["addresses"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])

            # orders & seller_orders
            self.db["orders"].create_index([("id", ASCENDING)], unique=True)
            self.db["orders"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
            self.db["seller_orders"].create_index([("id", ASCENDING)], unique=True)
            self.db["seller_orders"].create_index([("seller_id", ASCENDING), ("created_at", DESCENDING)])
            self.db["seller_orders"].create_index([("order_id", ASCENDING)])

            # email_otps (with TTL expiration)
            self.db["email_otps"].create_index([("email", ASCENDING), ("purpose", ASCENDING), ("created_at", DESCENDING)])
            self.db["email_otps"].create_index([("expires_at", ASCENDING)], expireAfterSeconds=0)

            # refresh_tokens (with TTL expiration)
            self.db["refresh_tokens"].create_index([("jti", ASCENDING)], unique=True)
            self.db["refresh_tokens"].create_index([("user_id", ASCENDING)])
            self.db["refresh_tokens"].create_index([("expires_at", ASCENDING)], expireAfterSeconds=0)

            # tryon_jobs & tryon_history & ai_usage_monthly
            self.db["tryon_jobs"].create_index([("job_id", ASCENDING)], unique=True)
            self.db["tryon_jobs"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
            self.db["tryon_history"].create_index([("id", ASCENDING)], unique=True)
            self.db["tryon_history"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])
            self.db["ai_usage_monthly"].create_index([("month", ASCENDING)], unique=True)

            # bulk_imports, notifications, audit_logs, platform_settings
            self.db["bulk_imports"].create_index([("job_id", ASCENDING)], unique=True)
            self.db["bulk_imports"].create_index([("seller_id", ASCENDING), ("created_at", DESCENDING)])
            self.db["bulk_imports"].create_index([("status", ASCENDING)])

            self.db["notifications"].create_index([("id", ASCENDING)], unique=True)
            self.db["notifications"].create_index([("user_id", ASCENDING), ("created_at", DESCENDING)])

            self.db["audit_logs"].create_index([("actor_id", ASCENDING), ("created_at", DESCENDING)])
            self.db["audit_logs"].create_index([("created_at", DESCENDING)])

            self.db["platform_settings"].create_index([("key", ASCENDING)], unique=True)
        except PyMongoError as exc:
            logger.warning("Failed to ensure MongoDB indexes: %s", exc)

    def get_db(self) -> Database:
        if not self.connected or self.db is None:
            if not self.connect() or self.db is None:
                raise RuntimeError(f"MongoDB is not available: {self.last_error or 'connection failed'}")
        return self.db


db_manager = DatabaseManager()


def get_database() -> Database:
    return db_manager.get_db()
