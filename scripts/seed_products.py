"""Initialize marketplace categories and initial Super Admin from .env (no default products seeded)."""

from pathlib import Path
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.database import db_manager
from app.services.audit_service import ensure_default_categories, ensure_initial_super_admin


def main() -> None:
    if not db_manager.connect():
        raise RuntimeError(f"MongoDB connection failed: {db_manager.last_error}")
    db = db_manager.get_db()
    ensure_default_categories(db)
    ensure_initial_super_admin(db)
    print(
        f"Initialized categories ({db['categories'].count_documents({})}) and verified initial Super Admin. "
        f"Products count: {db['products'].count_documents({})} (sellers create their own products)."
    )


if __name__ == "__main__":
    main()
