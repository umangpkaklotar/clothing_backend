"""Seller Excel (.xlsx) and CSV (.csv) bulk product upload routes."""

from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile
from pymongo.database import Database

from app.core.permissions import get_approved_seller
from app.core.security import get_db_dependency
from app.services.bulk_import_service import (
    generate_bulk_template,
    generate_error_report_csv,
    get_bulk_import_job,
    list_bulk_imports,
    run_bulk_import,
)

router = APIRouter(prefix="/api/seller/bulk-upload", tags=["Seller Bulk Upload"])


@router.get("/template")
def download_template(format: str = Query("xlsx", pattern="^(xlsx|csv)$")) -> Response:
    content, media_type, filename = generate_bulk_template(format)
    return Response(
        content=content,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@router.get("/history")
def bulk_import_history(
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> List[Dict[str, Any]]:
    _, profile = seller_ctx
    return list_bulk_imports(db, profile["seller_id"])


@router.post("")
async def upload_bulk_products(
    file: UploadFile = File(...),
    mode: str = Form("create"),
    images_zip: Optional[UploadFile] = File(default=None),
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    file_bytes = await file.read()
    zip_bytes = await images_zip.read() if images_zip is not None else None
    return run_bulk_import(
        db,
        seller_profile=profile,
        file_bytes=file_bytes,
        filename=file.filename or "products.xlsx",
        mode=mode.strip().lower(),
        zip_bytes=zip_bytes,
    )


@router.get("/{job_id}")
def get_bulk_import_status(
    job_id: str,
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    _, profile = seller_ctx
    return get_bulk_import_job(db, profile["seller_id"], job_id)


@router.get("/{job_id}/errors")
def download_bulk_import_errors(
    job_id: str,
    seller_ctx: Tuple[Dict[str, Any], Dict[str, Any]] = Depends(get_approved_seller),
    db: Database = Depends(get_db_dependency),
) -> Response:
    _, profile = seller_ctx
    job = get_bulk_import_job(db, profile["seller_id"], job_id)
    csv_bytes = generate_error_report_csv(job)
    return Response(
        content=csv_bytes,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="bulk-import-errors-{job_id[:8]}.csv"'},
    )
