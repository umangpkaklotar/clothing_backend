"""Comprehensive multi-vendor marketplace, security, bulk upload, order, and try-on API tests."""

import io
from pathlib import Path
import sys
import time

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from app.ai.model_loader import model_manager
from app.ai.virtual_tryon import TryOnExecutionOutput, virtual_tryon_engine
from app.core.config import get_settings
from app.core.database import db_manager
from app.core.security import hash_token_or_otp, rate_limiter
from app.main import app
from app.services.cloudinary_service import cloudinary_service, validate_safe_remote_url


@pytest.fixture(scope="module")
def client():
    settings = get_settings()
    orig_db_name = settings.DATABASE_NAME
    orig_admin_email = settings.ADMIN_EMAIL
    orig_admin_pass = settings.ADMIN_INITIAL_PASSWORD
    orig_brevo_key = settings.BREVO_API_KEY

    settings.DATABASE_NAME = "clothing_marketplace_pytest"
    settings.ADMIN_EMAIL = "upkaklotar7@gmail.com"
    settings.ADMIN_INITIAL_PASSWORD = "AdminTestPass#2026"
    # Disable live Brevo HTTP calls during automated pytest run
    settings.BREVO_API_KEY = None

    db_manager.close()
    assert db_manager.connect(), f"MongoDB required for API tests: {db_manager.last_error}"
    db = db_manager.get_db()
    for coll in db.list_collection_names():
        db[coll].delete_many({})
    rate_limiter._buckets.clear()

    with TestClient(app) as tc:
        yield tc

    db_manager.connect()
    if db_manager.client is not None:
        db_manager.client.drop_database("clothing_marketplace_pytest")
    db_manager.close()

    settings.DATABASE_NAME = orig_db_name
    settings.ADMIN_EMAIL = orig_admin_email
    settings.ADMIN_INITIAL_PASSWORD = orig_admin_pass
    settings.BREVO_API_KEY = orig_brevo_key


def _png_bytes(width: int = 320, height: int = 400) -> bytes:
    img = Image.new("RGB", (width, height), (140, 130, 120))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_health_and_super_admin_bootstrap(client: TestClient):
    res = client.get("/api/health")
    assert res.status_code == 200
    assert res.json()["database_connected"] is True

    # Admin login with bootstrapped ADMIN_INITIAL_PASSWORD
    adm_login = client.post(
        "/api/auth/login",
        json={"email": "upkaklotar7@gmail.com", "password": "AdminTestPass#2026", "expected_role": "admin"},
    )
    assert adm_login.status_code == 200
    assert adm_login.json()["user"]["role"] == "admin"

    # Refresh token rotation works and old refresh token is revoked
    refresh_tok = adm_login.json()["refresh_token"]
    ref_res = client.post("/api/auth/refresh", json={"refresh_token": refresh_tok})
    assert ref_res.status_code == 200
    assert ref_res.json()["access_token"]
    # Reusing rotated refresh token must fail
    reuse_res = client.post("/api/auth/refresh", json={"refresh_token": refresh_tok})
    assert reuse_res.status_code == 401


def test_ssrf_protection_blocks_private_urls():
    with pytest.raises(ValueError):
        validate_safe_remote_url("http://127.0.0.1/secret.png")
    with pytest.raises(ValueError):
        validate_safe_remote_url("http://169.254.169.254/latest/meta-data/")
    with pytest.raises(ValueError):
        validate_safe_remote_url("file:///etc/passwd")


def test_multi_vendor_end_to_end_flow(client: TestClient, monkeypatch):
    # Mock Cloudinary upload so unit/API test doesn't depend on external network flakiness
    monkeypatch.setattr(
        cloudinary_service,
        "upload_bytes",
        lambda payload, folder, max_dim=1280, public_name=None: {
            "image_url": f"https://res.cloudinary.com/demo/image/upload/{folder}/img.png",
            "public_id": f"{folder}/img",
        },
    )
    monkeypatch.setattr(
        cloudinary_service,
        "download_and_upload_remote_url",
        lambda url, folder, max_dim=1280: {
            "image_url": f"https://res.cloudinary.com/demo/image/upload/{folder}/remote.png",
            "public_id": f"{folder}/remote",
        },
    )
    monkeypatch.setattr(cloudinary_service, "delete_image", lambda pid: True)

    db = db_manager.get_db()

    # 1. Customer registration + OTP verification
    cust_reg = client.post(
        "/api/auth/register/customer",
        json={
            "full_name": "Riya Patel",
            "email": "riya@example.com",
            "mobile_number": "9876543210",
            "password": "CustomerPass#1",
            "confirm_password": "CustomerPass#1",
        },
    )
    assert cust_reg.status_code == 201
    cust_headers = {"Authorization": f"Bearer {cust_reg.json()['access_token']}"}

    # Inject known OTP hash to verify single-use OTP flow
    db["email_otps"].update_many(
        {"email": "riya@example.com", "purpose": "register_customer", "used": False},
        {"$set": {"otp_hash": hash_token_or_otp("riya@example.com:register_customer:123456")}},
    )
    v_res = client.post(
        "/api/auth/verify-otp",
        json={"email": "riya@example.com", "purpose": "register_customer", "otp_code": "123456"},
    )
    assert v_res.status_code == 200
    assert v_res.json()["verified"] is True

    # Customer cannot access seller or admin endpoints
    assert client.get("/api/seller/dashboard", headers=cust_headers).status_code == 403
    assert client.get("/api/admin/dashboard", headers=cust_headers).status_code == 403

    # 2. Seller 1 & Seller 2 registration (start in pending status)
    s1_reg = client.post(
        "/api/auth/register/seller",
        json={
            "full_name": "Aarav Shah",
            "store_name": "Urban Fashion",
            "email": "urban@example.com",
            "mobile_number": "9998887771",
            "password": "SellerPass#1",
            "confirm_password": "SellerPass#1",
            "business_address": "12 MG Road",
            "city": "Bengaluru",
            "state": "Karnataka",
            "pin_code": "560001",
            "store_description": "Contemporary menswear",
        },
    )
    assert s1_reg.status_code == 201
    s1_token = s1_reg.json()["access_token"]
    s1_headers = {"Authorization": f"Bearer {s1_token}"}
    s1_id = s1_reg.json()["user"]["seller_id"]

    # Pending seller cannot publish products
    pending_create = client.post(
        "/api/seller/products",
        headers=s1_headers,
        json={
            "name": "Pending Shirt",
            "description": "Cannot publish while pending",
            "brand": "Urban",
            "gender": "men",
            "category": "Shirts",
            "sku": "URB-01",
            "regular_price": 100.0,
            "selling_price": 80.0,
            "images": [{"image_url": "https://res.cloudinary.com/demo/image/upload/shirt.png"}],
            "variants": [{"size": "M", "color": "White", "stock": 5, "sku": "URB-01-WHT-M"}],
        },
    )
    assert pending_create.status_code == 403

    s2_reg = client.post(
        "/api/auth/register/seller",
        json={
            "full_name": "Meera Kapoor",
            "store_name": "Royal Clothing",
            "email": "royal@example.com",
            "mobile_number": "9998887772",
            "password": "SellerPass#2",
            "confirm_password": "SellerPass#2",
            "business_address": "45 Linking Road",
            "city": "Mumbai",
            "state": "Maharashtra",
            "pin_code": "400050",
            "store_description": "Luxury womenswear",
        },
    )
    assert s2_reg.status_code == 201
    s2_headers = {"Authorization": f"Bearer {s2_reg.json()['access_token']}"}
    s2_id = s2_reg.json()["user"]["seller_id"]

    # 3. Admin approves both sellers & records audit logs
    adm_login = client.post(
        "/api/auth/login",
        json={"email": "upkaklotar7@gmail.com", "password": "AdminTestPass#2026", "expected_role": "admin"},
    )
    adm_headers = {"Authorization": f"Bearer {adm_login.json()['access_token']}"}

    assert client.put(f"/api/admin/sellers/{s1_id}/approve", headers=adm_headers, json={"reason": "Verified"}).status_code == 200
    assert client.put(f"/api/admin/sellers/{s2_id}/approve", headers=adm_headers, json={"reason": "Verified"}).status_code == 200

    logs_res = client.get("/api/admin/audit-logs", headers=adm_headers)
    assert logs_res.status_code == 200
    assert len(logs_res.json()) >= 2

    # 4. Seller 1 creates product manually with size variants
    up_img = client.post(
        "/api/seller/upload-image",
        headers=s1_headers,
        files={"file": ("shirt.png", _png_bytes(), "image/png")},
    )
    assert up_img.status_code == 200

    p1_res = client.post(
        "/api/seller/products",
        headers=s1_headers,
        json={
            "name": "Oxford Classic Shirt",
            "description": "Tailored cotton oxford shirt.",
            "brand": "Urban Tailors",
            "gender": "men",
            "category": "Shirts",
            "sku": "URB-OXF-01",
            "regular_price": 120.0,
            "selling_price": 90.0,
            "material": "100% Cotton",
            "images": [up_img.json()],
            "garment_photo_type": "flat-lay",
            "variants": [
                {"size": "M", "color": "White", "stock": 3, "sku": "URB-OXF-WHT-M"},
                {"size": "L", "color": "White", "stock": 10, "sku": "URB-OXF-WHT-L"},
            ],
        },
    )
    assert p1_res.status_code == 201
    p1 = p1_res.json()
    assert p1["store_name"] == "Urban Fashion"
    assert p1["vton_category"] == "tops"

    # Seller 2 cannot modify or delete Seller 1's product
    assert client.put(f"/api/seller/products/{p1['id']}", headers=s2_headers, json={"name": "Hijack"}).status_code == 403
    assert client.delete(f"/api/seller/products/{p1['id']}", headers=s2_headers).status_code == 403

    # 5. Seller 2 uses Excel Bulk Upload
    tmpl = client.get("/api/seller/bulk-upload/template?format=xlsx", headers=s2_headers)
    assert tmpl.status_code == 200

    df = pd.DataFrame(
        [
            {
                "product_name": "Royal Satin Midi Dress",
                "sku": "ROY-DRS-01",
                "brand": "Royal Atelier",
                "description": "Bias cut satin dress.",
                "gender": "women",
                "category": "Dresses",
                "subcategory": "Midi",
                "regular_price": 200.0,
                "selling_price": 150.0,
                "color": "Emerald",
                "size": "S",
                "stock": 4,
                "material": "Silk Satin",
                "image_url": "https://example.com/dress.png",
                "additional_image_urls": "",
                "tryon_image_url": "https://example.com/dress.png",
                "tryon_category": "one-pieces",
                "garment_photo_type": "flat-lay",
                "status": "active",
            }
        ]
    )
    xlsx_buf = io.BytesIO()
    df.to_excel(xlsx_buf, index=False, engine="openpyxl")
    bulk_res = client.post(
        "/api/seller/bulk-upload",
        headers=s2_headers,
        data={"mode": "create"},
        files={"file": ("royal_products.xlsx", xlsx_buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert bulk_res.status_code == 200
    assert bulk_res.json()["success_count"] == 1
    assert bulk_res.json()["created_products"] == 1

    # Seller 2 also uploads Kids (Boys & Girls) catalog with age sizes & JSON-array size_chart
    kids_df = pd.DataFrame(
        [
            {
                "product_name": "Boys Fleece Sweatshirt",
                "base_sku": "KIDS-B-001",
                "sku": "KIDS-B-001-2Y",
                "variant_sku": "KIDS-B-001-2Y",
                "brand": "Royal Kids",
                "description": "Soft cotton fleece sweatshirt for boys.",
                "gender": "Boys",
                "category": "Sweatshirts",
                "subcategory": "Regular Fit",
                "regular_price": 45.0,
                "selling_price": 35.0,
                "color": "Navy",
                "size": "2 YRS",
                "stock": 8,
                "material": "Cotton",
                "image_url": "https://example.com/kids_boys.png",
                "tryon_image_url": "https://example.com/kids_boys.png",
                "tryon_category": "tops",
                "garment_photo_type": "model",
                "enable_virtual_tryon": True,
                "size_chart": '[{"size":"2 YRS","age_group":"2 YRS"}]',
                "status": "active",
            },
            {
                "product_name": "Girls Active Track Pants",
                "base_sku": "KIDS-G-002",
                "sku": "KIDS-G-002-6Y",
                "variant_sku": "KIDS-G-002-6Y",
                "brand": "Royal Kids",
                "description": "Breathable track pants for girls.",
                "gender": "Girls",
                "category": "Track Pants",
                "subcategory": "Relaxed Fit",
                "regular_price": 40.0,
                "selling_price": 32.0,
                "color": "Rose",
                "size": "6 YRS",
                "stock": 6,
                "material": "Cotton Blend",
                "image_url": "https://example.com/kids_girls.png",
                "tryon_image_url": "https://example.com/kids_girls.png",
                "tryon_category": "bottoms",
                "garment_photo_type": "model",
                "enable_virtual_tryon": True,
                "size_chart": '[{"size":"6 YRS","age_group":"6 YRS"}]',
                "status": "active",
            },
        ]
    )
    kids_buf = io.BytesIO()
    kids_df.to_excel(kids_buf, index=False, engine="openpyxl")
    kids_bulk_res = client.post(
        "/api/seller/bulk-upload",
        headers=s2_headers,
        data={"mode": "create"},
        files={"file": ("kids_catalog.xlsx", kids_buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert kids_bulk_res.status_code == 200
    assert kids_bulk_res.json()["success_count"] == 2
    assert kids_bulk_res.json()["failed_count"] == 0
    assert kids_bulk_res.json()["created_products"] == 2

    kids_catalog = client.get("/api/products", params={"gender": "kids"})
    assert kids_catalog.status_code == 200
    assert kids_catalog.json()["total"] == 2
    boys_catalog = client.get("/api/products", params={"gender": "boys"})
    assert boys_catalog.json()["total"] == 1
    assert boys_catalog.json()["items"][0]["size_chart"][0]["size"] == "2 YRS"

    # Public storefront & catalog lookup
    store1 = client.get(f"/api/stores/{s1_id}")
    assert store1.status_code == 200
    assert store1.json()["store"]["store_name"] == "Urban Fashion"
    assert store1.json()["total"] == 1

    # 6. Multi-vendor Cart + Atomic Stock Checkout (items from Seller 1 & Seller 2)
    p2 = client.get("/api/products", params={"seller_id": s2_id, "search": "Royal Satin"}).json()["items"][0]
    p1_var_m = [v for v in p1["variants"] if v["size"] == "M"][0]
    p2_var_s = p2["variants"][0]

    assert client.post(
        "/api/cart/add",
        headers=cust_headers,
        json={"product_id": p1["id"], "variant_id": p1_var_m["id"], "size": "M", "color": "White", "quantity": 2},
    ).status_code == 200
    assert client.post(
        "/api/cart/add",
        headers=cust_headers,
        json={"product_id": p2["id"], "variant_id": p2_var_s["id"], "size": "S", "color": "Emerald", "quantity": 1},
    ).status_code == 200

    order_res = client.post(
        "/api/orders",
        headers=cust_headers,
        json={
            "payment_mode": "cod_demo",
            "shipping_address": {
                "full_name": "Riya Patel",
                "email": "riya@example.com",
                "phone": "9876543210",
                "address_line1": "22 Marine Drive",
                "city": "Mumbai",
                "state": "Maharashtra",
                "postal_code": "400001",
                "country": "India",
            },
        },
    )
    assert order_res.status_code == 201
    order_body = order_res.json()
    assert len(order_body["sub_orders"]) == 2

    # Variant stock atomically decremented (p1 size M was 3, bought 2 -> 1 left)
    p1_after = client.get(f"/api/products/{p1['id']}").json()
    m_after = [v for v in p1_after["variants"] if v["size"] == "M"][0]
    assert m_after["stock"] == 1

    # Seller 1 sees only Seller 1's sub-order and cannot update Seller 2's sub-order
    s1_orders = client.get("/api/seller/orders", headers=s1_headers).json()
    s2_orders = client.get("/api/seller/orders", headers=s2_headers).json()
    assert len(s1_orders) == 1
    assert len(s2_orders) == 1
    assert client.put(
        f"/api/seller/orders/{s2_orders[0]['id']}/status",
        headers=s1_headers,
        json={"order_status": "Packed"},
    ).status_code == 403

    # Seller 1 accepts and confirms their order -> 5-day ETA, auto tracking, Confirmed tracking event
    confirm_res = client.post(
        f"/api/seller/orders/{s1_orders[0]['id']}/confirm",
        headers=s1_headers,
        json={"shipping_carrier": "Delhivery"},
    )
    assert confirm_res.status_code == 200
    confirmed_sub = confirm_res.json()
    assert confirmed_sub["order_status"] == "Confirmed"
    assert confirmed_sub["estimated_delivery_date"]
    assert confirmed_sub["tracking_number"]
    assert any(ev["status"] == "Confirmed" for ev in confirmed_sub["tracking_events"])

    # Seller 1 downloads shipping label PDF; Seller 2 is blocked (403)
    label_res = client.get(f"/api/seller/orders/{s1_orders[0]['id']}/label", headers=s1_headers)
    assert label_res.status_code == 200
    assert label_res.headers["content-type"].startswith("application/pdf")
    assert label_res.content.startswith(b"%PDF")
    assert client.get(f"/api/seller/orders/{s2_orders[0]['id']}/label", headers=s1_headers).status_code == 403

    # Seller 1 updates status to Shipped with hub location
    ship_res = client.put(
        f"/api/seller/orders/{s1_orders[0]['id']}/status",
        headers=s1_headers,
        json={
            "order_status": "Shipped",
            "tracking_number": "TRK999",
            "shipping_carrier": "Delhivery",
            "location": "Surat Logistics Hub",
        },
    )
    assert ship_res.status_code == 200
    assert any(ev.get("location") == "Surat Logistics Hub" for ev in ship_res.json()["tracking_events"])

    # Customer tracks live order locations and downloads PDF invoice (unauthorized user blocked)
    cust_orders = client.get("/api/orders", headers=cust_headers).json()
    assert len(cust_orders) == 1
    assert cust_orders[0]["estimated_delivery_date"]
    assert any(
        ev.get("location") == "Surat Logistics Hub"
        for sub in cust_orders[0]["sub_orders"]
        for ev in sub.get("tracking_events", [])
    )
    invoice_res = client.get(f"/api/orders/{order_body['id']}/invoice", headers=cust_headers)
    assert invoice_res.status_code == 200
    assert invoice_res.headers["content-type"].startswith("application/pdf")
    assert invoice_res.content.startswith(b"%PDF")
    assert client.get(f"/api/orders/{order_body['id']}/invoice", headers=s2_headers).status_code == 403


def test_tryon_consent_and_job_ownership(client: TestClient, monkeypatch):
    settings = get_settings()
    orig_provider = settings.AI_PROVIDER
    orig_url = settings.MODAL_TRYON_URL
    orig_tok = settings.MODAL_API_TOKEN
    orig_limit = settings.TRYON_RATE_LIMIT_REQUESTS

    settings.AI_PROVIDER = "modal"
    settings.MODAL_TRYON_URL = "https://mock-modal.modal.run"
    settings.MODAL_API_TOKEN = "modal_test_secret_token"
    settings.TRYON_RATE_LIMIT_REQUESTS = 3

    try:
        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "ok"

        login = client.post("/api/auth/login", json={"email": "riya@example.com", "password": "CustomerPass#1"})
        cust_headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
        rate_limiter._buckets.clear()

        model_manager.load_at_startup()
        st_res = client.get("/api/model/status")
        assert st_res.status_code == 200
        st_json = st_res.json()
        assert st_json["provider"] == "modal"
        assert st_json["device"] == "modal-t4"
        assert "modal_test_secret_token" not in st_res.text

        # Mock Modal HTTP client so no model runs locally on this laptop
        from app.ai.modal_tryon import modal_tryon_client

        monkeypatch.setattr(
            modal_tryon_client,
            "predict",
            lambda **kwargs: (Image.fromarray(np.full((320, 256, 3), 175, dtype=np.uint8)), "tops", 12.5),
        )

        # 1. Direct POST /try-on returns job_id, keeps zero files on disk, serves PNG
        from app.services.storage_service import storage_service

        before_persons = set(storage_service.persons_dir.iterdir()) if storage_service.persons_dir.exists() else set()
        direct_res = client.post(
            "/try-on",
            headers=cust_headers,
            data={"category": "auto", "photo_type": "flat-lay", "num_timesteps": "20", "seed": "42"},
            files={
                "person": ("person.png", _png_bytes(), "image/png"),
                "garment": ("garment.png", _png_bytes(), "image/png"),
            },
        )
        assert direct_res.status_code == 202
        job_id = direct_res.json()["job_id"]

        poll = None
        for _ in range(40):
            poll = client.get(f"/try-on/jobs/{job_id}", headers=cust_headers)
            assert poll.status_code == 200
            if poll.json()["status"] in ("Completed", "Failed", "Cancelled"):
                break
            time.sleep(0.1)

        assert poll is not None
        body = poll.json()
        assert body["status"] == "Completed"
        assert body["preservation_metrics"]["provider"] == "modal"
        assert body["preservation_metrics"]["detected_category"] == "tops"

        png_res = client.get(f"/try-on/result/{job_id}", headers=cust_headers)
        assert png_res.status_code == 200
        assert png_res.headers["content-type"].startswith("image/png")

        after_persons = set(storage_service.persons_dir.iterdir()) if storage_service.persons_dir.exists() else set()
        assert after_persons == before_persons

        # 2. Enforce 10 MB upload limit
        oversized = b"0" * (10 * 1024 * 1024 + 10)
        too_big = client.post(
            "/try-on",
            headers=cust_headers,
            data={"category": "tops", "photo_type": "flat-lay"},
            files={
                "person": ("huge.png", oversized, "image/png"),
                "garment": ("garment.png", _png_bytes(), "image/png"),
            },
        )
        assert too_big.status_code == 413

        # 3. Cancel active job + per-user rate limit (max 3 requests in window)
        import threading
        from app.ai.model_loader import TryOnCancelledError

        gate = threading.Event()

        orig_run_inference = virtual_tryon_engine.run_inference

        def slow_run(**kwargs):
            for _ in range(40):
                if kwargs.get("cancel_check") and kwargs["cancel_check"]():
                    raise TryOnCancelledError("Cancelled in test")
                if gate.is_set():
                    break
                time.sleep(0.05)
            out = Image.fromarray(np.full((320, 256, 3), 175, dtype=np.uint8))
            return TryOnExecutionOutput(final_image=out, raw_generated_image=out, duration_seconds=0.1)

        monkeypatch.setattr(virtual_tryon_engine, "run_inference", slow_run)
        product_id = client.get("/api/products").json()["items"][0]["id"]
        monkeypatch.setattr(
            "app.services.tryon_service._load_product_garment_image",
            lambda ref, max_dim=1024: Image.new("RGB", (256, 320), (90, 100, 110)),
        )
        slow_res = client.post(
            "/api/tryon/generate",
            headers=cust_headers,
            data={"product_id": product_id, "mode": "fast", "seed": "99"},
            files={"person_image": ("me2.png", _png_bytes(), "image/png")},
        )
        assert slow_res.status_code == 202
        slow_id = slow_res.json()["job_id"]

        cancel_res = client.post(f"/api/tryon/jobs/{slow_id}/cancel", headers=cust_headers)
        assert cancel_res.status_code == 200
        for _ in range(40):
            cp = client.get(f"/api/tryon/jobs/{slow_id}", headers=cust_headers)
            if cp.json()["status"] in ("Cancelled", "Failed", "Completed"):
                break
            time.sleep(0.1)
        gate.set()
        assert cp.json()["status"] == "Cancelled"

        # Exceed per-user rate limit on next call (3 already consumed: direct, oversized? oversized runs after rate limit check)
        rate_limited = client.post(
            "/try-on",
            headers=cust_headers,
            data={"category": "auto", "photo_type": "flat-lay"},
            files={
                "person": ("person.png", _png_bytes(), "image/png"),
                "garment": ("garment.png", _png_bytes(), "image/png"),
            },
        )
        assert rate_limited.status_code == 429

        # 4. Monthly $25 budget cap locks quota and keeps /health operational
        from datetime import datetime, timezone
        from app.ai.modal_tryon import ModalTryOnError

        rate_limiter._buckets.clear()
        settings.TRYON_RATE_LIMIT_REQUESTS = 20
        monkeypatch.setattr(virtual_tryon_engine, "run_inference", orig_run_inference)

        def quota_fail(**kwargs):
            raise ModalTryOnError("Monthly AI quota exhausted", code="quota_exhausted")

        monkeypatch.setattr(modal_tryon_client, "predict", quota_fail)
        q_res = client.post(
            "/try-on",
            headers=cust_headers,
            data={"category": "auto", "photo_type": "flat-lay"},
            files={
                "person": ("person.png", _png_bytes(), "image/png"),
                "garment": ("garment.png", _png_bytes(), "image/png"),
            },
        )
        assert q_res.status_code == 202
        q_job_id = q_res.json()["job_id"]
        q_poll = None
        for _ in range(40):
            q_poll = client.get(f"/try-on/jobs/{q_job_id}", headers=cust_headers)
            if q_poll.json()["status"] in ("Completed", "Failed", "Cancelled"):
                break
            time.sleep(0.1)
        assert q_poll is not None
        assert q_poll.json()["status"] == "Failed"
        assert q_poll.json()["error"] == "Monthly AI quota exhausted"

        status_after = client.get("/api/model/status").json()
        assert status_after["quota_exhausted"] is True
        assert status_after["loaded"] is False
        assert status_after["availability_message"] == "Monthly AI quota exhausted"

        blocked = client.post(
            "/try-on",
            headers=cust_headers,
            data={"category": "auto", "photo_type": "flat-lay"},
            files={
                "person": ("person.png", _png_bytes(), "image/png"),
                "garment": ("garment.png", _png_bytes(), "image/png"),
            },
        )
        assert blocked.status_code == 429
        assert blocked.json()["detail"] == "Monthly AI quota exhausted"
        assert client.get("/health").status_code == 200
    finally:
        settings.AI_PROVIDER = orig_provider
        settings.MODAL_TRYON_URL = orig_url
        settings.MODAL_API_TOKEN = orig_tok
        settings.TRYON_RATE_LIMIT_REQUESTS = orig_limit
        model_manager.load_at_startup()
