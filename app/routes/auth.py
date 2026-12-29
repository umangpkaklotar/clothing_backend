"""Multi-role authentication, OTP, refresh rotation, password reset, and profile endpoints."""

from typing import Any, Dict, Optional

from fastapi import APIRouter, Body, Depends, File, HTTPException, Request, Response, UploadFile, status
from pymongo.database import Database

from app.core.config import get_settings
from app.core.security import generate_csrf_token, get_current_user, get_db_dependency
from app.schemas.user import (
    ChangePasswordRequest,
    CustomerRegisterRequest,
    ForgotPasswordRequest,
    RefreshTokenRequest,
    ResetPasswordRequest,
    SellerRegisterRequest,
    SendOtpRequest,
    UserLoginRequest,
    UserProfileUpdateRequest,
    UserResponse,
    VerifyOtpRequest,
)
from app.services.auth_service import (
    change_user_password,
    login_user,
    logout_user,
    refresh_user_session,
    register_customer,
    register_seller,
    request_password_reset,
    reset_password_with_otp,
    sanitize_user,
    update_user_profile,
    verify_user_otp,
)
from app.services.cloudinary_service import cloudinary_service
from app.services.otp_service import issue_and_send_otp

router = APIRouter(prefix="/api/auth", tags=["Authentication"])


def _set_auth_cookies(response: Response, access_token: str, refresh_token: str) -> None:
    settings = get_settings()
    secure_cookie = settings.APP_ENV == "production"
    response.set_cookie(
        key="access_token",
        value=access_token,
        httponly=True,
        secure=secure_cookie,
        samesite="lax",
        max_age=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
    )
    response.set_cookie(
        key="refresh_token",
        value=refresh_token,
        httponly=True,
        secure=secure_cookie,
        samesite="lax",
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
    )
    response.set_cookie(
        key="csrf_token",
        value=generate_csrf_token(),
        httponly=False,
        secure=secure_cookie,
        samesite="lax",
        max_age=settings.REFRESH_TOKEN_EXPIRE_DAYS * 86400,
    )


@router.post("/register/customer", status_code=status.HTTP_201_CREATED)
def register_customer_endpoint(
    payload: CustomerRegisterRequest,
    response: Response,
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    res = register_customer(db, payload)
    _set_auth_cookies(response, res["access_token"], res["refresh_token"])
    return res


@router.post("/register/seller", status_code=status.HTTP_201_CREATED)
def register_seller_endpoint(
    payload: SellerRegisterRequest,
    response: Response,
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    res = register_seller(db, payload)
    _set_auth_cookies(response, res["access_token"], res["refresh_token"])
    return res


@router.post("/upload-store-logo")
async def upload_registration_logo(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Allow a registering seller to upload a validated store logo to Cloudinary."""
    payload = await file.read()
    settings = get_settings()
    if len(payload) > settings.MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Logo exceeds max upload size.")
    try:
        asset = cloudinary_service.upload_bytes(
            payload,
            folder="clothing_website/sellers/onboarding/logo",
            max_dim=512,
        )
        return asset
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("/send-otp")
def send_otp_endpoint(
    payload: SendOtpRequest,
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    user = db["users"].find_one({"email": payload.email.strip().lower()}, {"_id": 0})
    return issue_and_send_otp(
        db,
        email=payload.email,
        purpose=payload.purpose,
        recipient_name=user.get("full_name", "") if user else "",
        user_id=user.get("id") if user else None,
    )


@router.post("/verify-otp")
def verify_otp_endpoint(
    payload: VerifyOtpRequest,
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return verify_user_otp(db, email=payload.email, purpose=payload.purpose, otp_code=payload.otp_code)


@router.post("/login")
def login_endpoint(
    payload: UserLoginRequest,
    request: Request,
    response: Response,
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    res = login_user(db, payload, client_ip=client_ip)
    _set_auth_cookies(response, res["access_token"], res["refresh_token"])
    return res


@router.post("/refresh")
def refresh_endpoint(
    request: Request,
    response: Response,
    payload: Optional[RefreshTokenRequest] = Body(default=None),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    token = (payload.refresh_token if payload else None) or request.cookies.get("refresh_token")
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Refresh token required.")
    res = refresh_user_session(db, token)
    _set_auth_cookies(response, res["access_token"], res["refresh_token"])
    return res


@router.post("/logout")
def logout_endpoint(
    request: Request,
    response: Response,
    payload: Optional[RefreshTokenRequest] = Body(default=None),
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, str]:
    token = (payload.refresh_token if payload else None) or request.cookies.get("refresh_token")
    logout_user(db, current_user["id"], refresh_token_str=token)
    response.delete_cookie("access_token")
    response.delete_cookie("refresh_token")
    response.delete_cookie("csrf_token")
    return {"message": "Logged out successfully."}


@router.post("/forgot-password")
def forgot_password_endpoint(
    payload: ForgotPasswordRequest,
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return request_password_reset(db, payload.email)


@router.post("/reset-password")
def reset_password_endpoint(
    payload: ResetPasswordRequest,
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return reset_password_with_otp(db, payload)


@router.post("/change-password")
def change_password_endpoint(
    payload: ChangePasswordRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return change_user_password(db, current_user, payload)


@router.get("/me", response_model=UserResponse)
def me_endpoint(
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return sanitize_user(current_user, db=db)


@router.put("/me", response_model=UserResponse)
def update_me_endpoint(
    payload: UserProfileUpdateRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
    db: Database = Depends(get_db_dependency),
) -> Dict[str, Any]:
    return update_user_profile(db, current_user["id"], payload)
