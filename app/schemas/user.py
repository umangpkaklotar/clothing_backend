"""Authentication, OTP, password reset, and user profile schemas."""

from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, EmailStr, Field, model_validator


class CustomerRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    email: EmailStr
    mobile_number: str = Field(..., min_length=7, max_length=20)
    password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)

    @model_validator(mode="after")
    def passwords_match(self) -> "CustomerRegisterRequest":
        if self.password != self.confirm_password:
            raise ValueError("Password and confirm password do not match.")
        return self


class SellerRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=100)
    store_name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    mobile_number: str = Field(..., min_length=7, max_length=20)
    password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)
    business_address: str = Field(..., min_length=5, max_length=300)
    city: str = Field(..., min_length=2, max_length=80)
    state: str = Field(..., min_length=2, max_length=80)
    pin_code: str = Field(..., min_length=4, max_length=16)
    gstin: Optional[str] = Field(None, max_length=20)
    store_logo_url: Optional[str] = None
    store_logo_public_id: Optional[str] = None
    store_description: str = Field("", max_length=1000)

    @model_validator(mode="after")
    def passwords_match(self) -> "SellerRegisterRequest":
        if self.password != self.confirm_password:
            raise ValueError("Password and confirm password do not match.")
        return self


class SendOtpRequest(BaseModel):
    email: EmailStr
    purpose: Literal[
        "register_customer",
        "register_seller",
        "admin_login",
        "forgot_password",
        "verify_email",
    ]


class VerifyOtpRequest(BaseModel):
    email: EmailStr
    purpose: Literal[
        "register_customer",
        "register_seller",
        "admin_login",
        "forgot_password",
        "verify_email",
    ]
    otp_code: str = Field(..., min_length=6, max_length=6)


class UserLoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)
    expected_role: Optional[Literal["customer", "seller", "admin"]] = None
    otp_code: Optional[str] = Field(None, min_length=6, max_length=6)


class RefreshTokenRequest(BaseModel):
    refresh_token: Optional[str] = None


class ForgotPasswordRequest(BaseModel):
    email: EmailStr


class ResetPasswordRequest(BaseModel):
    email: EmailStr
    otp_code: str = Field(..., min_length=6, max_length=6)
    new_password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)

    @model_validator(mode="after")
    def passwords_match(self) -> "ResetPasswordRequest":
        if self.new_password != self.confirm_password:
            raise ValueError("Password and confirm password do not match.")
        return self


class ChangePasswordRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=128)
    new_password: str = Field(..., min_length=8, max_length=128)
    confirm_password: str = Field(..., min_length=8, max_length=128)

    @model_validator(mode="after")
    def passwords_match(self) -> "ChangePasswordRequest":
        if self.new_password != self.confirm_password:
            raise ValueError("Password and confirm password do not match.")
        return self


class UserProfileUpdateRequest(BaseModel):
    full_name: Optional[str] = Field(None, min_length=2, max_length=100)
    mobile_number: Optional[str] = Field(None, min_length=7, max_length=20)
    tryon_consent_default: Optional[bool] = None


class UserResponse(BaseModel):
    id: str
    email: str
    full_name: str
    mobile_number: str = ""
    role: str
    email_verified: bool = False
    is_active: bool = True
    tryon_consent_default: bool = False
    seller_id: Optional[str] = None
    store_id: Optional[str] = None
    store_name: Optional[str] = None
    seller_status: Optional[str] = None
    created_at: datetime


class AuthTokenResponse(BaseModel):
    access_token: str
    refresh_token: Optional[str] = None
    token_type: str = "bearer"
    user: UserResponse
