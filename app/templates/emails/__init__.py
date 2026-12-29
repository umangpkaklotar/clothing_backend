"""Responsive HTML email templates rendered cleanly with HTML escaping."""

import html
from typing import Any, Dict, List


def _wrap_email(title: str, preheader: str, body_html: str) -> str:
    safe_title = html.escape(title)
    safe_pre = html.escape(preheader)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title}</title>
</head>
<body style="margin:0;padding:0;background-color:#FAF8F5;font-family:'Helvetica Neue',Arial,sans-serif;color:#171717;">
  <div style="display:none;max-height:0;overflow:hidden;">{safe_pre}</div>
  <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="padding:32px 16px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" style="max-width:580px;background:#FFFFFF;border:1px solid #E5E0D8;border-radius:16px;overflow:hidden;">
          <tr>
            <td style="background:#0C0C0E;padding:24px 32px;text-align:left;">
              <div style="font-size:11px;letter-spacing:3px;text-transform:uppercase;color:#C69C6D;">MAISON VÉRA MARKETPLACE</div>
              <div style="font-size:22px;font-weight:600;color:#FAF8F5;margin-top:6px;">{safe_title}</div>
            </td>
          </tr>
          <tr>
            <td style="padding:28px 32px;font-size:14px;line-height:1.65;color:#262626;">
              {body_html}
            </td>
          </tr>
          <tr>
            <td style="background:#F4EFE8;padding:16px 32px;font-size:12px;color:#737373;">
              This is an automated security/marketplace message from Maison Véra. Never share your OTP codes with anyone.
            </td>
          </tr>
        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""


def render_otp_email(recipient_name: str, otp_code: str, purpose_label: str, expiry_minutes: int) -> str:
    safe_name = html.escape(recipient_name or "there")
    safe_purpose = html.escape(purpose_label)
    safe_otp = html.escape(otp_code)
    body = f"""
    <p>Hello {safe_name},</p>
    <p>Use the verification code below to complete your <strong>{safe_purpose}</strong>:</p>
    <div style="margin:24px 0;padding:18px;background:#FAF8F5;border:1px solid #C69C6D;border-radius:12px;text-align:center;">
      <span style="font-size:32px;font-weight:700;letter-spacing:8px;color:#0C0C0E;">{safe_otp}</span>
    </div>
    <p>This one-time code expires in <strong>{expiry_minutes} minutes</strong> and can only be used once.</p>
    <p style="color:#737373;font-size:12px;">If you did not request this verification, you may safely ignore this email.</p>
    """
    return _wrap_email("Verification Code", f"Your verification code is {safe_otp}", body)


def render_seller_decision_email(store_name: str, approved: bool, reason: str = "") -> str:
    safe_store = html.escape(store_name)
    safe_reason = html.escape(reason) if reason else ""
    if approved:
        body = f"""
        <p>Congratulations! Your marketplace store <strong>{safe_store}</strong> has been approved.</p>
        <p>You can now log into your Seller Studio to add clothing products, upload size variants, or bulk-import via Excel/CSV.</p>
        """
        return _wrap_email("Seller Store Approved", f"{safe_store} is now approved", body)
    body = f"""
    <p>We reviewed your seller application for <strong>{safe_store}</strong>.</p>
    <p>Status: <strong>Not Approved / Suspended</strong></p>
    {f'<p>Reason: {safe_reason}</p>' if safe_reason else ''}
    <p>Contact marketplace support if you need additional details.</p>
    """
    return _wrap_email("Seller Application Update", f"Update for {safe_store}", body)


def render_order_email(
    recipient_name: str,
    order_number: str,
    items: List[Dict[str, Any]],
    total_amount: float,
    status_label: str,
    heading: str = "Order Confirmation",
    delivery_message: str = "",
    tracking_number: str = "",
    shipping_carrier: str = "",
) -> str:
    safe_name = html.escape(recipient_name or "Customer")
    safe_num = html.escape(order_number)
    safe_status = html.escape(status_label)
    safe_delivery = html.escape(delivery_message) if delivery_message else ""
    safe_trk = html.escape(tracking_number) if tracking_number else ""
    safe_carrier = html.escape(shipping_carrier) if shipping_carrier else ""
    rows = "".join(
        f"<tr><td style='padding:6px 0;border-bottom:1px solid #EFECE6;'>{html.escape(str(it.get('name')))} "
        f"({html.escape(str(it.get('size')))} / {html.escape(str(it.get('color')))}) × {int(it.get('quantity', 1))}</td>"
        f"<td align='right' style='padding:6px 0;border-bottom:1px solid #EFECE6;'>${float(it.get('line_total', 0)):.2f}</td></tr>"
        for it in items
    )
    carrier_line = (
        f"<p style='margin:6px 0 0 0;font-size:12px;color:#525252;'>"
        f"Carrier: {safe_carrier or 'Atelier Express'} | Tracking #: <strong>{safe_trk}</strong></p>"
        if safe_trk
        else ""
    )
    delivery_block = (
        f"<div style='margin:14px 0;padding:14px 16px;background:#FAF8F5;border-left:4px solid #C69C6D;border-radius:8px;'>"
        f"<p style='margin:0;font-weight:600;color:#0C0C0E;'>{safe_delivery}</p>"
        f"{carrier_line}"
        f"</div>"
        if (safe_delivery or carrier_line)
        else ""
    )
    body = f"""
    <p>Hello {safe_name},</p>
    <p>Order <strong>{safe_num}</strong> is currently <strong>{safe_status}</strong>.</p>
    {delivery_block}
    <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="margin:16px 0;font-size:13px;">
      {rows}
      <tr>
        <td style="padding-top:12px;font-weight:700;">Total</td>
        <td align="right" style="padding-top:12px;font-weight:700;">${total_amount:.2f}</td>
      </tr>
    </table>
    """
    return _wrap_email(heading, f"Order {safe_num}: {safe_status}", body)


def render_low_stock_email(store_name: str, product_name: str, sku: str, remaining_stock: int) -> str:
    body = f"""
    <p>Low-stock alert for <strong>{html.escape(store_name)}</strong>:</p>
    <ul>
      <li>Product: <strong>{html.escape(product_name)}</strong></li>
      <li>Variant SKU: <strong>{html.escape(sku)}</strong></li>
      <li>Remaining Stock: <strong>{remaining_stock}</strong></li>
    </ul>
    <p>Restock this variant in your Seller Inventory dashboard to prevent missed orders.</p>
    """
    return _wrap_email("Low Stock Alert", f"Low stock on {sku}", body)


def render_security_email(recipient_name: str, event_summary: str) -> str:
    body = f"""
    <p>Hello {html.escape(recipient_name or 'User')},</p>
    <p>A security event occurred on your Maison Véra account:</p>
    <p><strong>{html.escape(event_summary)}</strong></p>
    <p>If this was not you, reset your password immediately.</p>
    """
    return _wrap_email("Account Security Notice", event_summary, body)
