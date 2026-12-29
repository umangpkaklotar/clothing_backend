"""Printable PDF generation for Seller Shipping Labels and Customer Order Invoices."""

from datetime import datetime
from typing import Any, Dict, List

from fpdf import FPDF


def _ascii(val: Any) -> str:
    """Normalize text for built-in Helvetica PDF font safely."""
    text = str(val or "")
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "é": "e",
        "É": "E",
        "₹": "Rs.",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _fmt_dt(dt: Any) -> str:
    if isinstance(dt, datetime):
        return dt.strftime("%d %b %Y")
    if dt:
        return str(dt)[:10]
    return "-"


def generate_shipping_label_pdf(
    sub_order: Dict[str, Any],
    seller_profile: Dict[str, Any],
) -> bytes:
    """Generate a printable 1-page shipping label PDF for a seller sub-order."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=12)

    # Outer shipping box
    pdf.set_draw_color(20, 20, 20)
    pdf.set_line_width(0.6)
    pdf.rect(10, 10, 190, 270)

    # Header band
    pdf.set_fill_color(12, 12, 14)
    pdf.rect(10, 10, 190, 22, style="F")
    pdf.set_text_color(250, 248, 245)
    pdf.set_xy(15, 14)
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(110, 7, "MAISON VERA MARKETPLACE - SHIPPING LABEL")
    pdf.set_xy(15, 22)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(110, 5, _ascii(f"Store: {sub_order.get('store_name', '')} ({sub_order.get('seller_id', '')})"))

    pdf.set_xy(135, 14)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(60, 7, _ascii(sub_order.get("sub_order_number", "")), align="R")
    pdf.set_xy(135, 22)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(60, 5, _ascii(f"Parent: {sub_order.get('order_number', '')}"), align="R")

    pdf.set_text_color(20, 20, 20)

    # Carrier & Tracking strip
    pdf.set_xy(15, 38)
    pdf.set_font("Helvetica", "B", 11)
    carrier = sub_order.get("shipping_carrier") or "Atelier Express"
    tracking = sub_order.get("tracking_number") or "Pending Tracking"
    pdf.cell(90, 6, _ascii(f"CARRIER: {carrier.upper()}"))
    pdf.cell(90, 6, _ascii(f"TRACKING #: {tracking}"), align="R", ln=1)

    pdf.set_x(15)
    pdf.set_font("Helvetica", "", 9)
    est = _fmt_dt(sub_order.get("estimated_delivery_date"))
    pdf.cell(90, 5, _ascii(f"Status: {sub_order.get('order_status', 'Confirmed')}"))
    pdf.cell(90, 5, _ascii(f"Est. Delivery (5 Days): {est}"), align="R", ln=1)

    pdf.line(10, 53, 200, 53)

    # Deliver To & Ship From boxes
    addr = sub_order.get("shipping_address") or {}
    pdf.set_xy(15, 58)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(95, 6, "DELIVER TO (CUSTOMER):", ln=0)
    pdf.cell(85, 6, "SHIP FROM (SELLER):", ln=1)

    y_start = 65
    pdf.set_xy(15, y_start)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(92, 6, _ascii(addr.get("full_name", "")), ln=1)
    pdf.set_x(15)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(
        90,
        5,
        _ascii(
            f"{addr.get('address_line1', '')}\n"
            f"{addr.get('city', '')}, {addr.get('state', '')} - {addr.get('postal_code', '')}\n"
            f"{addr.get('country', '')}\n"
            f"Phone: {addr.get('phone', '')}"
        ),
    )

    pdf.set_xy(110, y_start)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(85, 6, _ascii(seller_profile.get("store_name", sub_order.get("store_name", ""))), ln=1)
    pdf.set_xy(110, y_start + 6)
    pdf.set_font("Helvetica", "", 9)
    pdf.multi_cell(
        85,
        5,
        _ascii(
            f"{seller_profile.get('business_address', '')}\n"
            f"{seller_profile.get('city', '')}, {seller_profile.get('state', '')} - {seller_profile.get('pin_code', '')}\n"
            f"Phone: {seller_profile.get('mobile_number', '')}"
        ),
    )

    pdf.line(10, 106, 200, 106)

    # Payment & COD Banner
    pdf.set_xy(15, 111)
    pdf.set_font("Helvetica", "B", 11)
    pay_mode = sub_order.get("payment_mode", "cod_demo")
    pay_label = "CASH ON DELIVERY (DEMO)" if pay_mode == "cod_demo" else "PREPAID (DEMO)"
    pdf.cell(95, 7, _ascii(f"PAYMENT: {pay_label}"))
    pdf.cell(85, 7, _ascii(f"COLLECT / VALUE: ${float(sub_order.get('subtotal', 0)):.2f}"), align="R", ln=1)

    pdf.line(10, 122, 200, 122)

    # Package Items Table
    pdf.set_xy(15, 128)
    pdf.set_font("Helvetica", "B", 9.5)
    pdf.set_fill_color(242, 238, 232)
    pdf.cell(35, 8, "SKU", border=1, fill=True)
    pdf.cell(80, 8, "ITEM DESCRIPTION", border=1, fill=True)
    pdf.cell(22, 8, "SIZE", border=1, fill=True, align="C")
    pdf.cell(28, 8, "COLOR", border=1, fill=True, align="C")
    pdf.cell(15, 8, "QTY", border=1, fill=True, align="C", ln=1)

    pdf.set_font("Helvetica", "", 9)
    for it in sub_order.get("items", []):
        pdf.set_x(15)
        pdf.cell(35, 8, _ascii(it.get("sku", ""))[:18], border=1)
        pdf.cell(80, 8, _ascii(it.get("name", ""))[:42], border=1)
        pdf.cell(22, 8, _ascii(it.get("size", "")), border=1, align="C")
        pdf.cell(28, 8, _ascii(it.get("color", ""))[:14], border=1, align="C")
        pdf.cell(15, 8, str(it.get("quantity", 1)), border=1, align="C", ln=1)

    # Barcode-style visual reference strip
    pdf.set_xy(15, 238)
    pdf.set_font("Courier", "B", 11)
    code_str = f"*{tracking}*{sub_order.get('sub_order_number', '')}*"
    pdf.cell(180, 8, _ascii(code_str), align="C", ln=1)
    pdf.set_x(25)
    pdf.set_fill_color(20, 20, 20)
    # Deterministic visual barcode stripes
    x_pos = 35.0
    for idx, ch in enumerate(code_str):
        bar_w = 1.1 if (ord(ch) + idx) % 2 == 0 else 2.2
        if x_pos + bar_w < 175:
            pdf.rect(x_pos, 248, bar_w, 16, style="F")
        x_pos += bar_w + 1.4

    pdf.set_xy(15, 268)
    pdf.set_font("Helvetica", "", 8)
    pdf.cell(180, 5, _ascii(f"Generated on {datetime.now().strftime('%d %b %Y %H:%M')} | Handle with care"), align="C")

    return bytes(pdf.output())


def generate_customer_invoice_pdf(
    order: Dict[str, Any],
    sub_orders: List[Dict[str, Any]],
) -> bytes:
    """Generate a downloadable customer invoice PDF for a multi-vendor order."""
    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_fill_color(12, 12, 14)
    pdf.rect(0, 0, 210, 32, style="F")
    pdf.set_text_color(250, 248, 245)
    pdf.set_xy(15, 9)
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(110, 8, "MAISON VERA MARKETPLACE")
    pdf.set_xy(15, 19)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.cell(110, 5, "CUSTOMER ORDER INVOICE")

    pdf.set_xy(125, 10)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(70, 7, _ascii(f"Invoice: INV-{order.get('order_number', '')}"), align="R")
    pdf.set_xy(125, 19)
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(70, 5, _ascii(f"Date: {_fmt_dt(order.get('created_at'))}"), align="R")

    pdf.set_text_color(20, 20, 20)
    addr = order.get("shipping_address") or {}

    pdf.set_xy(15, 40)
    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(95, 6, "BILLED & SHIPPED TO:", ln=0)
    pdf.cell(85, 6, "ORDER SUMMARY:", ln=1)

    pdf.set_xy(15, 47)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.multi_cell(
        92,
        5,
        _ascii(
            f"{addr.get('full_name', '')}\n"
            f"{addr.get('email', '')}\n"
            f"{addr.get('address_line1', '')}\n"
            f"{addr.get('city', '')}, {addr.get('state', '')} {addr.get('postal_code', '')}\n"
            f"{addr.get('country', '')} | Ph: {addr.get('phone', '')}"
        ),
    )

    est_delivery = order.get("estimated_delivery_date")
    if not est_delivery:
        for so in sub_orders:
            if so.get("estimated_delivery_date"):
                est_delivery = so.get("estimated_delivery_date")
                break

    pdf.set_xy(110, 47)
    pdf.multi_cell(
        85,
        5,
        _ascii(
            f"Order #: {order.get('order_number', '')}\n"
            f"Order Status: {order.get('order_status', 'Pending')}\n"
            f"Payment: {order.get('payment_status', 'Cash on Delivery (Demo)')}\n"
            f"Est. Delivery: {_fmt_dt(est_delivery) if est_delivery else '5 days after seller confirmation'}"
        ),
    )

    pdf.set_xy(15, 82)
    pdf.set_font("Helvetica", "B", 9)
    pdf.set_fill_color(242, 238, 232)
    pdf.cell(62, 8, "PRODUCT", border=1, fill=True)
    pdf.cell(34, 8, "SELLER STORE", border=1, fill=True)
    pdf.cell(24, 8, "SIZE / CLR", border=1, fill=True, align="C")
    pdf.cell(14, 8, "QTY", border=1, fill=True, align="C")
    pdf.cell(22, 8, "PRICE", border=1, fill=True, align="R")
    pdf.cell(24, 8, "TOTAL", border=1, fill=True, align="R", ln=1)

    pdf.set_font("Helvetica", "", 8.5)
    for it in order.get("items", []):
        pdf.set_x(15)
        pdf.cell(62, 8, _ascii(it.get("name", ""))[:32], border=1)
        pdf.cell(34, 8, _ascii(it.get("store_name", ""))[:18], border=1)
        pdf.cell(24, 8, _ascii(f"{it.get('size', '')}/{it.get('color', '')}")[:13], border=1, align="C")
        pdf.cell(14, 8, str(it.get("quantity", 1)), border=1, align="C")
        pdf.cell(22, 8, f"${float(it.get('unit_price', 0)):.2f}", border=1, align="R")
        pdf.cell(24, 8, f"${float(it.get('line_total', 0)):.2f}", border=1, align="R", ln=1)

    # Totals
    pdf.ln(5)
    pdf.set_x(125)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.cell(40, 6, "Subtotal:", align="R")
    pdf.cell(30, 6, f"${float(order.get('subtotal', 0)):.2f}", align="R", ln=1)

    pdf.set_x(125)
    pdf.cell(40, 6, "Shipping:", align="R")
    pdf.cell(30, 6, f"${float(order.get('shipping_fee', 0)):.2f}", align="R", ln=1)

    pdf.set_x(125)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(40, 8, "Grand Total:", align="R")
    pdf.cell(30, 8, f"${float(order.get('total_amount', 0)):.2f}", align="R", ln=1)

    pdf.ln(10)
    pdf.set_x(15)
    pdf.set_font("Helvetica", "I", 8.5)
    pdf.set_text_color(100, 100, 100)
    pdf.multi_cell(
        180,
        5,
        "Thank you for shopping at Maison Vera Marketplace. Note: Orders deliver within 5 days once confirmed by the seller store. This is a demonstration marketplace invoice.",
    )

    return bytes(pdf.output())
