"""On-screen prop: a printed ZATCA-style simplified tax invoice (thermal receipt) with a working QR code.

The QR carries the ZATCA (FATOORA) phase-1 TLV payload, base64-encoded:
tag 1 seller name, 2 VAT registration number, 3 timestamp (ISO 8601), 4 invoice total incl. VAT, 5 VAT total.
Any ZATCA-compatible reader decodes it. The QR is generated with FFmpeg's ``qrencodesrc`` (libqrencode),
so no extra Python package is needed; ``decode_qr`` uses FFmpeg's ``quirc`` to check what was printed.

Clearly a sample: the seller is fictional, the VAT number is ZATCA's documented example number and the
receipt is labelled "Sample".
"""

from __future__ import annotations

import base64
import logging
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from video.animated.branding import load_weighted_font
from video.animated.typography import shape_for_pillow, text_width

logger = logging.getLogger("postroom.video.invoice")

SAMPLE_VAT_NUMBER = "300000000000003"  # ZATCA's example VAT number (15 digits, starts and ends with 3)
VAT_RATE = Decimal("0.15")
INVOICE_WORDS = re.compile(
    r"\b(invoice|invoices|invoicing|e-invoic\w*|einvoic\w*|fatoora|zatca|receipt|receipts)\b|فاتور|فواتير|الفوترة|زاتكا",
    re.IGNORECASE,
)


def mentions_invoice(text: str) -> bool:
    return bool(INVOICE_WORDS.search(text or ""))


def _money(v: Decimal) -> str:
    return f"{v.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP):,.2f}"


@dataclass(frozen=True)
class InvoiceData:
    seller_en: str = "Al Noor Trading Co."
    seller_ar: str = "شركة النور للتجارة"
    vat_number: str = SAMPLE_VAT_NUMBER
    invoice_no: str = "INV-2026-00418"
    issued: datetime = field(default_factory=lambda: datetime.now().replace(second=0, microsecond=0))
    items: tuple[tuple[str, int, Decimal], ...] = (
        ("Office chair", 1, Decimal("450.00")),
        ("Desk lamp", 2, Decimal("85.00")),
        ("Delivery", 1, Decimal("15.00")),
    )

    @property
    def subtotal(self) -> Decimal:
        return sum((Decimal(q) * p for _, q, p in self.items), Decimal("0"))

    @property
    def vat(self) -> Decimal:
        return (self.subtotal * VAT_RATE).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    @property
    def total(self) -> Decimal:
        return self.subtotal + self.vat


def zatca_tlv_base64(seller: str, vat_number: str, timestamp: str, total: str, vat_total: str) -> str:
    """ZATCA phase-1 QR payload: TLV (1-byte tag, 1-byte length, UTF-8 value) for tags 1-5, base64."""
    out = bytearray()
    for tag, value in enumerate((seller, vat_number, timestamp, total, vat_total), start=1):
        b = value.encode("utf-8")
        if len(b) > 255:
            raise ValueError(f"TLV value for tag {tag} too long")
        out += bytes((tag, len(b))) + b
    return base64.b64encode(bytes(out)).decode("ascii")


def parse_zatca_tlv(payload_b64: str) -> dict[int, str]:
    raw = base64.b64decode(payload_b64)
    out: dict[int, str] = {}
    i = 0
    while i + 2 <= len(raw):
        tag, ln = raw[i], raw[i + 1]
        out[tag] = raw[i + 2 : i + 2 + ln].decode("utf-8")
        i += 2 + ln
    return out


def invoice_qr_payload(inv: InvoiceData) -> str:
    return zatca_tlv_base64(
        inv.seller_en,
        inv.vat_number,
        inv.issued.strftime("%Y-%m-%dT%H:%M:%SZ"),
        f"{inv.total.quantize(Decimal('0.01'))}",
        f"{inv.vat.quantize(Decimal('0.01'))}",
    )


def qr_image(text: str, size: int, *, ffmpeg_exe: str = "ffmpeg") -> Image.Image:
    """Black-on-white QR code (with quiet zone) as an RGB image of ``size`` px."""
    with tempfile.TemporaryDirectory() as td:
        Path(td, "qr.txt").write_text(text, encoding="utf-8")
        out = Path(td, "qr.png")
        # Relative textfile path: a Windows drive colon would otherwise need filter-graph escaping.
        subprocess.run(
            [ffmpeg_exe, "-v", "error", "-y", "-f", "lavfi", "-i",
             f"qrencodesrc=textfile=qr.txt:level=M:expansion=none:q={size}:Q={size}",
             "-frames:v", "1", str(out)],
            cwd=td, check=True, capture_output=True, timeout=30,
        )
        img = Image.open(out).convert("RGB")
        img.load()
    # libqrencode output has no quiet zone; scanners need a white margin (~4 modules) around the code.
    from PIL import ImageOps

    margin = max(4, int(size * 0.07))
    return ImageOps.expand(img.resize((size - 2 * margin, size - 2 * margin), Image.Resampling.NEAREST),
                           border=margin, fill="white")


def qr_matrix(text: str, *, ffmpeg_exe: str = "ffmpeg") -> "list[list[bool]]":
    """The QR's module grid (True = dark), read back from a large libqrencode render.

    The top-left finder pattern's first row is exactly 7 dark modules, which gives the module size."""
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        Path(td, "qr.txt").write_text(text, encoding="utf-8")
        out = Path(td, "qr.png")
        subprocess.run(
            [ffmpeg_exe, "-v", "error", "-y", "-f", "lavfi", "-i",
             "qrencodesrc=textfile=qr.txt:level=M:expansion=none:q=1050:Q=1050", "-frames:v", "1", str(out)],
            cwd=td, check=True, capture_output=True, timeout=30,
        )
        a = np.asarray(Image.open(out).convert("L")) < 128
    rows = np.where(a.any(axis=1))[0]
    cols = np.where(a.any(axis=0))[0]
    a = a[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    run = int(np.argmin(a[0])) if not a[0].all() else a.shape[1]
    mod = run / 7.0
    n = int(round(a.shape[1] / mod))
    centers = [int((i + 0.5) * a.shape[1] / n) for i in range(n)]
    return [[bool(a[min(a.shape[0] - 1, r), c]) for c in centers] for r in centers]


def draw_qr_crisp(matrix: "list[list[bool]]", max_size: int) -> Image.Image:
    """QR with a 4-module quiet zone, every module a whole number of pixels (sharp at any video size)."""
    n = len(matrix)
    mod = max(1, max_size // (n + 8))
    side = mod * (n + 8)
    img = Image.new("RGB", (side, side), "white")
    d = ImageDraw.Draw(img)
    for r, row in enumerate(matrix):
        for c, dark in enumerate(row):
            if dark:
                x, y = (c + 4) * mod, (r + 4) * mod
                d.rectangle((x, y, x + mod - 1, y + mod - 1), fill="black")
    return img


def decode_qr(img: Image.Image, *, ffmpeg_exe: str = "ffmpeg") -> list[str]:
    """Payloads of the QR codes found in an image (FFmpeg quirc filter)."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td, "in.png")
        img.convert("RGB").save(p)
        r = subprocess.run(
            [ffmpeg_exe, "-v", "info", "-i", "in.png", "-vf", "format=gray,quirc,metadata=mode=print",
             "-f", "null", "-"], cwd=td, capture_output=True, timeout=30,
        )
        err = r.stderr.decode("utf-8", "replace")
        return [m.group(1).strip() for m in re.finditer(r"lavfi\.quirc\.\d+\.payload=(.*)", err)]


def render_receipt(inv: InvoiceData, width: int, *, accent: tuple[int, int, int] = (21, 154, 156)) -> Image.Image:
    """Thermal-paper simplified tax invoice, RGBA, ``width`` px wide (height follows the content).

    Drawn at 2x and downsampled so small print stays crisp."""
    S = 2
    W = width * S
    pad = int(W * 0.07)
    ink = (28, 30, 34)
    grey = (110, 114, 120)
    f_title = load_weighted_font(int(W * 0.062), weight="bold", arabic=True)
    f_ar = load_weighted_font(int(W * 0.056), weight="bold", arabic=True)
    f_body = load_weighted_font(int(W * 0.045), weight="regular", arabic=True)
    f_bold = load_weighted_font(int(W * 0.047), weight="bold", arabic=True)
    f_small = load_weighted_font(int(W * 0.038), weight="regular", arabic=True)
    f_total = load_weighted_font(int(W * 0.058), weight="bold", arabic=True)

    qr_size = int(W * 0.56)
    matrix = qr_matrix(invoice_qr_payload(inv))

    H = int(W * 2.6)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    y = pad

    def center(txt: str, font, color=ink, gap: float = 1.28) -> None:
        nonlocal y
        s = shape_for_pillow(txt)
        d.text(((W - text_width(font, s)) / 2, y), s, font=font, fill=color)
        y += int(font.size * gap)

    def row(left: str, right: str, font, color=ink, gap: float = 1.36) -> None:
        nonlocal y
        d.text((pad, y), shape_for_pillow(left), font=font, fill=color)
        r = shape_for_pillow(right)
        d.text((W - pad - text_width(font, r), y), r, font=font, fill=color)
        y += int(font.size * gap)

    def dashed() -> None:
        nonlocal y
        y += int(W * 0.012)
        x = pad
        while x < W - pad:
            d.line((x, y, min(x + W * 0.025, W - pad), y), fill=(150, 150, 150), width=S)
            x += W * 0.04
        y += int(W * 0.03)

    # Paper (drawn after measuring: first pass computes the height)
    def content() -> None:
        nonlocal y
        y = pad
        center(inv.seller_ar, f_ar)
        center(inv.seller_en, f_title, gap=1.4)
        center("فاتورة ضريبية مبسطة", f_bold, accent)
        center("Simplified Tax Invoice", f_bold, accent, gap=1.5)
        row("VAT No.", inv.vat_number, f_small, grey)
        row("Invoice", inv.invoice_no, f_small, grey)
        row("Date", inv.issued.strftime("%d %b %Y  %H:%M"), f_small, grey)
        dashed()
        for name, qty, price in inv.items:
            row(f"{qty} x {name}", _money(Decimal(qty) * price), f_body)
        dashed()
        row("Subtotal (excl. VAT)", _money(inv.subtotal), f_body)
        row("VAT 15%", _money(inv.vat), f_body)
        y += int(W * 0.01)
        row("Total (SAR)", _money(inv.total), f_total, gap=1.5)
        dashed()

    content()
    qr_y = y + int(W * 0.01)
    badge_gap = int(W * 0.13)  # free space under the QR for the on-screen "compliant" badge (never over the code)
    y = qr_y + qr_size + badge_gap
    center("Scan to verify  •  ZATCA e-invoice", f_small, grey)
    center("SAMPLE", f_small, (170, 170, 170), gap=1.6)
    height = y + pad // 2
    # Real pass: paper first, then content on top.
    img = Image.new("RGBA", (W, height + int(W * 0.04)), (0, 0, 0, 0))
    paper = Image.new("RGBA", img.size, (0, 0, 0, 0))
    pd = ImageDraw.Draw(paper)
    zig = int(W * 0.022)
    poly = [(0, 0), (W, 0), (W, height)]
    x = W
    up = True
    while x > 0:
        x -= zig
        poly.append((max(0, x), height + (zig if up else 0)))
        up = not up
    poly.append((0, height))
    pd.polygon(poly, fill=(252, 251, 247, 255))
    img = Image.alpha_composite(img, paper)
    d = ImageDraw.Draw(img)
    content()
    y = qr_y + qr_size + badge_gap
    center("Scan to verify  •  ZATCA e-invoice", f_small, grey)
    center("SAMPLE", f_small, (170, 170, 170), gap=1.6)
    out = img.resize((width, max(1, img.height // S)), Image.Resampling.LANCZOS)
    # The QR is drawn AFTER downsampling, on whole-pixel modules, so it stays sharp and scannable.
    qr = draw_qr_crisp(matrix, qr_size // S)
    slot_x, slot_y = (W - qr_size) // 2 // S, qr_y // S
    off = (qr_size // S - qr.width) // 2
    qx, qy = slot_x + off, slot_y + off
    out.paste(qr, (qx, qy))
    out.info["qr_box"] = (qx, qy, qx + qr.width, qy + qr.height)
    out.info["badge_y"] = (qr_y + qr_size + badge_gap // 2) // S  # centre line of the free badge slot
    return out


def with_shadow(card: Image.Image, blur: int = 10, offset: int = 6) -> Image.Image:
    pad = blur * 2
    out = Image.new("RGBA", (card.width + pad * 2, card.height + pad * 2), (0, 0, 0, 0))
    sh = Image.new("RGBA", out.size, (0, 0, 0, 0))
    sh.paste((0, 0, 0, 110), (pad, pad + offset), card.getchannel("A"))
    out = Image.alpha_composite(out, sh.filter(ImageFilter.GaussianBlur(blur)))
    out.alpha_composite(card, (pad, pad))
    qb = card.info.get("qr_box")
    if qb:
        out.info["qr_box"] = (qb[0] + pad, qb[1] + pad, qb[2] + pad, qb[3] + pad)
    if "badge_y" in card.info:
        out.info["badge_y"] = card.info["badge_y"] + pad
    out.info["pad"] = pad
    return out


__all__ = [
    "InvoiceData",
    "SAMPLE_VAT_NUMBER",
    "decode_qr",
    "invoice_qr_payload",
    "mentions_invoice",
    "parse_zatca_tlv",
    "qr_image",
    "render_receipt",
    "with_shadow",
    "zatca_tlv_base64",
]
