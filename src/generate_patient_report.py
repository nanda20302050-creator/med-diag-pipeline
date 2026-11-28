"""Pure-Python clinical PDF patient risk report generator.

Produces a valid PDF 1.4 document (using built-in Helvetica / Courier Type1
fonts, zero external dependencies) containing patient biomarkers, clinical
abnormality flags, calibrated mortality risk verdict, top local risk drivers,
model provenance, and clinical disclaimer.
"""

from __future__ import annotations

from datetime import datetime


def _pdf_escape(text: str) -> str:
    """Escape characters reserved in PDF literal strings and strip non-ASCII."""

    ascii_text = text.encode("ascii", errors="replace").decode("ascii")
    return (
        ascii_text.replace("\\", "\\\\")
        .replace("(", "\\(")
        .replace(")", "\\)")
    )


def _build_pdf_from_lines(lines: list[tuple[str, int, str]]) -> bytes:
    """Assemble a single- or multi-page PDF 1.4 from styled text lines.

    Each item in ``lines`` is ``(text, font_size, font_key)`` where
    ``font_key`` is ``"F1"`` (Helvetica), ``"F2"`` (Helvetica-Bold), or
    ``"F3"`` (Courier).
    """

    page_width = 612
    page_height = 792
    margin_left = 48
    top_y = 744
    bottom_y = 52

    pages_streams: list[str] = []
    commands: list[str] = []
    y = top_y

    for text, size, font_key in lines:
        line_height = max(size + 5, 14)
        if y - line_height < bottom_y:
            pages_streams.append("\n".join(commands))
            commands = []
            y = top_y

        if text == "---":
            commands.append(
                f"0.18 0.24 0.31 RG 0.8 w {margin_left} {y + 3} m "
                f"{page_width - margin_left} {y + 3} l S"
            )
            y -= 10
            continue

        escaped = _pdf_escape(text)
        commands.append(f"BT /{font_key} {size} Tf 0.09 0.12 0.16 rg {margin_left} {y} Td ({escaped}) Tj ET")
        y -= line_height

    if commands or not pages_streams:
        pages_streams.append("\n".join(commands))

    # Build PDF object table:
    # 1: Catalog, 2: Pages, 3: F1 Helvetica, 4: F2 Helvetica-Bold, 5: F3 Courier
    # Then pairs of (Page, ContentStream) starting at obj 6.
    objects: list[bytes] = []

    page_obj_ids: list[int] = []
    next_id = 6
    page_entries: list[tuple[int, int, bytes]] = []
    for stream_text in pages_streams:
        page_id = next_id
        content_id = next_id + 1
        next_id += 2
        page_obj_ids.append(page_id)
        page_entries.append((page_id, content_id, stream_text.encode("ascii")))

    kids_ref = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    objects.append(
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_ref}] /Count {len(page_obj_ids)} >>\nendobj\n".encode("ascii")
    )
    objects.append(b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n")
    objects.append(b"4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>\nendobj\n")
    objects.append(b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n")

    for page_id, content_id, stream_bytes in page_entries:
        page_obj = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {page_width} {page_height}] "
            f"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >> >> "
            f"/Contents {content_id} 0 R >>\n"
            f"endobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream\nendobj\n"
        )
        objects.append(page_obj)
        objects.append(content_obj)

    header = b"%PDF-1.4\n"
    body = bytearray(header)
    offsets = [0]
    for obj in objects:
        offsets.append(len(body))
        body.extend(obj)

    xref_pos = len(body)
    total_objs = len(objects) + 1
    xref_lines = [f"xref\n0 {total_objs}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
    body.extend(b"".join(xref_lines))

    trailer = (
        f"trailer\n<< /Size {total_objs} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    body.extend(trailer)
    return bytes(body)


def generate_patient_pdf_bytes(
    assessment: dict,
    explanation: dict | None = None,
    biomarker_flags: dict[str, str] | None = None,
) -> bytes:
    """Render a patient clinical risk summary PDF and return raw bytes."""

    probability = float(assessment["probability"])
    pct = probability * 100.0
    if probability < 0.35:
        tier = "LOW RISK"
    elif probability <= 0.65:
        tier = "MODERATE RISK"
    else:
        tier = "HIGH RISK"

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    inputs = assessment.get("inputs", {})
    flags = biomarker_flags or {}

    lines: list[tuple[str, int, str]] = [
        ("MEDICAL CLINICAL DIAGNOSTIC PIPELINE", 15, "F2"),
        ("Heart Failure Mortality Risk Assessment Report", 11, "F1"),
        (f"Generated: {timestamp}  |  Model: {assessment.get('model', 'Pipeline')}", 9, "F3"),
        ("---", 9, "F1"),
        ("CLINICAL RISK VERDICT", 11, "F2"),
        (f"Predicted Mortality Probability (DEATH_EVENT = 1): {pct:.1f}% ({probability:.4f})", 11, "F3"),
        (f"Assigned Risk Tier: {tier}   (Thresholds: <35% Low | 35-65% Moderate | >65% High)", 10, "F2"),
        ("---", 9, "F1"),
        ("PATIENT BIOMARKERS & CLINICAL FLAGS", 11, "F2"),
    ]

    ordered_labels = [
        ("age", "Age (years)"),
        ("sex", "Biological Sex (0=F, 1=M)"),
        ("ejection_fraction", "Ejection Fraction (%)"),
        ("serum_creatinine", "Serum Creatinine (mg/dL)"),
        ("serum_sodium", "Serum Sodium (mEq/L)"),
        ("creatinine_phosphokinase", "CPK Enzyme (mcg/L)"),
        ("platelets", "Platelets (kiloplatelets/mL)"),
        ("time", "Follow-up Period (days)"),
        ("anaemia", "Anaemia (0/1)"),
        ("diabetes", "Diabetes (0/1)"),
        ("high_blood_pressure", "High Blood Pressure (0/1)"),
        ("smoking", "Smoking (0/1)"),
    ]

    for key, label in ordered_labels:
        val = inputs.get(key, "N/A")
        flag = flags.get(key, "")
        flag_str = f"  [{flag}]" if flag else ""
        lines.append((f"{label:<34} : {str(val):<12}{flag_str}", 9, "F3"))

    if explanation and explanation.get("contributions"):
        lines.append(("---", 9, "F1"))
        lines.append(
            (f"TOP LOCAL RISK DRIVERS ({explanation.get('method', 'Attribution')})", 11, "F2")
        )
        lines.append((f"Cohort baseline probability: {explanation['base_value'] * 100:.1f}%", 9, "F3"))
        for item in explanation["contributions"][:8]:
            contrib_pct = item["contribution"] * 100.0
            sign = "+" if contrib_pct >= 0 else ""
            direction = "increases risk" if contrib_pct > 0 else "reduces risk"
            lines.append(
                (
                    f"{item['feature']:<28} val={item['raw_value']:<10.2g} "
                    f"impact={sign}{contrib_pct:.2f}% ({direction})",
                    9,
                    "F3",
                )
            )

    lines.extend(
        [
            ("---", 9, "F1"),
            ("CLINICAL DISCLAIMER", 10, "F2"),
            (
                "Decision-support prototype trained on the 299-record UCI heart failure cohort.",
                8,
                "F1",
            ),
            (
                "Outputs are probabilistic and must not replace clinical judgement or diagnosis.",
                8,
                "F1",
            ),
        ]
    )

    return _build_pdf_from_lines(lines)
