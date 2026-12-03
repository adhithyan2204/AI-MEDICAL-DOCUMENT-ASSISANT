"""Conservative rule-based extraction of lab values and reference ranges."""
import re

# Supports examples such as: Hemoglobin 10.2 g/dL 12-16
# and Hemoglobin: 10.2 g/dL (12-16)
NUMBER = r"\d+(?:\.\d+)?"
PATTERN = re.compile(
    rf"^\s*(?P<name>[A-Za-z][A-Za-z0-9 \-/(),%]*?)\s*[:\-]?\s+"
    rf"(?P<value>{NUMBER})\s*(?P<unit>[A-Za-zµμ%/\.^0-9]*)\s*"
    rf"\(?\s*(?P<low>{NUMBER})\s*(?:-|–|—|to)\s*(?P<high>{NUMBER})\s*\)?\s*$",
    re.IGNORECASE | re.MULTILINE
)

def parse_labs(text):
    results = []
    for match in PATTERN.finditer(text or ""):
        value = float(match.group("value"))
        low = float(match.group("low"))
        high = float(match.group("high"))
        if low >= high:
            continue
        status = "LOW" if value < low else "HIGH" if value > high else "NORMAL"
        results.append({
            "test": match.group("name").strip(),
            "value": value,
            "unit": match.group("unit").strip(),
            "range": f"{low:g}-{high:g}",
            "status": status,
        })
    return results

def labs_to_text(labs):
    return "\n".join(
        f"- {lab['test']}: {lab['value']:g} {lab['unit']} "
        f"(reference range {lab['range']}) -> {lab['status']}"
        for lab in labs
    )
