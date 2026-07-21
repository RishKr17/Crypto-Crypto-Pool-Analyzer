"""Build dashboard/index.html by inlining data/processed/dashboard_data.json
into dashboard/template.html."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
template = (ROOT / "dashboard" / "template.html").read_text()
data_json = (ROOT / "data" / "processed" / "dashboard_data.json").read_text()

out = template.replace("__DATA_JSON__", data_json)
(ROOT / "dashboard" / "index.html").write_text(out)
print(f"Wrote {ROOT / 'dashboard' / 'index.html'} ({len(out):,} bytes)")
