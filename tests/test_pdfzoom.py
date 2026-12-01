import pytest
import web.pdfzoom as mod

CASES = [
    ("pdz_zoom_anchor", (1,)),
    ("pdz_render_priority", (1,)),
    ("pdz_layer_matrix", (1,)),
    ("pdz_hit_transform", (1,)),
    ("pdz_progress_merge", (1,)),
    ("pdz_page_relayout", (1,)),
    ("load_pdfzoom", (1,)),
    ("build_pdfzoom", (1,)),
    ("render_pdfzoom", (1,)),
    ("validate_pdfzoom", (1,)),
    ("metrics_pdfzoom", (1,)),
    ("audit_pdfzoom", (1,)),
    ("fallback_pdfzoom", (1,)),
    ("determinism_pdfzoom", (1,)),
    ("replay_pdfzoom", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
