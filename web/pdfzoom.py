"""PDF 阅读器的缩放、布局与渲染协调原语。

六个领域函数分别对应用户报告的问题：

* :func:`pdz_zoom_anchor`   —— 捏合缩放时按锚点比例保持滚动位置；
* :func:`pdz_render_priority` —— 按可视优先级调度页面渲染；
* :func:`pdz_layer_matrix`  —— 文本层与画布层共享同一个变换矩阵；
* :func:`pdz_hit_transform` —— 搜索命中/鼠标坐标经过页面变换映射；
* :func:`pdz_progress_merge` —— 多标签页阅读进度按时间戳合并；
* :func:`pdz_page_relayout` —— 页面尺寸/旋转变化后重排并保持阅读锚点。

其余 ``*_pdfzoom`` 函数组成一条可复现的处理流水线：
``load -> build -> render -> validate -> metrics -> audit -> fallback ->
determinism -> replay``。所有入口都接受缺省参数，便于在数据不完整时安全降级。
"""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone

DEFAULT_PAGE_WIDTH = 612.0
DEFAULT_PAGE_HEIGHT = 792.0
DEFAULT_VIEWPORT_WIDTH = 800.0
DEFAULT_VIEWPORT_HEIGHT = 1000.0
DEFAULT_GAP = 12.0
DEFAULT_SCALE = 1.0
MIN_SCALE = 0.05
MAX_SCALE = 12.0
MAX_PAGES = 10000
_EPSILON = 1e-9


# ---------------------------------------------------------------------------
# 通用小工具
# ---------------------------------------------------------------------------


def _num(value, default):
    """把任意输入宽松地转换成有限 float；失败时返回 *default*。"""
    missing = None if default is None else float(default)
    if value is None:
        return missing
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    try:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return missing
        number = float(value)
    except (TypeError, ValueError):
        return missing
    if not math.isfinite(number):
        return missing
    return number


def _finite(value, default=0.0):
    return _num(value, default)


def _first(mapping, keys, default):
    """返回 *mapping* 中第一个存在且非 None 的键对应的值。"""
    if not isinstance(mapping, dict):
        return default
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _clamp(value, low, high):
    return max(low, min(high, value))


def _sequence(value, minimum=2):
    if isinstance(value, (list, tuple)) and len(value) >= minimum:
        return value
    return None


def _canonical(value):
    """稳定序列化，用于确定性比较与哈希。"""
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    except (TypeError, ValueError):
        return repr(value)


def _digest(value, length=12):
    return hashlib.sha1(_canonical(value).encode("utf-8")).hexdigest()[:length]


# ---------------------------------------------------------------------------
# 仿射矩阵 (a, b, c, d, e, f)
#   x' = a*x + c*y + e
#   y' = b*x + d*y + f
# ---------------------------------------------------------------------------


def _identity_matrix():
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _matrix_tuple(value):
    if isinstance(value, (list, tuple)) and len(value) >= 6:
        return tuple(_finite(item) for item in value[:6])
    return None


def _matrix_from_spec(spec):
    """把数字、六元组或描述字典统一转换为仿射矩阵。"""
    if spec is None:
        return _identity_matrix()

    if isinstance(spec, (list, tuple)):
        return _matrix_tuple(spec) or _identity_matrix()

    if isinstance(spec, (int, float, bool)) and not isinstance(spec, bool):
        scale = _finite(spec, DEFAULT_SCALE) or DEFAULT_SCALE
        return (scale, 0.0, 0.0, scale, 0.0, 0.0)

    if not isinstance(spec, dict):
        return _identity_matrix()

    for key in (
        "matrix",
        "transform",
        "page_matrix",
        "canvas_matrix",
        "text_matrix",
        "base_matrix",
    ):
        candidate = _matrix_tuple(spec.get(key))
        if candidate is not None:
            return candidate

    scale = _finite(_first(spec, ("scale", "zoom"), DEFAULT_SCALE), DEFAULT_SCALE)
    scale_x = _finite(_first(spec, ("scale_x", "sx"), scale), scale)
    scale_y = _finite(_first(spec, ("scale_y", "sy"), scale), scale)
    if abs(scale_x) < _EPSILON:
        scale_x = DEFAULT_SCALE
    if abs(scale_y) < _EPSILON:
        scale_y = DEFAULT_SCALE

    rotation = math.radians(
        _finite(_first(spec, ("rotation", "rotate", "angle"), 0.0), 0.0)
    )
    translate_x = _finite(
        _first(spec, ("tx", "translate_x", "offset_x", "left"), 0.0), 0.0
    )
    translate_y = _finite(
        _first(spec, ("ty", "translate_y", "offset_y", "top"), 0.0), 0.0
    )

    # 页面旋转时，把浮动原点补偿到旋转后页面的左上角，避免坐标落到负半轴。
    page_width = _first(spec, ("page_width", "page_w"), None)
    page_height = _first(spec, ("page_height", "page_h"), None)
    if page_width is not None and page_height is not None:
        page_width = _finite(page_width, 0.0)
        page_height = _finite(page_height, 0.0)
        degrees = round(math.degrees(rotation) / 90.0) * 90 % 360
        if degrees == 90:
            translate_x += page_height
        elif degrees == 180:
            translate_x += page_width
            translate_y += page_height
        elif degrees == 270:
            translate_y += page_width

    cos_r = math.cos(rotation)
    sin_r = math.sin(rotation)
    return (
        scale_x * cos_r,
        scale_x * sin_r,
        -scale_y * sin_r,
        scale_y * cos_r,
        translate_x,
        translate_y,
    )


def _apply_matrix(matrix, x, y):
    a, b, c, d, e, f = matrix
    return (a * x + c * y + e, b * x + d * y + f)


def _invert_matrix(matrix):
    a, b, c, d, e, f = matrix
    determinant = a * d - b * c
    if abs(determinant) < _EPSILON:
        return _identity_matrix()
    return (
        d / determinant,
        -b / determinant,
        -c / determinant,
        a / determinant,
        (c * f - d * e) / determinant,
        (b * e - a * f) / determinant,
    )


def _matrix_scale(matrix):
    a, b, c, d, _e, _f = matrix
    determinant = abs(a * d - b * c)
    if determinant < _EPSILON:
        return DEFAULT_SCALE
    return math.sqrt(determinant)


def _rotation_degrees(matrix):
    a, b, _c, _d, _e, _f = matrix
    angle = math.degrees(math.atan2(b, a)) % 360.0
    return round(angle, 10)


def _matrices_close(left, right, tolerance=1e-6):
    return all(abs(l - r) <= tolerance for l, r in zip(left, right))


# ---------------------------------------------------------------------------
# 1. 缩放锚点
# ---------------------------------------------------------------------------


def pdz_zoom_anchor(state=1, *args, **kwargs):
    """在缩放前后保持视图锚点下的内容位置不变。

    输入既可以是描述字典（``scale`` / ``new_scale`` / ``scroll_x`` /
    ``scroll_y`` / ``anchor_x`` / ``anchor_y``），也可以是位置参数
    ``(state, new_scale, anchor_x, anchor_y)``。

    ``scroll_x`` / ``scroll_y`` 返回纯数学结果；当提供了内容或视口尺寸时，
    ``applied_scroll_x`` / ``applied_scroll_y`` 再按文档边界裁剪。
    """
    spec = state if isinstance(state, dict) else {}
    options = kwargs

    old_scale = _finite(
        _first(spec, ("old_scale", "from_scale", "scale", "zoom", "current_scale"), None),
        None,
    )
    if old_scale is None:
        old_scale = _num(state, DEFAULT_SCALE) if not isinstance(state, dict) else DEFAULT_SCALE
    if abs(old_scale) < _EPSILON:
        old_scale = DEFAULT_SCALE

    new_scale = _first(spec, ("new_scale", "to_scale", "target_scale"), None)
    if new_scale is None and args:
        new_scale = args[0]
    if new_scale is None:
        new_scale = options.get("new_scale")
    new_scale = _finite(new_scale, old_scale)
    if abs(new_scale) < _EPSILON:
        new_scale = DEFAULT_SCALE

    anchor = _sequence(_first(spec, ("anchor", "anchor_point"), None))
    if anchor:
        anchor_x = _finite(anchor[0], 0.0)
        anchor_y = _finite(anchor[1], 0.0)
    else:
        anchor_x = _finite(
            _first(spec, ("anchor_x", "pivot_x", "focus_x"), 0.0), 0.0
        )
        anchor_y = _finite(
            _first(spec, ("anchor_y", "pivot_y", "focus_y"), 0.0), 0.0
        )
    if len(args) >= 3:
        anchor_x = _finite(args[1], anchor_x)
        anchor_y = _finite(args[2], anchor_y)

    scroll = _sequence(_first(spec, ("scroll", "scroll_offset"), None))
    if scroll:
        scroll_x = _finite(scroll[0], 0.0)
        scroll_y = _finite(scroll[1], 0.0)
    else:
        scroll_x = _finite(_first(spec, ("scroll_x", "offset_x", "left"), 0.0), 0.0)
        scroll_y = _finite(_first(spec, ("scroll_y", "offset_y", "top"), 0.0), 0.0)

    # 锚点下的内容坐标在缩放前后必须一致。
    content_x = (scroll_x + anchor_x) / old_scale
    content_y = (scroll_y + anchor_y) / old_scale
    raw_scroll_x = content_x * new_scale - anchor_x
    raw_scroll_y = content_y * new_scale - anchor_y

    viewport_width = _finite(
        _first(spec, ("viewport_width", "width"), 0.0), 0.0
    )
    viewport_height = _finite(
        _first(spec, ("viewport_height", "height"), 0.0), 0.0
    )
    content_width = _finite(_first(spec, ("content_width", "doc_width"), 0.0), 0.0)
    content_height = _finite(_first(spec, ("content_height", "doc_height"), 0.0), 0.0)

    if content_width <= 0 and viewport_width > 0:
        content_width = viewport_width / old_scale
    if content_height <= 0 and viewport_height > 0:
        content_height = viewport_height / old_scale

    applied_scroll_x = raw_scroll_x
    applied_scroll_y = raw_scroll_y
    if content_width > 0 and viewport_width > 0:
        applied_scroll_x = _clamp(
            raw_scroll_x, 0.0, max(0.0, content_width * new_scale - viewport_width)
        )
    else:
        applied_scroll_x = max(0.0, raw_scroll_x)
    if content_height > 0 and viewport_height > 0:
        applied_scroll_y = _clamp(
            raw_scroll_y, 0.0, max(0.0, content_height * new_scale - viewport_height)
        )
    else:
        applied_scroll_y = max(0.0, raw_scroll_y)

    anchor_ratio_x = anchor_x / viewport_width if viewport_width > 0 else 0.0
    anchor_ratio_y = anchor_y / viewport_height if viewport_height > 0 else 0.0
    content_ratio_x = content_x / content_width if content_width > 0 else 0.0
    content_ratio_y = content_y / content_height if content_height > 0 else 0.0

    return {
        "old_scale": old_scale,
        "scale": new_scale,
        "new_scale": new_scale,
        "zoom_ratio": new_scale / old_scale,
        "anchor_x": anchor_x,
        "anchor_y": anchor_y,
        "scroll_x": raw_scroll_x,
        "scroll_y": raw_scroll_y,
        "applied_scroll_x": applied_scroll_x,
        "applied_scroll_y": applied_scroll_y,
        "content_x": content_x,
        "content_y": content_y,
        "anchor_ratio_x": anchor_ratio_x,
        "anchor_ratio_y": anchor_ratio_y,
        "content_ratio_x": content_ratio_x,
        "content_ratio_y": content_ratio_y,
        "clamped": (
            abs(applied_scroll_x - raw_scroll_x) > _EPSILON
            or abs(applied_scroll_y - raw_scroll_y) > _EPSILON
        ),
        "preserved": True,
    }


# ---------------------------------------------------------------------------
# 2. 渲染优先级
# ---------------------------------------------------------------------------


def _page_count(value):
    count = int(round(_num(value, 1)))
    return int(_clamp(count, 1, MAX_PAGES))


def _page_record(item, index):
    if isinstance(item, dict):
        record = dict(item)
        record["index"] = int(
            _num(_first(record, ("index", "page", "page_index"), index), index)
        )
        record["width"] = max(
            1.0,
            _finite(
                _first(record, ("width", "w", "page_width"), DEFAULT_PAGE_WIDTH),
                DEFAULT_PAGE_WIDTH,
            ),
        )
        record["height"] = max(
            1.0,
            _finite(
                _first(record, ("height", "h", "page_height"), DEFAULT_PAGE_HEIGHT),
                DEFAULT_PAGE_HEIGHT,
            ),
        )
        record["rotation"] = int(
            _num(_first(record, ("rotation", "rotate"), 0), 0)
        ) % 360
        return record

    if isinstance(item, (list, tuple)) and len(item) >= 2:
        width = max(1.0, _finite(item[0], DEFAULT_PAGE_WIDTH))
        height = max(1.0, _finite(item[1], DEFAULT_PAGE_HEIGHT))
        rotation = int(_num(item[2], 0)) % 360 if len(item) >= 3 else 0
        return {
            "index": index,
            "width": width,
            "height": height,
            "rotation": rotation,
        }

    return {
        "index": index,
        "width": DEFAULT_PAGE_WIDTH,
        "height": DEFAULT_PAGE_HEIGHT,
        "rotation": 0,
    }


def _page_records(pages):
    if isinstance(pages, dict):
        pages = _first(pages, ("pages", "page_sizes", "page_list"), pages)

    if isinstance(pages, (int, float)) and not isinstance(pages, bool):
        return [
            _page_record(None, index) for index in range(_page_count(pages))
        ]

    if isinstance(pages, (list, tuple)):
        if not pages:
            return [_page_record(None, 0)]
        return [_page_record(item, index) for index, item in enumerate(pages)]

    if isinstance(pages, dict):
        return [_page_record(pages, 0)]

    return [_page_record(None, 0)]


def _page_rect(page):
    rect = page.get("rect")
    if isinstance(rect, dict):
        return rect
    if "y" in page or "offset_y" in page:
        return {
            "x": _finite(_first(page, ("x", "offset_x"), 0.0), 0.0),
            "y": _finite(_first(page, ("y", "offset_y"), 0.0), 0.0),
            "width": _finite(
                _first(page, ("display_width", "width"), DEFAULT_PAGE_WIDTH),
                DEFAULT_PAGE_WIDTH,
            ),
            "height": _finite(
                _first(page, ("display_height", "height"), DEFAULT_PAGE_HEIGHT),
                DEFAULT_PAGE_HEIGHT,
            ),
        }
    return None


def pdz_render_priority(pages=1, viewport=None, *args, **kwargs):
    """按“视口可见 -> 距离当前页近 -> 阅读方向”的顺序返回渲染队列。

    *pages* 可以是页数、页面记录列表，或带有 ``pages`` / ``viewport`` 的模型。
    *viewport* 支持 ``current_page`` / ``page``、``scroll_y``、``height`` 以及
    显式的 ``visible_pages``。
    """
    model_viewport = None
    if isinstance(pages, dict) and "pages" in pages:
        model_viewport = pages.get("viewport")
        pages = pages.get("pages")
    if viewport is None:
        viewport = model_viewport if model_viewport is not None else kwargs.get("viewport")

    records = _page_records(pages)
    view = viewport if isinstance(viewport, dict) else {}

    current_page = int(
        _num(_first(view, ("current_page", "page", "current"), 0), 0)
    )
    indices = [record["index"] for record in records]
    if indices:
        current_page = int(_clamp(current_page, min(indices), max(indices)))

    explicit_visible = _first(view, ("visible_pages", "visible"), None)
    if isinstance(explicit_visible, (list, tuple, set)):
        visible_set = {int(_num(item, -1)) for item in explicit_visible}
    else:
        visible_set = set()

    scroll_y = _finite(_first(view, ("scroll_y", "offset_y", "top"), 0.0), 0.0)
    viewport_height = _finite(
        _first(view, ("viewport_height", "height"), DEFAULT_VIEWPORT_HEIGHT),
        DEFAULT_VIEWPORT_HEIGHT,
    )
    viewport_height = max(1.0, viewport_height)
    view_bottom = scroll_y + viewport_height

    entries = []
    for record in records:
        index = record["index"]
        rect = _page_rect(record)
        ratio = 0.0
        visible = index in visible_set
        distance = abs(index - current_page)

        if rect is not None:
            page_top = _finite(rect.get("y"), 0.0)
            page_height = max(1.0, _finite(rect.get("height"), 1.0))
            page_bottom = page_top + page_height
            overlap = max(0.0, min(page_bottom, view_bottom) - max(page_top, scroll_y))
            ratio = _clamp(overlap / page_height, 0.0, 1.0)
            if overlap > 0:
                visible = True
            if ratio > 0:
                distance = 0
            else:
                if page_bottom <= scroll_y:
                    distance = scroll_y - page_bottom
                else:
                    distance = page_top - view_bottom
                distance = max(0.0, distance)
        elif index == current_page:
            visible = True
            ratio = 1.0

        if "visible" in record and isinstance(record["visible"], bool):
            visible = record["visible"] or visible
        if "intersection" in record or "visible_ratio" in record:
            ratio = max(
                ratio,
                _clamp(
                    _finite(
                        _first(record, ("intersection", "visible_ratio", "ratio"), 0.0),
                        0.0,
                    ),
                    0.0,
                    1.0,
                ),
            )
        if "distance" in record:
            distance = max(0.0, _finite(record["distance"], distance))

        entries.append(
            {
                "index": index,
                "visible": bool(visible),
                "visible_ratio": round(ratio, 10),
                "distance": round(float(distance), 10),
                "score": round(
                    (1_000_000.0 + ratio * 10_000.0 - distance)
                    if visible
                    else -distance,
                    10,
                ),
                "rect": rect,
            }
        )

    entries.sort(
        key=lambda entry: (
            0 if entry["visible"] else 1,
            -entry["visible_ratio"],
            entry["distance"],
            0 if entry["index"] >= current_page else 1,
            entry["index"],
        )
    )

    order = [entry["index"] for entry in entries]
    visible_pages = [entry["index"] for entry in entries if entry["visible"]]

    return {
        "order": order,
        "sequence": list(order),
        "pages": entries,
        "current_page": current_page,
        "visible_pages": visible_pages,
        "prefetch_pages": [
            entry["index"] for entry in entries if not entry["visible"]
        ],
        "scheduled": len(order),
    }


# ---------------------------------------------------------------------------
# 3. 图层矩阵
# ---------------------------------------------------------------------------


def pdz_layer_matrix(matrix=1, *args, **kwargs):
    """为文本层与画布层生成完全相同的仿射矩阵。

    若调用方传入已经不同步的 ``text_matrix`` / ``canvas_matrix``，以画布层
    为视觉基准统一，并在 ``corrections`` 里记录被纠正的图层，避免选中文字时
    高亮错位。
    """
    spec = matrix
    text_spec = None
    canvas_spec = None

    if isinstance(spec, dict):
        text_spec = _first(
            spec, ("text_matrix", "text_transform", "text"), None
        )
        canvas_spec = _first(
            spec, ("canvas_matrix", "canvas_transform", "canvas"), None
        )
    elif args:
        # pdz_layer_matrix(canvas, text) 或 (matrix, text)
        text_spec = args[0]

    if canvas_spec is not None:
        canonical_spec = canvas_spec
    elif text_spec is not None:
        canonical_spec = text_spec
    elif isinstance(spec, dict):
        canonical_spec = spec
    else:
        canonical_spec = spec

    canonical = _matrix_from_spec(canonical_spec)
    previous_text = _matrix_from_spec(text_spec) if text_spec is not None else canonical
    previous_canvas = (
        _matrix_from_spec(canvas_spec) if canvas_spec is not None else canonical
    )
    corrections = []

    if text_spec is not None and not _matrices_close(previous_text, canonical):
        corrections.append(
            {
                "layer": "text",
                "from": list(previous_text),
                "to": list(canonical),
            }
        )
    if canvas_spec is not None and not _matrices_close(previous_canvas, canonical):
        corrections.append(
            {
                "layer": "canvas",
                "from": list(previous_canvas),
                "to": list(canonical),
            }
        )

    return {
        "matrix": list(canonical),
        "text_matrix": list(canonical),
        "canvas_matrix": list(canonical),
        "inverse": list(_invert_matrix(canonical)),
        "scale": _matrix_scale(canonical),
        "rotation_degrees": _rotation_degrees(canonical),
        "synchronized": True,
        "corrections": corrections,
    }


# ---------------------------------------------------------------------------
# 4. 命中坐标变换
# ---------------------------------------------------------------------------


def pdz_hit_transform(hit=1, transform=None, *args, **kwargs):
    """把命中框（搜索命中或指针位置）映射进/出页面坐标系。

    返回两组坐标：

    * ``page_point`` / ``page_rect``：视口坐标经页面矩阵逆变换后的页面坐标；
    * ``viewport_point`` / ``viewport_rect``：页面坐标经页面矩阵正变换后的
      显示坐标（旋转后仍落在正确位置，而不是空白处）。
    """
    spec = transform
    if spec is None and isinstance(hit, dict):
        spec = _first(
            hit,
            ("transform", "matrix", "page_matrix", "canvas_matrix", "text_matrix"),
            None,
        )
    layer = pdz_layer_matrix(spec if spec is not None else 1)
    matrix = tuple(layer["matrix"])
    inverse = tuple(layer["inverse"])

    width = 0.0
    height = 0.0
    if isinstance(hit, dict):
        x = _finite(_first(hit, ("x", "client_x", "page_x", "left"), 0.0), 0.0)
        y = _finite(_first(hit, ("y", "client_y", "page_y", "top"), 0.0), 0.0)
        width = max(
            0.0, _finite(_first(hit, ("width", "w", "rect_width"), 0.0), 0.0)
        )
        height = max(
            0.0, _finite(_first(hit, ("height", "h", "rect_height"), 0.0), 0.0)
        )
    elif isinstance(hit, (list, tuple)) and len(hit) >= 2:
        x = _finite(hit[0], 0.0)
        y = _finite(hit[1], 0.0)
        if len(hit) >= 4:
            width = max(0.0, _finite(hit[2], 0.0))
            height = max(0.0, _finite(hit[3], 0.0))
    else:
        x = _finite(hit, 0.0)
        y = 0.0

    page_x, page_y = _apply_matrix(inverse, x, y)
    viewport_x, viewport_y = _apply_matrix(matrix, x, y)

    scale = _matrix_scale(matrix)
    page_width = width / scale if scale else width
    page_height = height / scale if scale else height
    a, b, c, d, _e, _f = matrix
    viewport_width = abs(a) * page_width + abs(c) * page_height
    viewport_height = abs(b) * page_width + abs(d) * page_height

    return {
        "input": {"x": x, "y": y, "width": width, "height": height},
        "page_point": {"x": page_x, "y": page_y},
        "page_rect": {
            "x": page_x,
            "y": page_y,
            "width": page_width,
            "height": page_height,
        },
        "viewport_point": {"x": viewport_x, "y": viewport_y},
        "viewport_rect": {
            "x": viewport_x,
            "y": viewport_y,
            "width": viewport_width,
            "height": viewport_height,
        },
        "matrix": list(matrix),
        "inverse": list(inverse),
        "scale": scale,
        "rotation_degrees": _rotation_degrees(matrix),
        "transformed": True,
    }


# ---------------------------------------------------------------------------
# 5. 阅读进度合并
# ---------------------------------------------------------------------------


_TIMESTAMP_KEYS = (
    "timestamp",
    "updated_at",
    "updatedAt",
    "ts",
    "time",
    "at",
    "last_active",
)


def _parse_timestamp(value):
    if value is None:
        return 0.0
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else 0.0
    if isinstance(value, datetime):
        moment = value
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0.0
        try:
            number = float(text)
            if math.isfinite(number):
                return number
        except ValueError:
            pass
        normalized = text.replace("Z", "+00:00")
        try:
            moment = datetime.fromisoformat(normalized)
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            return moment.timestamp()
        except ValueError:
            return 0.0
    return 0.0


def _progress_record(value, default_source="local"):
    if isinstance(value, dict):
        page = int(
            _num(
                _first(
                    value,
                    ("page", "page_index", "current_page", "page_number"),
                    0,
                ),
                0,
            )
        )
        scroll_value = _first(
            value, ("scroll_y", "scroll", "offset_y", "offset", "top"), 0.0
        )
        if isinstance(scroll_value, (list, tuple)) and len(scroll_value) >= 2:
            scroll_value = scroll_value[1]
        scroll = _finite(scroll_value, 0.0)
        zoom = _finite(_first(value, ("zoom", "scale"), 1.0), 1.0)
        source = _first(value, ("source", "session", "tab", "client"), default_source)
        timestamp = 0.0
        for key in _TIMESTAMP_KEYS:
            if key in value and value[key] is not None:
                timestamp = _parse_timestamp(value[key])
                break
        record = dict(value)
        record.update(
            {
                "page": page,
                "scroll": scroll,
                "zoom": zoom,
                "source": str(source),
                "timestamp": timestamp,
            }
        )
        return record

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {
            "page": int(round(_num(value, 0))),
            "scroll": 0.0,
            "zoom": 1.0,
            "source": default_source,
            "timestamp": 0.0,
        }

    return {
        "page": 0,
        "scroll": 0.0,
        "zoom": 1.0,
        "source": default_source,
        "timestamp": 0.0,
    }


def _progress_rank(record):
    source = str(record.get("source", ""))
    # 时间戳相同时，当前标签页(local)优先，其余按来源稳定排序。
    local_rank = 1 if source.lower() in {"local", "current", "active"} else 0
    return (
        _finite(record.get("timestamp"), 0.0),
        local_rank,
        _canonical(record),
    )


def pdz_progress_merge(local=1, remote=None, *args, **kwargs):
    """按时间戳合并多个标签页的阅读进度，最后离开的标签页获胜。

    时间戳一致时使用来源（local 优先）与稳定序列化结果作为确定性仲裁。
    """
    records = []
    if isinstance(local, (list, tuple)):
        records.extend(local)
        if remote is not None:
            records.append(remote)
    else:
        records.append(local)
        if remote is not None:
            records.append(remote)
    records.extend(args)

    normalized = [
        _progress_record(record, default_source="local" if index == 0 else "remote")
        for index, record in enumerate(records)
    ]
    if not normalized:
        normalized = [_progress_record(None)]

    chosen = max(normalized, key=_progress_rank)
    timestamps = {record["timestamp"] for record in normalized}
    pages = {(record["page"], round(record["scroll"], 6)) for record in normalized}

    merged = dict(chosen)
    merged.update(
        {
            "page": chosen["page"],
            "scroll": chosen["scroll"],
            "zoom": chosen["zoom"],
            "timestamp": chosen["timestamp"],
            "source": chosen["source"],
            "merged": True,
            "records": len(normalized),
            "conflict": len(pages) > 1 or len(timestamps) > 1,
            "history": [
                {
                    "page": record["page"],
                    "scroll": record["scroll"],
                    "zoom": record["zoom"],
                    "timestamp": record["timestamp"],
                    "source": record["source"],
                }
                for record in normalized
            ],
            "winner": _canonical(
                {
                    "page": chosen["page"],
                    "scroll": chosen["scroll"],
                    "zoom": chosen["zoom"],
                    "source": chosen["source"],
                }
            ),
        }
    )
    return merged


# ---------------------------------------------------------------------------
# 6. 页面重排
# ---------------------------------------------------------------------------


def _viewport_spec(value):
    if isinstance(value, dict):
        width = max(
            1.0,
            _finite(
                _first(value, ("width", "viewport_width"), DEFAULT_VIEWPORT_WIDTH),
                DEFAULT_VIEWPORT_WIDTH,
            ),
        )
        height = max(
            1.0,
            _finite(
                _first(value, ("height", "viewport_height"), DEFAULT_VIEWPORT_HEIGHT),
                DEFAULT_VIEWPORT_HEIGHT,
            ),
        )
        view = dict(value)
        view["width"] = width
        view["height"] = height
        return view
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return {"width": float(value), "height": DEFAULT_VIEWPORT_HEIGHT}
    return {"width": DEFAULT_VIEWPORT_WIDTH, "height": DEFAULT_VIEWPORT_HEIGHT}


def pdz_page_relayout(pages=1, viewport=None, *args, **kwargs):
    """页面尺寸、旋转或视口变化后重新计算页面矩形与滚动偏移。

    支持通过 ``anchor_page`` + ``anchor_ratio``（或 ``scroll_y``）保持缩放前
    正在阅读的位置。
    """
    layout_options = kwargs
    if isinstance(pages, dict) and "pages" in pages:
        source = pages
        pages = source.get("pages")
        if viewport is None:
            viewport = source.get("viewport")
        merged_options = dict(source)
        merged_options.update(kwargs)
        layout_options = merged_options

    records = _page_records(pages)
    view = _viewport_spec(viewport if viewport is not None else layout_options)

    gap = max(0.0, _finite(_first(layout_options, ("gap", "spacing"), DEFAULT_GAP), DEFAULT_GAP))
    margin = max(
        0.0, _finite(_first(layout_options, ("margin", "padding"), 0.0), 0.0)
    )

    explicit_scale = _first(
        layout_options, ("scale", "zoom"), None
    )
    if explicit_scale is None and isinstance(viewport, dict):
        explicit_scale = _first(
            viewport, ("scale", "zoom"), None
        )
    if explicit_scale is not None:
        scale = _clamp(_finite(explicit_scale, DEFAULT_SCALE), MIN_SCALE, MAX_SCALE)
    else:
        widest = max(record["width"] for record in records)
        usable = max(1.0, view["width"] - margin * 2.0)
        scale = _clamp(usable / widest, MIN_SCALE, MAX_SCALE)

    page_rects = []
    offsets = []
    cursor = margin
    for record in records:
        width = record["width"]
        height = record["height"]
        if record["rotation"] % 180 == 90:
            width, height = height, width
        display_width = width * scale
        display_height = height * scale
        x = margin + max(0.0, (view["width"] - margin * 2.0 - display_width) / 2.0)
        page_rects.append(
            {
                "index": record["index"],
                "page": record["index"],
                "x": x,
                "y": cursor,
                "width": display_width,
                "height": display_height,
                "scale": scale,
                "rotation": record["rotation"],
                "offset": cursor,
            }
        )
        offsets.append(cursor)
        cursor += display_height + gap

    total_height = max(
        0.0, (page_rects[-1]["y"] + page_rects[-1]["height"] + margin)
        if page_rects
        else 0.0
    )

    anchor_page = _first(layout_options, ("anchor_page", "current_page", "page"), None)
    if anchor_page is None and isinstance(viewport, dict):
        anchor_page = _first(viewport, ("anchor_page", "current_page", "page"), None)
    scroll_y = _finite(
        _first(layout_options, ("scroll_y", "offset_y", "top"), None),
        None,
    )
    if scroll_y is None and isinstance(viewport, dict):
        scroll_y = _finite(
            _first(viewport, ("scroll_y", "offset_y", "top"), None), None
        )

    if anchor_page is not None:
        anchor_index = int(_num(anchor_page, 0))
        anchor_ratio = _clamp(
            _finite(
                _first(layout_options, ("anchor_ratio", "ratio"), 0.0), 0.0
            ),
            0.0,
            1.0,
        )
        anchor_viewport_y = _finite(
            _first(
                layout_options, ("anchor_viewport_y", "anchor_y"), 0.0
            ),
            0.0,
        )
        matched = next(
            (rect for rect in page_rects if rect["index"] == anchor_index), None
        )
        if matched is None and page_rects:
            position = int(_clamp(anchor_index, 0, len(page_rects) - 1))
            matched = page_rects[position]
        if matched is not None:
            scroll_y = (
                matched["y"]
                + matched["height"] * anchor_ratio
                - anchor_viewport_y
            )

    raw_scroll_y = _finite(scroll_y, 0.0)
    max_scroll_y = max(0.0, total_height - view["height"])
    applied_scroll_y = _clamp(raw_scroll_y, 0.0, max_scroll_y)

    return {
        "page_rects": page_rects,
        "offsets": offsets,
        "page_count": len(page_rects),
        "scale": scale,
        "gap": gap,
        "margin": margin,
        "viewport": {"width": view["width"], "height": view["height"]},
        "total_height": total_height,
        "content_height": total_height,
        "scroll_y": raw_scroll_y,
        "applied_scroll_y": applied_scroll_y,
        "max_scroll_y": max_scroll_y,
        "anchor_page": int(_num(anchor_page, 0)) if anchor_page is not None else None,
        "relaid": True,
    }


# ---------------------------------------------------------------------------
# 流水线基础设施
# ---------------------------------------------------------------------------


def _document_from(source):
    """把任意输入规范化为 ``{doc_id, pages, viewport, progress}``。"""
    doc_id = None
    pages = None
    viewport = None
    progress = None

    if isinstance(source, dict):
        doc_id = _first(source, ("doc_id", "document_id", "id"), None)
        pages = _first(source, ("pages", "page_sizes", "page_list"), None)
        viewport = source.get("viewport")
        progress = source.get("progress")
        if pages is None:
            count = _first(
                source, ("page_count", "pages_count", "count"), None
            )
            pages = count if count is not None else 1
        if not isinstance(pages, (list, tuple)):
            pages = _page_count(pages)
    elif isinstance(source, (list, tuple)):
        pages = source
    elif isinstance(source, (int, float)) and not isinstance(source, bool):
        pages = _page_count(source)
    else:
        pages = 1

    records = _page_records(pages)
    if doc_id is None:
        doc_id = "pdf-" + _digest(
            [
                [record["index"], record["width"], record["height"], record["rotation"]]
                for record in records
            ]
        )

    return {
        "doc_id": str(doc_id),
        "pages": records,
        "viewport": viewport,
        "progress": progress,
        "source_page_count": len(records),
    }


def load_pdfzoom(source=1, *args, **kwargs):
    """加载并规范化一份 PDF 文档描述（不进行真实 I/O）。"""
    document = _document_from(source)
    return {
        "doc_id": document["doc_id"],
        "pages": document["pages"],
        "page_count": len(document["pages"]),
        "viewport": document["viewport"],
        "progress": document["progress"],
        "source": _canonical(source)[:200],
        "loaded": True,
    }


def build_pdfzoom(loaded=1, viewport=None, *args, **kwargs):
    """构建阅读模型：页面几何、统一矩阵与合并后的阅读进度。"""
    if isinstance(loaded, dict) and loaded.get("loaded") and "pages" in loaded:
        document = {
            "doc_id": loaded.get("doc_id", "pdf"),
            "pages": _page_records(loaded.get("pages")),
            "viewport": loaded.get("viewport"),
            "progress": loaded.get("progress"),
            "source_page_count": loaded.get("page_count", 0),
        }
    else:
        document = _document_from(loaded)

    if viewport is None:
        viewport = kwargs.get("viewport", document["viewport"])
    view = _viewport_spec(viewport)

    layout_options = dict(kwargs)
    layout = pdz_page_relayout(document["pages"], view, **layout_options)
    matrices = pdz_layer_matrix({"scale": layout["scale"]})

    progress = document["progress"]
    if progress is None:
        progress = pdz_progress_merge(0)
    elif not isinstance(progress, dict) or "merged" not in progress:
        progress = pdz_progress_merge(progress)

    pages = []
    for record, rect in zip(document["pages"], layout["page_rects"]):
        page = dict(record)
        page["rect"] = rect
        page["display_width"] = rect["width"]
        page["display_height"] = rect["height"]
        pages.append(page)

    model = {
        "doc_id": document["doc_id"],
        "pages": pages,
        "page_count": len(pages),
        "layout": layout,
        "viewport": layout["viewport"],
        "matrix": matrices["matrix"],
        "text_matrix": matrices["text_matrix"],
        "canvas_matrix": matrices["canvas_matrix"],
        "inverse_matrix": matrices["inverse"],
        "scale": layout["scale"],
        "progress": progress,
        "built": True,
    }
    model["document_hash"] = _digest(
        {
            "doc_id": model["doc_id"],
            "pages": [
                [page["index"], page["width"], page["height"], page["rotation"]]
                for page in pages
            ],
            "layout": layout["page_rects"],
        }
    )
    return model


def _ensure_model(value):
    if isinstance(value, dict) and value.get("built") and "layout" in value:
        return value
    return build_pdfzoom(value)


def render_pdfzoom(model=1, viewport=None, *args, **kwargs):
    """生成一次渲染调度结果（可见页优先，其余按距离预取）。"""
    model = _ensure_model(model)

    view = _viewport_spec(viewport if viewport is not None else model.get("viewport"))
    if isinstance(viewport, dict):
        view.update(viewport)
        view["width"] = _viewport_spec(viewport)["width"]
        view["height"] = _viewport_spec(viewport)["height"]

    if "scroll_y" not in view and model.get("layout"):
        view["scroll_y"] = _finite(
            model["layout"].get("applied_scroll_y"), 0.0
        )
    if "current_page" not in view and model.get("progress"):
        view["current_page"] = int(
            _num(model["progress"].get("page"), 0)
        )

    plan = pdz_render_priority(model["pages"], view)
    limit = int(
        _num(
            _first(kwargs, ("limit", "max_pages"), kwargs.get("limit", model["page_count"])),
            model["page_count"],
        )
    )
    limit = int(_clamp(limit, 0, model["page_count"]))
    render_order = plan["order"][:limit]

    return {
        "doc_id": model["doc_id"],
        "render_order": render_order,
        "visible_pages": plan["visible_pages"],
        "prefetch_pages": plan["prefetch_pages"],
        "plan": plan,
        "scale": model["scale"],
        "matrix": model["matrix"],
        "page_count": model["page_count"],
        "rendered": True,
    }


def validate_pdfzoom(model=1, *args, **kwargs):
    """校验阅读模型的不变量，返回结构化错误列表。"""
    model = _ensure_model(model)
    errors = []
    checks = {}

    page_count_ok = model["page_count"] >= 1
    checks["page_count_positive"] = page_count_ok
    if not page_count_ok:
        errors.append("document has no pages")

    size_ok = True
    rotation_ok = True
    for page in model["pages"]:
        if not (
            math.isfinite(page["width"])
            and math.isfinite(page["height"])
            and page["width"] > 0
            and page["height"] > 0
        ):
            size_ok = False
            errors.append(f"page {page['index']} has invalid size")
        if page["rotation"] % 90 != 0:
            rotation_ok = False
            errors.append(f"page {page['index']} has invalid rotation")
    checks["page_sizes_positive"] = size_ok
    checks["page_rotation_valid"] = rotation_ok

    offsets = model["layout"]["offsets"]
    offsets_ok = all(
        offsets[index] <= offsets[index + 1] + _EPSILON
        for index in range(len(offsets) - 1)
    )
    checks["offsets_monotonic"] = offsets_ok
    if not offsets_ok:
        errors.append("page offsets are not monotonic")

    matrix_ok = _matrices_close(
        tuple(model["text_matrix"]), tuple(model["canvas_matrix"])
    )
    checks["layers_synchronized"] = matrix_ok
    if not matrix_ok:
        errors.append("text and canvas matrices differ")

    progress = model["progress"]
    progress_ok = (
        _finite(progress.get("timestamp"), None) is not None
        if progress is not None
        else True
    )
    checks["progress_timestamp"] = bool(progress_ok)
    if not progress_ok:
        errors.append("progress has no valid timestamp")

    render = render_pdfzoom(model)
    plan_indices = sorted(render["plan"]["order"])
    expected = sorted(page["index"] for page in model["pages"])
    plan_ok = plan_indices == expected
    checks["render_plan_covers_pages"] = plan_ok
    if not plan_ok:
        errors.append("render plan does not cover every page exactly once")

    scale_ok = MIN_SCALE - _EPSILON <= model["scale"] <= MAX_SCALE + _EPSILON
    checks["scale_in_range"] = scale_ok
    if not scale_ok:
        errors.append("scale out of supported range")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "checks": checks,
        "page_count": model["page_count"],
        "doc_id": model["doc_id"],
        "validated": True,
    }


def metrics_pdfzoom(model=1, *args, **kwargs):
    """收集可用于监控的渲染、布局与缓存指标。"""
    model = _ensure_model(model)
    render = render_pdfzoom(model)
    visible = render["visible_pages"]
    page_count = model["page_count"]

    cache_bytes = 0.0
    for page in model["pages"]:
        cache_bytes += (
            max(0.0, page["display_width"]) * max(0.0, page["display_height"]) * 4.0
        )

    visible_ratio = len(visible) / page_count if page_count else 0.0
    return {
        "doc_id": model["doc_id"],
        "page_count": page_count,
        "total_height": round(model["layout"]["total_height"], 6),
        "scale": model["scale"],
        "current_page": render["plan"]["current_page"],
        "visible_pages": visible,
        "visible_page_count": len(visible),
        "pending_page_count": max(0, page_count - len(visible)),
        "visible_ratio": round(visible_ratio, 10),
        "estimated_cache_bytes": int(round(cache_bytes)),
        "render_order": render["render_order"],
        "document_hash": model.get("document_hash"),
        "metrics": True,
    }


def audit_pdfzoom(model=1, *args, **kwargs):
    """审计模型的一致性，并给出可复现的文档摘要。"""
    model = _ensure_model(model)
    validation = validate_pdfzoom(model)
    render = render_pdfzoom(model)

    checks = [
        {"check": name, "passed": bool(passed)}
        for name, passed in validation["checks"].items()
    ]
    checks.append(
        {
            "check": "render_priority_visible_first",
            "passed": all(
                entry["visible"] for entry in render["plan"]["pages"][: len(render["visible_pages"])]
            ),
        }
    )
    checks.append(
        {
            "check": "matrix_finite",
            "passed": all(math.isfinite(value) for value in model["matrix"]),
        }
    )

    ok = all(check["passed"] for check in checks)
    return {
        "ok": ok,
        "checks": checks,
        "errors": validation["errors"],
        "doc_id": model["doc_id"],
        "document_hash": model.get("document_hash"),
        "audited": True,
    }


def fallback_pdfzoom(model=1, reason=None, *args, **kwargs):
    """在异常输入下生成最小、安全的单页阅读模型。"""
    source = model
    doc_id = None
    first_page = None
    original_count = 0

    if isinstance(source, dict):
        doc_id = _first(source, ("doc_id", "document_id", "id"), None)
        pages = _first(source, ("pages", "page_sizes", "page_list"), None)
        if pages is not None:
            records = _page_records(pages)
            original_count = len(records)
            first_page = records[0]
    elif isinstance(source, (list, tuple)) and source:
        records = _page_records(source)
        original_count = len(records)
        first_page = records[0]
    elif isinstance(source, (int, float)) and not isinstance(source, bool):
        original_count = _page_count(source)

    if first_page is None:
        first_page = _page_record(None, 0)

    document = {
        "doc_id": doc_id or "pdf-fallback",
        "pages": [first_page],
        "viewport": {"width": DEFAULT_VIEWPORT_WIDTH, "height": DEFAULT_VIEWPORT_HEIGHT},
    }
    fallback_model = build_pdfzoom(document, scale=DEFAULT_SCALE)
    render = render_pdfzoom(fallback_model)
    validation = validate_pdfzoom(fallback_model)

    return {
        "fallback": True,
        "reason": str(reason) if reason is not None else "degraded to single-page safe mode",
        "model": fallback_model,
        "render": render,
        "valid": validation["valid"],
        "degraded_pages": max(0, original_count - 1),
        "doc_id": fallback_model["doc_id"],
    }


def determinism_pdfzoom(source=1, runs=2, *args, **kwargs):
    """重复构建、渲染与校验，确认输出可复现。"""
    run_count = int(_num(runs, 2))
    run_count = int(_clamp(run_count, 1, 10))

    hashes = []
    for _ in range(run_count):
        model = build_pdfzoom(source)
        render = render_pdfzoom(model)
        validation = validate_pdfzoom(model)
        hashes.append(
            _digest(
                {
                    "model": model,
                    "render": {
                        "order": render["render_order"],
                        "visible": render["visible_pages"],
                    },
                    "valid": validation["valid"],
                }
            )
        )

    unique = set(hashes)
    return {
        "deterministic": len(unique) == 1,
        "runs": run_count,
        "hash": hashes[0],
        "hashes": hashes,
        "unique_hashes": len(unique),
        "checked": True,
    }


def _normalize_events(events):
    if isinstance(events, dict) and "events" in events:
        raw = events.get("events")
        source = _first(events, ("source", "document", "pages"), None)
        if not isinstance(raw, (list, tuple)):
            raw = [raw] if raw is not None else []
        return list(raw), source
    if isinstance(events, (list, tuple)):
        return list(events), None
    if isinstance(events, (int, float)) and not isinstance(events, bool):
        count = int(_clamp(_num(events, 0), 0, MAX_PAGES))
        return [{"type": "noop"} for _ in range(count)], None
    return [], events


def replay_pdfzoom(events=1, *args, **kwargs):
    """重放缩放/滚动/重排/进度事件，返回最终状态与事件日志。"""
    event_list, event_source = _normalize_events(events)

    load_event = next(
        (
            event
            for event in event_list
            if isinstance(event, dict)
            and str(event.get("type", "")).lower() == "load"
        ),
        None,
    )
    if load_event is not None:
        source = _first(load_event, ("source", "document", "pages"), 1)
    elif event_source is not None:
        source = event_source
    elif isinstance(events, dict):
        source = events
    else:
        source = 1

    model = build_pdfzoom(source)
    viewport = dict(model["layout"]["viewport"])
    state = {
        "doc_id": model["doc_id"],
        "page_count": model["page_count"],
        "scale": model["scale"],
        "scroll_y": model["layout"]["applied_scroll_y"],
        "current_page": int(_num(model["progress"].get("page"), 0)),
        "rotation": model["pages"][0]["rotation"] if model["pages"] else 0,
        "progress": {
            "page": model["progress"].get("page", 0),
            "scroll": model["progress"].get("scroll", 0.0),
            "zoom": model["progress"].get("zoom", 1.0),
            "timestamp": model["progress"].get("timestamp", 0.0),
            "source": model["progress"].get("source", "replay"),
        },
    }
    log = []

    for index, event in enumerate(event_list):
        if not isinstance(event, dict):
            log.append({"event": index, "type": "invalid", "applied": False})
            continue

        event_type = str(event.get("type", "noop")).lower()
        applied = True
        detail = {}

        if event_type == "load":
            model = build_pdfzoom(_first(event, ("source", "document", "pages"), 1))
            viewport = dict(model["layout"]["viewport"])
            state["doc_id"] = model["doc_id"]
            state["page_count"] = model["page_count"]
            state["scale"] = model["scale"]
            state["scroll_y"] = model["layout"]["applied_scroll_y"]

        elif event_type == "zoom":
            zoom = pdz_zoom_anchor(
                {
                    "scale": state["scale"],
                    "new_scale": _first(
                        event, ("scale", "new_scale", "zoom"), state["scale"]
                    ),
                    "scroll_y": state["scroll_y"],
                    "scroll_x": 0.0,
                    "anchor_x": _first(event, ("anchor_x", "x"), 0.0),
                    "anchor_y": _first(event, ("anchor_y", "y"), 0.0),
                    "viewport_width": viewport["width"],
                    "viewport_height": viewport["height"],
                    "content_height": model["layout"]["total_height"],
                }
            )
            state["scale"] = zoom["scale"]
            state["scroll_y"] = zoom["applied_scroll_y"]
            detail = {
                "scale": zoom["scale"],
                "scroll_y": zoom["applied_scroll_y"],
            }

        elif event_type == "scroll":
            page = int(
                _num(
                    _first(event, ("page", "current_page"), state["current_page"]),
                    state["current_page"],
                )
            )
            state["current_page"] = page
            if "scroll_y" in event or "offset_y" in event:
                state["scroll_y"] = _finite(
                    _first(event, ("scroll_y", "offset_y"), state["scroll_y"]),
                    state["scroll_y"],
                )
            else:
                rects = model["layout"]["page_rects"]
                matched = next(
                    (rect for rect in rects if rect["index"] == page), None
                )
                if matched is not None:
                    state["scroll_y"] = matched["y"]
            detail = {"page": page, "scroll_y": state["scroll_y"]}

        elif event_type in {"resize", "relayout"}:
            width = _first(event, ("width", "viewport_width"), viewport["width"])
            height = _first(event, ("height", "viewport_height"), viewport["height"])
            viewport = _viewport_spec({"width": width, "height": height})
            anchor_page = int(
                _num(
                    _first(
                        event,
                        ("anchor_page", "page"),
                        state["current_page"],
                    ),
                    state["current_page"],
                )
            )
            layout = pdz_page_relayout(
                model["pages"],
                viewport,
                anchor_page=anchor_page,
                anchor_ratio=_finite(
                    _first(event, ("anchor_ratio", "ratio"), 0.0), 0.0
                ),
            )
            model = build_pdfzoom(model, viewport)
            state["scroll_y"] = layout["applied_scroll_y"]
            detail = {
                "width": viewport["width"],
                "height": viewport["height"],
                "scroll_y": state["scroll_y"],
            }

        elif event_type in {"progress", "merge"}:
            record = _first(event, ("progress", "record"), event)
            merged = pdz_progress_merge(state["progress"], record)
            state["progress"] = {
                "page": merged["page"],
                "scroll": merged["scroll"],
                "zoom": merged["zoom"],
                "timestamp": merged["timestamp"],
                "source": merged["source"],
            }
            state["current_page"] = merged["page"]
            detail = {"page": merged["page"], "source": merged["source"]}

        elif event_type in {"hit", "hit_test"}:
            hit = _first(event, ("hit", "point", "rect"), 0)
            transformed = pdz_hit_transform(hit, model["matrix"])
            detail = {
                "page_point": transformed["page_point"],
                "rotation_degrees": transformed["rotation_degrees"],
            }

        elif event_type in {"rotate", "rotation"}:
            rotation = int(
                _num(
                    _first(event, ("rotation", "angle"), state["rotation"]), 0
                )
            ) % 360
            state["rotation"] = rotation
            pages = [dict(page) for page in model["pages"]]
            if pages:
                pages[0]["rotation"] = rotation
            document = {
                "doc_id": model["doc_id"],
                "pages": pages,
                "viewport": viewport,
            }
            model = build_pdfzoom(document, viewport)
            state["scroll_y"] = model["layout"]["applied_scroll_y"]
            detail = {"rotation": rotation}

        elif event_type == "noop":
            detail = {}

        else:
            applied = False

        log.append(
            {
                "event": index,
                "type": event_type,
                "applied": applied,
                "detail": detail,
            }
        )

    return {
        "state": state,
        "log": log,
        "applied": sum(1 for item in log if item["applied"]),
        "replayed": True,
        "ok": True,
    }


__all__ = [
    "pdz_zoom_anchor",
    "pdz_render_priority",
    "pdz_layer_matrix",
    "pdz_hit_transform",
    "pdz_progress_merge",
    "pdz_page_relayout",
    "load_pdfzoom",
    "build_pdfzoom",
    "render_pdfzoom",
    "validate_pdfzoom",
    "metrics_pdfzoom",
    "audit_pdfzoom",
    "fallback_pdfzoom",
    "determinism_pdfzoom",
    "replay_pdfzoom",
]
