# pairwise-pdf-reader-zoom-anchor

## 领域

应用开发

## 主题

阅读器缩放锚点与页面渲染调度

## 说明

缩放按锚点比例保持、渲染按可视优先级调度、命中按页面变换映射。

## 目录

- `web/__init__.py`
- `web/pdfzoom.py`：15 个待实现函数，当前全部抛出 `NotImplementedError`
- `tests/test_pdfzoom.py`：15 个参数化用例
- `conftest.py`：把仓库根目录加入 `sys.path`

## 运行

```bash
python -m pytest -q
```

初始状态：15 个用例全部失败。
