"""FastAPI prediction service package for UCI SECOM defect detection."""

# Preload onnxruntime before pandas/numpy on Windows to avoid C++ runtime DLL conflict
try:
    import onnxruntime  # noqa: F401
except Exception:
    pass
