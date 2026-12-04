"""Small compatibility helpers for Streamlit UI APIs."""
from __future__ import annotations

from typing import Any, Callable


def get_native_dataframe_api(streamlit_module: Any) -> Callable[..., Any]:
    """Return Streamlit's unwrapped DataFrame renderer.

    Streamlit's public module-level command is an alias to ``_main.dataframe``.
    Older app revisions monkey-patched ``st.dataframe`` globally; after a hot
    reload, that stale alias can survive and recursively call itself. Accessing
    the DeltaGenerator method directly bypasses that stale module attribute.
    """
    main_generator = getattr(streamlit_module, "_main", None)
    native = getattr(main_generator, "dataframe", None) if main_generator is not None else None
    if callable(native):
        return native

    # Compatibility fallback for Streamlit builds that do not expose _main.
    candidate = getattr(streamlit_module, "dataframe", None)
    if callable(candidate) and getattr(candidate, "__name__", "") != "_dataframe_two_decimals":
        return candidate
    raise RuntimeError(
        "Unable to resolve Streamlit's native dataframe renderer. "
        "Restart the Streamlit process and use a supported Streamlit version."
    )
