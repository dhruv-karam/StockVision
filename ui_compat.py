"""Compatibility helpers for safe Streamlit UI rendering."""
from __future__ import annotations

from functools import partial
from typing import Any, Callable


_RECURSIVE_WRAPPER_NAMES = {
    "_dataframe_two_decimals",
    "sv_dataframe",
}


def get_native_dataframe_api(
    streamlit_module: Any,
    delta_generator_type: type | None = None,
) -> Callable[..., Any]:
    """Return the class-level native DeltaGenerator.dataframe renderer.

    Do not call ``st.dataframe`` or ``st._main.dataframe`` as attributes:
    older app revisions wrapped those aliases globally, and a hot-reloaded
    Streamlit worker can retain the wrapper even after app.py is updated.

    Binding the unbound class method directly to the main DeltaGenerator
    bypasses the module/instance aliases while preserving Streamlit's
    normal rendering path.

    ``delta_generator_type`` is injectable so this helper can be tested
    without importing Streamlit in a lightweight test environment.
    """
    if delta_generator_type is None:
        try:
            from streamlit.delta_generator import DeltaGenerator
        except Exception as exc:
            raise RuntimeError(
                "Streamlit's DeltaGenerator class is unavailable. "
                "Install a supported Streamlit version and restart the app process."
            ) from exc

        delta_generator_type = DeltaGenerator

    native_method = getattr(
        delta_generator_type,
        "dataframe",
        None,
    )

    if not callable(native_method):
        raise RuntimeError(
            "Streamlit DeltaGenerator.dataframe is unavailable."
        )

    if getattr(native_method, "__name__", "") in _RECURSIVE_WRAPPER_NAMES:
        raise RuntimeError(
            "The DeltaGenerator dataframe method is itself wrapped recursively. "
            "Restart the Streamlit process after replacing app.py and ui_compat.py."
        )

    main_generator = getattr(
        streamlit_module,
        "_main",
        None,
    )

    if main_generator is None:
        raise RuntimeError(
            "Streamlit main DeltaGenerator is unavailable."
        )

    # Bind the original class method instead of the possibly
    # monkey-patched st.dataframe module alias or _main.dataframe instance attribute.
    return partial(
        native_method,
        main_generator,
    )
