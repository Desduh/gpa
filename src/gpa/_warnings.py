"""Warnings issued by the GPA package."""
import warnings


class GPAWarning(UserWarning):
    """Warning issued by the GPA class."""


def _format_gpa_warning(message, category, filename, lineno, line=None):
    if issubclass(category, GPAWarning):
        return f"WARNING: {message} [gpa]\n"
    return _format_gpa_warning._original(
        message, category, filename, lineno, line
    )


# Install the formatter only once (safe with importlib.reload).
if not getattr(warnings.formatwarning, "_is_gpa_formatter", False):
    _format_gpa_warning._original = warnings.formatwarning
    _format_gpa_warning._is_gpa_formatter = True
    warnings.formatwarning = _format_gpa_warning


def _warn(message, tag=None, stacklevel=3):
    """
    Issue a GPAWarning. ``tag`` (e.g. the moment or the parameter name)
    is shown in brackets before the message. ``stacklevel`` points the
    warning at the user's call, so filters work per call site.
    """
    if tag:
        message = f"[{tag}] {message}"
    warnings.warn(GPAWarning(message), stacklevel=stacklevel)
