"""Errors that carry a message meant for the person running locus."""


class LocusError(Exception):
    """A failure with an actionable, user-facing explanation (printed without a traceback)."""
