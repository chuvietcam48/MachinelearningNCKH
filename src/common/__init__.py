"""Common utilities for bootstrap, metrics, and economics across studies."""
from .bootstrap import boot_by_customer, boot_by_row

__all__ = ["boot_by_customer", "boot_by_row"]
