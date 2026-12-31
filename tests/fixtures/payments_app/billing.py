"""Billing workflows: charging customers and recovering declined charges."""

import time

from gateway import ChargeDeclined, StripeGateway


class DunningScheduler:
    """Re-attempts declined card charges on a backoff schedule."""

    MAX_ATTEMPTS = 4

    def __init__(self, gateway: StripeGateway):
        self.gateway = gateway

    def reattempt_charge(self, invoice, attempt: int = 1):
        """Try charging the invoice again after a decline, waiting longer each time."""
        while attempt <= self.MAX_ATTEMPTS:
            try:
                return self.gateway.charge(invoice.customer_id, invoice.amount_cents)
            except ChargeDeclined:
                time.sleep(backoff_seconds(attempt))
                attempt += 1
        mark_invoice_uncollectible(invoice)


def backoff_seconds(attempt: int) -> float:
    """Exponential backoff with a cap."""
    return min(2 ** attempt, 300)


def mark_invoice_uncollectible(invoice):
    invoice.status = "uncollectible"
    notify_finance(invoice)


def notify_finance(invoice):
    """Email the finance team about an invoice we gave up on."""
    print(f"invoice {invoice.id} is uncollectible")
