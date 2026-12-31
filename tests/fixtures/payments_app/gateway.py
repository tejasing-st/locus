class ChargeDeclined(Exception):
    """Raised when the card issuer declines a charge."""


class StripeGateway:
    def __init__(self, api_key: str):
        self.api_key = api_key

    def charge(self, customer_id: str, amount_cents: int):
        """Create a charge for the customer's default card."""
        return {"customer": customer_id, "amount": amount_cents}

    def refund(self, charge_id: str):
        """Return money for a previous charge."""
        return {"refunded": charge_id}
