"""Knowledge base: departments, intent descriptions, and policy sections."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

# Each department owns a set of Banking77 intents. Short descriptions are shared
# by every system (single agent and multi-agent) so the comparison is fair.
DEPARTMENTS = {
    "Card Services": {
        "card_arrival": "ordered a card and it has not arrived / where is my card",
        "card_delivery_estimate": "asks how long card delivery takes (before ordering or in general)",
        "card_linking": "wants to link an existing card to the app",
        "activate_my_card": "how to activate a card",
        "get_physical_card": "has a virtual card and wants a physical one / how to get a physical card",
        "order_physical_card": "wants to order a physical card, asks about ordering process or cost",
        "getting_spare_card": "wants an extra / additional / spare card",
        "card_about_to_expire": "card is expiring soon, what happens / how to renew",
        "visa_or_mastercard": "asks whether the card is Visa or Mastercard",
        "getting_virtual_card": "wants a virtual card / how to get one",
        "get_disposable_virtual_card": "wants a disposable (one-time) virtual card",
        "disposable_card_limits": "asks about limits or how many uses for disposable cards",
        "virtual_card_not_working": "virtual card is not working or being declined",
    },
    "Card Security & Problems": {
        "lost_or_stolen_card": "card was lost or stolen",
        "compromised_card": "thinks card details were compromised or used by someone else",
        "card_not_working": "physical card does not work at all",
        "contactless_not_working": "contactless / tap payments do not work",
        "card_swallowed": "ATM kept / swallowed / ate the card",
        "pin_blocked": "PIN is blocked after wrong attempts",
        "change_pin": "wants to change or reset the PIN",
        "passcode_forgotten": "forgot the app passcode / cannot log in to the app",
        "lost_or_stolen_phone": "phone with the app was lost or stolen",
        "card_acceptance": "asks where the card is accepted / will it work at a store",
        "apple_pay_or_google_pay": "Apple Pay or Google Pay questions",
    },
    "Payments & Disputes": {
        "card_payment_fee_charged": "was charged a fee on a card payment",
        "card_payment_not_recognised": "does not recognise a card payment",
        "card_payment_wrong_exchange_rate": "card payment abroad used a wrong exchange rate",
        "declined_card_payment": "card payment was declined",
        "pending_card_payment": "card payment is still pending",
        "reverted_card_payment?": "a card payment was reverted / cancelled / returned",
        "transaction_charged_twice": "the same payment was charged twice",
        "extra_charge_on_statement": "unexpected extra charge or fee on the statement",
        "direct_debit_payment_not_recognised": "does not recognise a direct debit",
        "request_refund": "wants to request a refund for a purchase",
        "Refund_not_showing_up": "a merchant refund has not appeared on the account",
    },
    "Cash & ATM": {
        "atm_support": "where can I use the card at an ATM / ATM availability",
        "cash_withdrawal_charge": "was charged a fee for a cash withdrawal",
        "cash_withdrawal_not_recognised": "does not recognise a cash withdrawal",
        "declined_cash_withdrawal": "ATM declined the cash withdrawal",
        "pending_cash_withdrawal": "cash withdrawal is still pending",
        "wrong_amount_of_cash_received": "ATM gave the wrong amount of cash",
        "wrong_exchange_rate_for_cash_withdrawal": "cash withdrawal abroad used a wrong exchange rate",
    },
    "Top-ups": {
        "automatic_top_up": "auto top-up questions",
        "pending_top_up": "top-up is still pending",
        "top_up_by_bank_transfer_charge": "fee for topping up by bank transfer",
        "top_up_by_card_charge": "fee charged for topping up by card",
        "top_up_by_cash_or_cheque": "wants to top up with cash or a cheque",
        "top_up_failed": "top-up failed",
        "top_up_limits": "top-up limits / maximum top-up",
        "top_up_reverted": "top-up was reverted / cancelled",
        "topping_up_by_card": "how to top up with a card / card top-up problem",
        "verify_top_up": "verification of a top-up / verification code for top-up",
        "balance_not_updated_after_cheque_or_cash_deposit": "deposited cash or a cheque and balance not updated",
    },
    "Transfers": {
        "cancel_transfer": "wants to cancel a transfer",
        "declined_transfer": "transfer was declined",
        "failed_transfer": "transfer failed",
        "pending_transfer": "transfer is still pending",
        "transfer_fee_charged": "was charged a fee for a transfer",
        "transfer_not_received_by_recipient": "recipient has not received the transfer",
        "transfer_timing": "how long transfers take",
        "transfer_into_account": "how to transfer money into my account",
        "receiving_money": "how to receive money / get paid / salary",
        "beneficiary_not_allowed": "cannot add or pay a beneficiary / recipient not allowed",
        "balance_not_updated_after_bank_transfer": "sent money in by bank transfer and balance not updated",
    },
    "Currency & Exchange": {
        "exchange_rate": "what exchange rate is used / current rates",
        "exchange_via_app": "how to exchange currencies in the app",
        "exchange_charge": "fee charged for currency exchange",
        "fiat_currency_support": "which currencies can I hold or exchange",
        "supported_cards_and_currencies": "which cards and currencies are supported for top-up / payments",
        "country_support": "which countries are supported / can I use it in my country",
    },
    "Account & Identity": {
        "age_limit": "minimum age / can a child have an account",
        "edit_personal_details": "change name, address, email or other details",
        "terminate_account": "close / delete the account",
        "verify_my_identity": "how to verify identity",
        "why_verify_identity": "why identity verification is needed",
        "unable_to_verify_identity": "identity verification is failing",
        "verify_source_of_funds": "asked to verify source of funds",
    },
}

INTENT_TO_DEPT = {i: d for d, intents in DEPARTMENTS.items() for i in intents}
ALL_INTENTS = list(INTENT_TO_DEPT)
assert len(ALL_INTENTS) == 77

DEPT_SUMMARY = {
    "Card Services": "ordering, delivering, activating, renewing physical/virtual/disposable cards",
    "Card Security & Problems": "lost/stolen/compromised cards or phone, PIN and passcode, card not working, contactless, Apple/Google Pay, where card is accepted",
    "Payments & Disputes": "card payments (pending, declined, reverted, fees, wrong rate), duplicate or unknown charges, direct debits, refunds",
    "Cash & ATM": "ATM use and cash withdrawals (fees, pending, declined, wrong amount, wrong rate, unknown withdrawal)",
    "Top-ups": "adding money by card, bank transfer, cash or cheque; top-up fees, limits, pending, failed, reverted, verification; cash/cheque deposit not showing",
    "Transfers": "sending and receiving transfers, transfer fees, timing, pending/failed/declined/cancelled transfers, beneficiaries, bank transfer not showing in balance",
    "Currency & Exchange": "currency exchange, exchange rates and fees, supported currencies, supported countries",
    "Account & Identity": "age limit, personal details, closing account, identity verification, source of funds",
}


def load_policy():
    return (DATA / "policy.md").read_text()


def policy_sections():
    text = load_policy()
    parts = re.split(r"^## ", text, flags=re.M)
    sec = {}
    for p in parts[1:]:
        title, body = p.split("\n", 1)
        sec[title.split(" (")[0].strip()] = "## " + p.strip()
    return sec


def _examples(k=3, seed=448):
    import pandas as pd
    df = pd.read_csv(DATA / "train.csv")
    ex = df.groupby("category").sample(k, random_state=seed)
    return ex.groupby("category").text.apply(list).to_dict()


EXAMPLES = _examples()


def intent_list_with_examples(dept=None):
    """Intent list plus 3 real training messages per intent (from the Banking77 train split)."""
    depts = [dept] if dept else list(DEPARTMENTS)
    lines = []
    for d in depts:
        for i, desc in DEPARTMENTS[d].items():
            ex = " | ".join(f'"{t.strip()}"' for t in EXAMPLES[i])
            lines.append(f"- {i}: {desc}\n    examples: {ex}")
    return "\n".join(lines)


def dept_intent_overview():
    """Departments with the intent names they own (used by the v2 router)."""
    out = []
    for d in DEPARTMENTS:
        out.append(f"### {d}")
        out += [f"- {i}: {desc}" for i, desc in DEPARTMENTS[d].items()]
    return "\n".join(out)


def intent_list(dept=None):
    if dept:
        items = DEPARTMENTS[dept].items()
    else:
        items = [(i, d) for dd in DEPARTMENTS.values() for i, d in dd.items()]
    return "\n".join(f"- {i}: {d}" for i, d in items)
