"""Extract lexical cue types, counts and character offsets from email text."""
import re

from .common import digest


VOCAB = [
    ("urgency", "A deadline or urgency cue", r"\b(?:urgent|urgently|immediately|right now|as soon as possible|act now|within \d+(?:\.\d+)? (?:hours|days)|next \d+(?:\.\d+)? hours)\b"),
    ("account_threat", "Account suspension or restriction", r"\b(?:accounts?|wallets?|access)\b.{0,35}?(?:suspended|suspension|blocked|closed|closure|deactivation|disabled|limited)\b|\bblocked your account\b"),
    ("security_alert", "Unusual sign-in, unusual activity or security-breach expressions", r"\b(?:unusual (?:sign[.-]?in|activity)|security breach)\b"),
    ("service_expiry_quota", "Storage capacity limits or membership/subscription expiry and renewal", r"\b(?:storage (?:is full|limit)|membership (?:renewal|will renew|has expired)|renew (?:your )?(?:subscription|membership)|subscription (?:has expired|renewal|expiry))\b"),
    ("identity_claim", "Claim of an official support or security role", r"\b(?:(?:microsoft account|support|security|ledger support) team|customer (?:service|support)|domain administrator|help ?desk|ledger support)\b"),
    ("verify_identity", "Request to verify identity or account", r"\b(?:(?:verify|confirm|validate)\b.{0,35}?\b(?:identity|account|information|details|email address|wallet|recovery phrase)|enter\b.{0,45}?\brecovery phrase|connect\b.{0,30}?\bwallet)\b"),
    ("credential_request", "Request involving a password or login credential", r"\b(?:please (?:sign in|log in|login)|using your (?:current password|account email))\b"),
    ("one_time_code", "One-time code or multi-factor authentication cue", r"\b(?:2fa|two-factor authentication|verification code|security code)\b"),
    ("link_instruction", "Instruction to click or follow a link", r"\b(?:click|clicking|follow|visit|press|tap|use|access)\b.{0,30}?\b(?:link|here|below|button|website|portal)\b"),
    ("web_address", "A web address appears in the email", r'(?:https?://|www\.)[^\s<>"\x27\[\]]+|https?\s*:\s*/\s*/\s*(?:[a-z0-9_]+(?:\s*-\s*[a-z0-9_]+)*\s*\.\s*)+[a-z]{2,24}'),
    ("download_instruction", "Instruction to download a file or software", r"\bdownload\b.{0,35}?(?:software|now)\b"),
    ("financial_offer", "Funding, investment or business-partnership context", r"\b(?:grant|funds?|investment|dear beneficiary|business partnership)\b"),
    ("payment_request", "Request for payment or remittance", r"\b(?:make (?:the )?payment|pay now|(?:send|pay)\s*\$\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(?!\w)"),
    ("bank_transfer", "Bank transfer or account details", r"\b(?:bank (?:account details|account|transfer)|wire transfer|western union| beneficiary bank)\b"),
    ("invoice", "Invoice or bill context", r"\b(?:invoices?|billing(?: (?:information|address|details))?|order confirmation|receipt number)\b"),
    ("reward", "Prize, lottery or reward context", r"\b(?:rewards?|prizes?|winners?|lotter(?:y|ies)|sweepstakes?|you (?:have )?won|(?:claim|receive)\b.{0,30}?(?:prize|reward|bonus|airdrop))\b"),
    ("refund", "Refund or reimbursement context", r"\b(?:refund(?:s|ed)?|reimbursement|money[ -]back guarantee)\b"),
    ("delivery", "Parcel, shipment or delivery context", r"\b(?:deliver(?:y|ies)|shipments?|parcel|(?:your|the) package|tracking number|redelivery|shipping address)\b"),
    ("personal_information", "Sensitive personal or financial information cue", r"\b(?:(?:credit|debit) card|(?:phone|telephone) number|(?:full|first) name|social security|date of birth|enter (?:your|the) email address)\b"),
    ("reply_request", "Request to reply or contact sender", r"\b(?:(?:reply|respond) (?:to|with)|contact (?:us|me)|call (?:us|me|the number)|send us an email|get back to (?:me|us)|please (?:reply|respond)|email us at)\b"),
    ("secrecy", "Request for confidentiality", r"\b(?:confidential|keep\b.{0,45}?confidential)\b"),
    ("meeting", "Meeting or calendar coordination", r"\b(?:meetings?|conference (?:calls|agenda)|calendar invitation|schedule\b.{0,20}?appointment)\b"),
    ("document", "Routine work documents, reports, and form completion", r"\b(?:business proposal|employment contract|(?:sign|review|view)\b.{0,30}?(?:documents?|contracts?)|(?:fill (?:in|out)|complete)\b.{0,35}?form)\b"),
    ("unsubscribe", "Subscription preference or unsubscribe context", r"\b(?:unsubscrib(?:e|ing)|mailing list|opt[ -]?out|remove (?:me|your (?:email )?address))\b"),
]
PATTERNS = [re.compile(pattern, re.I | re.S) for _, _, pattern in VOCAB]
VOCAB_HASH = digest(repr(VOCAB))


def extract(text):
    output = []
    for index, ((name, _, _), pattern) in enumerate(zip(VOCAB, PATTERNS)):
        matches = list(pattern.finditer(text))
        if not matches:
            continue
        spans = [{"start": m.start(), "end": m.end(), "text": text[m.start():m.end()]}
                 for m in matches[:8]]
        output.append({"type_id": index, "type": name, "spans": spans, "count": len(matches),
                       "support": 1.0, "source": "table1_lexical_cue"})
    return output
