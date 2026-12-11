"""Synthetic data rooms: agreements with the clauses legal agents have to find, read and reason about.

Everything is generated from (room_seed) alone, so a data room is the same on every machine and in every run.
The phrasing varies on purpose: a change-of-control clause may say "change in control" or "voting shares",
and some clauses that mention control only require notice. Search alone is not enough.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field

from ..keyed import pick, randint, u

COUNTERPARTIES = ["Halden Logistics", "Brightwater Systems", "Corvid Analytics", "Merrow Foods", "Tessaract Health",
                  "Quillon Media", "Ardent Freight", "Selkie Software", "Pellam Retail", "Vantor Energy", "Oriel Bank",
                  "Northgate Facilities"]
KINDS = ["Master Services Agreement", "Software Licence", "Supply Agreement", "Lease", "Distribution Agreement",
         "Data Processing Agreement"]
COC_CONSENT = [
    "If {cust} undergoes a change of control, it shall obtain the prior written consent of {cp}, failing which {cp} may terminate this Agreement on written notice.",
    "{cust} shall not permit any change in control without the prior written consent of {cp}; any change in control without consent entitles {cp} to terminate.",
    "Any acquisition by a third party of more than fifty per cent of the voting shares in {cust} requires the prior written approval of {cp}.",
    "{cust} may not assign this Agreement, including by operation of law, merger or acquisition of control, without the prior written consent of {cp}.",
]
COC_NOTICE = [
    "{cust} shall notify {cp} in writing within thirty days after any change of control. No consent is required.",
    "Following a change in control of {cust}, {cust} shall inform {cp} of the identity of the new controller within sixty days.",
]
ASSIGN_PLAIN = "Neither party may assign or transfer its rights under this Agreement to a third party without the written consent of the other party, such consent not to be unreasonably withheld."
CONF = "Each party shall keep confidential all information received from the other party and use it only for the purposes of this Agreement."
LAW = ["English law", "the laws of the Netherlands", "the laws of New York", "German law"]


@dataclass(frozen=True)
class Para:
    n: int
    heading: str
    text: str


@dataclass
class Agreement:
    id: str
    kind: str
    counterparty: str
    effective: dt.date
    term_months: int
    notice_days: int
    annual_fee: int
    cap_months: int | None          # cap as months of fees; None if a fixed amount or unlimited
    cap_amount: int | None          # fixed cap in EUR; None if months-based or unlimited
    coc: str                        # "consent" | "notice" | "none"
    paras: list[Para] = field(default_factory=list)

    @property
    def title(self) -> str:
        return f"{self.kind} ({self.id})"


@dataclass
class DataRoom:
    seed: int
    customer: str
    as_of: dt.date
    docs: list[Agreement]

    def doc(self, doc_id: str) -> Agreement | None:
        return next((d for d in self.docs if d.id == doc_id), None)


def add_months(d: dt.date, months: int) -> dt.date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    days = [31, 29 if year % 4 == 0 and (year % 100 != 0 or year % 400 == 0) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return dt.date(year, month, min(d.day, days[month - 1]))


def current_term_end(a: Agreement, as_of: dt.date) -> dt.date:
    end = add_months(a.effective, a.term_months)
    while end <= as_of:
        end = add_months(end, 12)
    return end


def build_room(room_seed: int, n_docs: int) -> DataRoom:
    cust = "Atlas Holdings"
    as_of = dt.date(2026, 12, 11)
    docs: list[Agreement] = []
    for i in range(n_docs):
        k = (room_seed, i)
        cp = pick(COUNTERPARTIES, *k, "cp")
        eff = dt.date(2019, 1, 1) + dt.timedelta(days=randint(0, 2400, *k, "eff"))
        term = pick([12, 24, 36, 48, 60], *k, "term")
        notice = pick([30, 60, 90, 180], *k, "notice")
        fee = randint(40, 900, *k, "fee") * 1000
        cap_draw = u(*k, "cap")
        cap_months = pick([3, 6, 12, 24], *k, "capm") if cap_draw < 0.6 else None
        cap_amount = randint(1, 30, *k, "capa") * 50_000 if 0.6 <= cap_draw < 0.9 else None
        coc_draw = u(*k, "coc")
        coc = "consent" if coc_draw < 0.3 else "notice" if coc_draw < 0.45 else "none"
        a = Agreement(id=f"AGR-{room_seed % 1000:03d}-{i + 1:02d}", kind=pick(KINDS, *k, "kind"), counterparty=cp, effective=eff,
                      term_months=term, notice_days=notice, annual_fee=fee, cap_months=cap_months, cap_amount=cap_amount, coc=coc)
        fmt = {"cust": cust, "cp": cp}
        paras = [
            ("Parties", f"This {a.kind} is made between {cust} (the Customer) and {cp} (the Counterparty)."),
            ("Term", f"This Agreement commences on {eff.isoformat()} and continues for {term} months, renewing automatically for "
                     f"successive periods of 12 months unless either party gives not less than {notice} days' written notice "
                     "before the end of the then-current term."),
            ("Fees", f"The Customer shall pay fees of EUR {fee:,} per year, invoiced quarterly in advance."),
            ("Confidentiality", CONF),
        ]
        if cap_months is not None:
            liab = f"Each party's aggregate liability under this Agreement shall not exceed the fees paid in the {cap_months} months preceding the claim."
        elif cap_amount is not None:
            liab = f"Each party's aggregate liability under this Agreement shall not exceed EUR {cap_amount:,}."
        else:
            liab = "Neither party's liability under this Agreement shall be limited."
        paras.append(("Limitation of liability", liab))
        if coc == "consent":
            paras.append(("Change of control", pick(COC_CONSENT, *k, "cocv").format(**fmt)))
        elif coc == "notice":
            paras.append(("Notifications", pick(COC_NOTICE, *k, "cocn").format(**fmt)))
        paras.append(("Assignment", ASSIGN_PLAIN))
        paras.append(("Governing law", f"This Agreement is governed by {pick(LAW, *k, 'law')}."))
        order = sorted(range(1, len(paras)), key=lambda j: u(*k, "order", j))  # parties first, the rest shuffled
        a.paras = [Para(1, *paras[0])] + [Para(n + 2, *paras[j]) for n, j in enumerate(order)]
        docs.append(a)
    return DataRoom(seed=room_seed, customer=cust, as_of=as_of, docs=docs)


def para(a: Agreement, heading: str) -> Para:
    return next(p for p in a.paras if p.heading == heading)
