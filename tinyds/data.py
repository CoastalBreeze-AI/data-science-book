"""The company simulator, documented in Appendix C.

The book studies one fictional subscription streaming service, "the
company." make_company() simulates its records month by month from January
2020, when it launches, through December 2025; the data is a snapshot taken
on 2026-01-01. Separate generators make the A/B test of Chapter 12, the
retention-offer study of Chapter 13, and the messy raw exports and web API
of Chapters 4 and 6.

Because every number comes from the code below, the true causes and effects
are known. The constants in this module are those truths: a chapter that
checks an estimate takes the true value from here, never from memory.
"""
import csv
import itertools
import json
import os
import threading
import unicodedata
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from tinyds.table import Table

# The calendar -----------------------------------------------------------------

START = np.datetime64("2020-01-01")
END = np.datetime64("2025-12-31")       # the last simulated day
SNAPSHOT = np.datetime64("2026-01-01")  # the data is as of this date
DAY = np.timedelta64(1, "D")  # NumPy needs date offsets in explicit units
N_MONTHS = 72
# The first day of each month, plus January 2026 so month t ends at t + 1.
MONTH_START = np.arange("2020-01", "2026-02", dtype="datetime64[M]").astype(
    "datetime64[D]")
DAYS_IN_MONTH = np.diff(MONTH_START).astype(int)

# Customers --------------------------------------------------------------------

REGIONS = np.array(["north", "south", "east", "west"])
REGION_P = [0.30, 0.25, 0.25, 0.20]
# A few zip codes per region; the later ones are rare, which matters when
# Chapter 16 asks whether zip code, birth date, and so on identify a person.
ZIP_CODES = np.array([["01701", "01702", "01760", "01810", "01821", "01944"],
                      ["30301", "30305", "30318", "30342", "30350", "30360"],
                      ["21201", "21210", "21218", "21230", "21286", "21401"],
                      ["94301", "94303", "94306", "94040", "94087", "94558"]])
ZIP_P = [0.40, 0.25, 0.15, 0.10, 0.06, 0.04]
CHANNELS = np.array(["search", "social", "referral", "partner"])
CHANNEL_P = [0.40, 0.25, 0.20, 0.15]
FIRST_NAMES = np.array([
    "James", "Mary", "Robert", "Patricia", "John", "Jennifer", "Michael",
    "Linda", "David", "Elizabeth", "William", "Barbara", "Richard", "Susan",
    "Joseph", "Jessica", "Thomas", "Sarah", "Daniel", "Karen", "Wei", "Mei",
    "Arjun", "Priya", "Kwame", "Amara", "Omar", "Fatima", "Hiroshi", "Yuki",
    "José", "María", "Zoë", "Renée", "André", "Inés", "Chloé", "Björn",
    "Ana", "Luis"])
LAST_NAMES = np.array([
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia", "Miller",
    "Davis", "Wilson", "Anderson", "Taylor", "Thomas", "Moore", "Martin",
    "Lee", "Walker", "Hall", "Young", "King", "Wright", "Chen", "Wang",
    "Patel", "Singh", "Kim", "Nguyen", "Okafor", "Mensah", "Haddad", "Tanaka",
    "Peña", "Muñoz", "Müller", "Gómez", "Lefèvre", "Østergaard", "Rodríguez",
    "Hernández", "Lopez", "Clark"])
EMAIL_DOMAINS = np.array(["example.com", "example.net", "example.org", "mail.example"])

# Signups arrive as a Poisson process whose daily rate is the product of a
# trend, a weekly pattern, a holiday season, and one promotion week.
SIGNUP_BASE_RATE = 3.6     # expected signups per day at launch
SIGNUP_GROWTH = 0.21       # growth per year, on the log scale
SIGNUP_WEEKDAY = np.array([0.90, 0.88, 0.90, 0.95, 1.05, 1.30, 1.25])  # Mon..Sun
HOLIDAY_PEAK_DAY = 340     # day of the year (about December 6)
HOLIDAY_WIDTH = 16         # days (one standard deviation of the bump)
HOLIDAY_LIFT = 0.6         # the rate rises by 60 percent at the peak
PROMO_START = np.datetime64("2023-09-11")
PROMO_DAYS = 7 * DAY
PROMO_LIFT = 3.0           # signups triple during the promotion week

# Subscriptions ----------------------------------------------------------------

PLANS = np.array(["basic", "standard", "premium"])
PLAN_P = [0.35, 0.45, 0.20]
PLAN_PRICE = np.array([30.0, 55.0, 80.0])  # add-ons come on top
CONTRACTS = np.array(["month-to-month", "one-year", "two-year"])
PAYMENTS = np.array(["electronic", "mailed_check", "bank_transfer", "credit_card"])
PAYMENT_P = [0.35, 0.25, 0.20, 0.20]

# The true model of churn: each month, an active customer cancels with
# probability sigmoid(z), where z is a sum of these terms (see
# cancel_probability). It mirrors make_churn in tinyml, on a monthly scale.
HAZARD = {
    "intercept": -2.1,
    "locked_in": -2.0,     # inside a one- or two-year contract term
    "tenure": -0.02,       # per month of tenure
    "charge": 0.02,        # per dollar of monthly charge above $60
    "tickets": 0.4,        # per support ticket in the previous 3 months
    "electronic": 0.5,     # pays by the "electronic" method
    "age": -0.01,          # per year of age above 45
}
# The regional price change, the true effect behind Chapter 13's
# difference-in-differences. From this date, west customers pay this much
# more each month, and their cancellation logit rises by PRICE_CHANGE_LOGIT.
# That term is the price change's only effect on churn.
PRICE_CHANGE_DATE = np.datetime64("2025-07-01")
PRICE_CHANGE_REGION = "west"
PRICE_CHANGE_AMOUNT = 4.0
PRICE_CHANGE_LOGIT = 0.5

# Support tickets and usage ----------------------------------------------------

TICKET_CATEGORIES = np.array(["billing", "technical", "account", "cancellation"])
TICKET_CATEGORY_P = [0.30, 0.42, 0.23, 0.05]
CANCEL_TICKET_P = 0.7      # share of cancellations preceded by a ticket
RESOLVE_HOURS = np.array([6.0, 20.0, 4.0, 2.0])  # median hours, by category
TICKET_TEMPLATES = {
    "billing": ["charged twice this month", "why did my bill go up",
                "billed after i canceled?", "need a refund for last month",
                "payment failed but the money left my account",
                "promo code didnt apply", "wrong amount on my invoice"],
    "technical": ["app keeps crashing on my {device}",
                  "video buffering every few minutes on {device}",
                  "no sound on {device}", "cant log in on my {device}",
                  "subtitles out of sync", "picture is blurry on fast wifi",
                  "{device} app freezes at the start screen"],
    "account": ["how do i change my email", "need to reset my password",
                "add a profile for my kids", "update my credit card",
                "change my plan to {plan}", "someone else is using my account"],
    "cancellation": ["i want to cancel", "how do i cancel my subscription",
                     "please cancel my account", "too expensive, want to cancel",
                     "cancel at the end of the month",
                     "not watching enough, cancel please"],
}
DEVICES = np.array(["tv", "phone", "tablet", "laptop", "game console", "smart tv"])
ENDINGS = np.array(["", "", ".", "!", "??", "!!", " thanks", " pls help"])
OUTAGE_DATE = np.datetime64("2024-03-14")  # a service outage
OUTAGE_FACTOR = 0.3        # streaming falls to 30 percent of normal that day
HOURS_WEEKDAY = np.array([0.88, 0.85, 0.87, 0.92, 1.08, 1.25, 1.15])  # Mon..Sun


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def _month_index(dates):
    """Months since January 2020: 0 for January 2020, 71 for December 2025."""
    return (dates.astype("datetime64[M]") - np.datetime64("2020-01", "M")).astype(int)


def _weekday(dates):
    """0 for Monday through 6 for Sunday. Day 0, 1970-01-01, was a Thursday."""
    return (dates.astype(int) + 3) % 7


def _ascii(text):
    """Drops accents, as email addresses do: 'Zoë' becomes 'Zoe'."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


# Customers and their subscriptions --------------------------------------------

def signup_rate(days):
    """The expected number of signups on each day, a datetime64[D] array."""
    years = (days - START).astype(float) / 365.25
    trend = SIGNUP_BASE_RATE * np.exp(SIGNUP_GROWTH * years)
    day_of_year = (days - days.astype("datetime64[Y]")).astype(int)
    # Distance to the peak, measured around the calendar so that late
    # December and early January are close.
    gap = (day_of_year - HOLIDAY_PEAK_DAY + 182) % 365 - 182
    season = 1 + HOLIDAY_LIFT * np.exp(-0.5 * (gap / HOLIDAY_WIDTH) ** 2)
    in_promo = (days >= PROMO_START) & (days < PROMO_START + PROMO_DAYS)
    promo = np.where(in_promo, PROMO_LIFT, 1.0)
    return trend * SIGNUP_WEEKDAY[_weekday(days)] * season * promo


def _make_customers(rng):
    """Draws each day's signups, then each new customer's attributes."""
    days = np.arange(START, END + DAY)
    signup = np.repeat(days, rng.poisson(signup_rate(days)))
    n = len(signup)
    first = rng.choice(FIRST_NAMES, n)
    last = rng.choice(LAST_NAMES, n)
    region_index = rng.choice(4, n, p=REGION_P)
    age = np.clip(np.round(rng.normal(45, 15, n)), 18, 90)
    # A birth date that makes the customer exactly `age` years old at signup.
    days_old = (age * 365.25 + rng.uniform(0, 365, n)).astype(int) * DAY
    return Table(
        customer_id=np.array([f"C{i:06d}" for i in range(1, n + 1)]),
        name=np.char.add(np.char.add(first, " "), last),
        email=_make_emails(rng, first, last),
        signup_date=signup,
        region=REGIONS[region_index],
        zip=ZIP_CODES[region_index, rng.choice(6, n, p=ZIP_P)],
        birth_date=signup - days_old,
        channel=rng.choice(CHANNELS, n, p=CHANNEL_P),
    )


def _make_emails(rng, first, last):
    """Builds an email address from each name, in one of four styles."""
    styles = rng.integers(0, 4, len(first))
    domains = rng.choice(EMAIL_DOMAINS, len(first))
    emails, seen = [], set()
    for i, (given, family, style, domain) in enumerate(zip(first, last, styles,
                                                           domains)):
        g, f = _ascii(given).lower(), _ascii(family).lower()
        local = [f"{g}.{f}", f"{g}{f}", f"{g[0]}{f}", f"{g}_{f}"][style]
        # Like real people, a later customer whose address is taken adds digits.
        if f"{local}@{domain}" in seen:
            local += str(i + 1)
        seen.add(f"{local}@{domain}")
        emails.append(f"{local}@{domain}")
    return np.array(emails)


def _make_subscriptions(rng, customers):
    """Chooses each customer's contract, plan, price, and payment method."""
    n = customers.num_rows
    days_old = (customers["signup_date"] - customers["birth_date"]).astype(int)
    # Older customers are more likely to sign long contracts, as in make_churn.
    long_bias = 0.6 * (np.floor(days_old / 365.25) - 45) / 15
    logits = np.column_stack([np.full(n, 0.9), 0.0 + 0.5 * long_bias,
                              -0.5 + long_bias])
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    contract = CONTRACTS[(rng.random(n)[:, None] > np.cumsum(probs, axis=1)).sum(1)]
    plan_index = rng.choice(3, n, p=PLAN_P)
    # The list price at signup: the plan's base price plus add-ons. Invoices
    # also carry the regional price change; this column doesn't.
    charge = np.round(PLAN_PRICE[plan_index] + rng.gamma(2.0, 4.0, n), 2)
    return Table(customer_id=customers["customer_id"], plan=PLANS[plan_index],
                 contract=contract, monthly_charge=charge,
                 payment_method=rng.choice(PAYMENTS, n, p=PAYMENT_P),
                 start_date=customers["signup_date"])


# The monthly simulation of churn and support tickets --------------------------

def cancel_probability(contract, tenure, charge, recent_tickets, payment, age,
                       price_increase=False):
    """The true probability that an active customer cancels this month.

    tenure is in whole months, charge is the list price, recent_tickets
    counts tickets in the previous three months, and price_increase is True
    for a west customer from PRICE_CHANGE_DATE on.
    """
    term = np.where(contract == "two-year", 24, 12)
    # Contract customers can leave freely only in a month when a term ends.
    locked_in = (contract != "month-to-month") & (tenure % term != 0)
    z = (HAZARD["intercept"]
         + HAZARD["locked_in"] * locked_in
         + HAZARD["tenure"] * tenure
         + HAZARD["charge"] * (charge - 60)
         + HAZARD["tickets"] * recent_tickets
         + HAZARD["electronic"] * (payment == "electronic")
         + HAZARD["age"] * (age - 45)
         + PRICE_CHANGE_LOGIT * price_increase)
    return _sigmoid(z)


def ticket_rate(charge, age, region):
    """Expected support tickets per month: make_churn's call rate, per month."""
    rate = (0.8 + 0.015 * (charge - 60) + 0.6 * (age >= 65)
            + 0.2 * (region == "south")) / 6
    return np.clip(rate, 0.01, None)


def _simulate_months(rng, customers, subs):
    """Steps through the 72 months.

    Returns the end dates, the monthly ticket counts, and the price change's
    true effect on the monthly cancellation probability of the west
    customers it affected (the average treatment effect on the treated).
    """
    n = customers.num_rows
    signup = customers["signup_date"]
    signup_month = _month_index(signup)
    age_at_signup = (signup - customers["birth_date"]).astype(int) / 365.25
    west = customers["region"] == PRICE_CHANGE_REGION
    end = np.full(n, np.datetime64("NaT", "D"), dtype="datetime64[D]")
    gone = np.zeros(n, dtype=bool)
    tickets = np.zeros((n, N_MONTHS), dtype=int)
    effects = []
    for t in range(N_MONTHS):
        tenure = t - signup_month
        age = np.floor(age_at_signup + tenure / 12)
        # Customers who joined before this month can cancel during it.
        at_risk = (tenure >= 1) & ~gone
        covariates = (subs["contract"], tenure, subs["monthly_charge"],
                      tickets[:, max(t - 3, 0):t].sum(axis=1), subs["payment_method"],
                      age)
        raised = west & (MONTH_START[t] >= PRICE_CHANGE_DATE)
        p = cancel_probability(*covariates, price_increase=raised)
        if raised.any():
            # Both potential outcomes are known here: with and without the rise.
            p_without = cancel_probability(*covariates, price_increase=False)
            effects.extend((p - p_without)[raised & at_risk])
        cancels = at_risk & (rng.random(n) < p)
        # A cancellation takes effect on a day from the 2nd to the month's end,
        # so the customer is active for at least the 1st of the month.
        offset = rng.integers(1, DAYS_IN_MONTH[t], n)
        end[cancels] = MONTH_START[t] + offset[cancels] * DAY
        gone |= cancels
        # Everyone active at some point this month may open tickets.
        present = (tenure >= 0) & (~gone | cancels)
        rate = ticket_rate(subs["monthly_charge"], age, customers["region"])
        tickets[present, t] = rng.poisson(rate[present])
    return end, tickets, float(np.mean(effects)), len(effects)


# Invoices, tickets, usage, and the daily summary ------------------------------

def _active_months(customers, end):
    """Returns (customer row, month) for every month a customer was active."""
    first = _month_index(customers["signup_date"])
    last = np.where(np.isnat(end), N_MONTHS - 1, _month_index(end))
    months = np.arange(N_MONTHS)
    return np.nonzero((months >= first[:, None]) & (months <= last[:, None]))


def _make_invoices(rng, customers, subs, rows, months):
    """One invoice per billed month, with its payment date."""
    signup = customers["signup_date"][rows]
    end = subs["end_date"][rows]
    # The first month is a free trial, so billing starts the next month, on
    # the signup day of the month (or the 28th, if that is earlier).
    day = np.minimum(signup - signup.astype("datetime64[M]"), 27 * DAY)
    date = MONTH_START[months] + day
    keep = (months > _month_index(signup)) & (np.isnat(end) | (date < end))
    rows, date = rows[keep], date[keep]
    raised = ((customers["region"][rows] == PRICE_CHANGE_REGION)
              & (date >= PRICE_CHANGE_DATE))
    amount = subs["monthly_charge"][rows] + PRICE_CHANGE_AMOUNT * raised
    # Payment delay depends on the method; a few invoices are paid late, and
    # a few never. Payments not made by the snapshot date are missing (NaT).
    method = subs["payment_method"][rows]
    m = len(rows)
    delay = np.select([method == "bank_transfer", method == "mailed_check"],
                      [rng.integers(1, 4, m), rng.integers(4, 15, m)], 0)
    delay += np.where(rng.random(m) < 0.04, rng.integers(15, 60, m), 0)
    paid = date + delay * DAY
    unpaid = (rng.random(m) < 0.01) | (paid > END)
    paid[unpaid] = np.datetime64("NaT", "D")
    order = np.lexsort((rows, date))
    return Table(invoice_id=np.array([f"I{i:07d}" for i in range(1, m + 1)]),
                 customer_id=customers["customer_id"][rows][order],
                 invoice_date=date[order], amount=np.round(amount[order], 2),
                 paid_date=paid[order])


def _make_tickets(rng, customers, subs, counts):
    """Turns the monthly ticket counts into dated tickets, and adds the
    cancellation tickets that precede churn."""
    # Expand the counts to one entry per ticket.
    rows, months = np.nonzero(counts)
    reps = counts[rows, months]
    rows, months = np.repeat(rows, reps), np.repeat(months, reps)
    end = subs["end_date"][rows]
    # Each ticket opens on a random day when the customer was active.
    first = np.maximum(MONTH_START[months], customers["signup_date"][rows])
    last = np.minimum(MONTH_START[months + 1], np.where(np.isnat(end), SNAPSHOT, end))
    span = (last - first).astype(int)
    opened = first + (rng.random(len(rows)) * span).astype(int) * DAY
    category = rng.choice(4, len(rows), p=TICKET_CATEGORY_P)
    # Most customers who cancel open a cancellation ticket in the days before,
    # a leakage trap for Chapter 15: these tickets are a result of churning.
    quits = np.flatnonzero(~np.isnat(subs["end_date"]))
    quits = quits[rng.random(len(quits)) < CANCEL_TICKET_P]
    days_before = rng.integers(1, 15, len(quits)) * DAY
    before = np.maximum(subs["end_date"][quits] - days_before,
                        customers["signup_date"][quits])
    rows = np.r_[rows, quits]
    opened = np.r_[opened, before]
    category = np.r_[category, np.full(len(quits), 3)]
    order = np.lexsort((rows, opened))
    rows, opened, category = rows[order], opened[order], category[order]
    hours = rng.lognormal(np.log(RESOLVE_HOURS[category]), 0.8)
    return Table(ticket_id=np.array([f"T{i:06d}" for i in range(1, len(rows) + 1)]),
                 customer_id=customers["customer_id"][rows], opened=opened,
                 category=TICKET_CATEGORIES[category],
                 hours_to_resolve=np.round(hours, 1),
                 text=_ticket_text(rng, category, subs["plan"][rows]))


def _ticket_text(rng, category, plan):
    """Short free text from templates, with variety and a few typos."""
    n = len(category)
    pick, device = rng.random(n), rng.choice(DEVICES, n)
    ending, capital = rng.choice(ENDINGS, n), rng.random(n) < 0.4
    typo, where = rng.random(n) < 0.08, rng.random(n)
    texts = []
    for i in range(n):
        options = TICKET_TEMPLATES[TICKET_CATEGORIES[category[i]]]
        text = options[int(pick[i] * len(options))]
        text = text.format(device=device[i], plan=plan[i]) + ending[i]
        if typo[i]:
            # Swap two neighboring letters, a common slip on a phone keyboard.
            j = int(where[i] * (len(text) - 1))
            text = text[:j] + text[j + 1] + text[j] + text[j + 2:]
        texts.append(text.capitalize() if capital[i] else text)
    return np.array(texts)


def _make_usage(rng, customers, subs, rows, months):
    """Streaming hours for every month a customer was active."""
    # Each customer has a typical number of hours a month; premium plans,
    # with more screens, stream more.
    plan = subs["plan"]
    plan_factor = np.select([plan == "basic", plan == "premium"], [0.8, 1.25], 1.0)
    typical = rng.gamma(2.0, 15.0, customers.num_rows) * plan_factor
    start, stop = MONTH_START[months], MONTH_START[months + 1]
    end = subs["end_date"][rows]
    first = np.maximum(start, customers["signup_date"][rows])
    last = np.minimum(stop, np.where(np.isnat(end), stop, end))
    active_share = (last - first).astype(int) / DAYS_IN_MONTH[months]
    # Viewing falls in the months before a customer cancels.
    to_end = np.where(np.isnat(end), 99, _month_index(end) - months)
    decline = np.select([to_end == 0, to_end == 1, to_end == 2], [0.5, 0.6, 0.8], 1.0)
    season = 1 + 0.12 * np.cos(2 * np.pi * (months % 12) / 12)  # peak in January
    trend = 1 + 0.04 * months / 12
    hours = (typical[rows] * active_share * decline * season * trend
             * rng.gamma(10.0, 0.1, len(rows)))
    return Table(customer_id=customers["customer_id"][rows], month=start,
                 hours=np.round(hours, 1))


def _make_daily(rng, customers, subs, usage):
    """Company-wide daily counts, and hours streamed, consistent with the rest."""
    days = np.arange(START, END + DAY)
    signups = np.bincount((customers["signup_date"] - START).astype(int),
                          minlength=len(days))
    ended = subs["end_date"][~np.isnat(subs["end_date"])]
    cancellations = np.bincount((ended - START).astype(int), minlength=len(days))
    active = np.cumsum(signups) - np.cumsum(cancellations)  # at the end of each day
    # Spread each month's streaming hours (from the usage table) over its
    # days in proportion to a daily weight, so the two tables agree. A month's
    # total doesn't depend on its length, so a 28-day February gets more hours
    # per day than a 31-day month (Appendix C, Section C.9).
    month_of_year = days.astype("datetime64[M]").astype(int) % 12 + 1
    day_of_month = (days - days.astype("datetime64[M]")).astype(int) + 1
    holiday = (((month_of_year == 12) & np.isin(day_of_month, [24, 25, 31]))
               | ((month_of_year == 1) & (day_of_month == 1)))
    outage = np.where(days == OUTAGE_DATE, OUTAGE_FACTOR, 1.0)
    weight = (np.maximum(active, 1) * HOURS_WEEKDAY[_weekday(days)]
              * np.where(holiday, 1.3, 1.0) * outage
              * rng.lognormal(0, 0.04, len(days)))
    month = _month_index(days)
    monthly_hours = np.bincount(_month_index(usage["month"]), weights=usage["hours"],
                                minlength=N_MONTHS)
    hours = monthly_hours[month] * weight / np.bincount(month, weights=weight)[month]
    return Table(date=days, signups=signups, cancellations=cancellations,
                 active=active, hours_streamed=np.round(hours, 1))


def make_company(seed=0, return_truth=False):
    """Simulates the company's records from 2020-01-01 to 2025-12-31.

    Returns a dict of Tables: customers, subscriptions, invoices, tickets,
    usage, and daily. See Appendix C for each table's columns and the true
    model behind them. With return_truth=True, returns (tables, truth), where
    truth holds the price change's true effect on the monthly cancellation
    probability of the west customers at risk after it.
    """
    rng = np.random.default_rng(seed)
    customers = _make_customers(rng)
    subs = _make_subscriptions(rng, customers)
    end, ticket_counts, att, exposed = _simulate_months(rng, customers, subs)
    subs["end_date"] = end
    rows, months = _active_months(customers, end)
    invoices = _make_invoices(rng, customers, subs, rows, months)
    tickets = _make_tickets(rng, customers, subs, ticket_counts)
    usage = _make_usage(rng, customers, subs, rows, months)
    daily = _make_daily(rng, customers, subs, usage)
    tables = {"customers": customers, "subscriptions": subs, "invoices": invoices,
              "tickets": tickets, "usage": usage, "daily": daily}
    if not return_truth:
        return tables
    return tables, {"price_change_att": att, "price_change_customer_months": exposed,
                    "price_change_logit": PRICE_CHANGE_LOGIT}


# Chapter 12: the recommendations experiment -----------------------------------

DEVICE_TYPES = np.array(["tv", "mobile", "web", "console"])
DEVICE_P = [0.45, 0.30, 0.15, 0.10]
DEVICE_HOURS = np.array([1.2, 0.7, 0.9, 1.3])  # multiplies typical weekly hours
# The true effects of the new recommendations row: the relative lift in mean
# weekly hours, larger at first and fading (a novelty effect), and the lift
# in the probability of upgrading to premium, in absolute terms.
EXPERIMENT_HOURS_LIFT = (0.10, 0.06, 0.04, 0.03)  # weeks 1 to 4
EXPERIMENT_UPGRADE_LIFT = 0.006
# With srm=True, a logging bug loses this share of the treatment users who
# streamed less than SRM_HOURS in week 1: a sample ratio mismatch.
SRM_DROP_SHARE = 0.4
SRM_HOURS = 2.0


def make_experiment(n=20000, seed=0, srm=False):
    """Simulates an A/B test of a new recommendations row on existing users.

    Each user is assigned to control or treatment with probability 1/2. The
    table has the user's streaming hours in the four weeks before the test
    (pre_hours), the hours in each test week, and whether they upgraded to
    the premium plan (1) or not (0).
    """
    rng = np.random.default_rng(seed)
    treated = rng.random(n) < 0.5
    device_index = rng.choice(4, n, p=DEVICE_P)
    # A user's typical weekly hours drive both the pre-period and the
    # outcomes, which is why adjusting for pre_hours (CUPED) helps so much.
    typical = rng.gamma(2.0, 3.0, n) * DEVICE_HOURS[device_index]
    pre_hours = typical * rng.gamma(4 * 6.0, 1 / 6.0, n)  # four noisy weeks
    weeks = {}
    for week, lift in enumerate(EXPERIMENT_HOURS_LIFT, start=1):
        noise = rng.gamma(6.0, 1 / 6.0, n)  # mean 1, so the lift is relative
        weeks[f"hours_week{week}"] = np.round(typical * (1 + lift * treated) * noise, 1)
    # Heavier viewers upgrade more often; the base probability stays below 0.12.
    base = 0.02 + 0.10 * typical / (typical + 20)
    upgraded = rng.random(n) < base + EXPERIMENT_UPGRADE_LIFT * treated
    table = Table(user_id=np.array([f"U{i:06d}" for i in range(1, n + 1)]),
                  variant=np.where(treated, "treatment", "control"),
                  region=rng.choice(REGIONS, n, p=REGION_P),
                  device=DEVICE_TYPES[device_index],
                  pre_hours=np.round(pre_hours, 1), **weeks,
                  upgraded=upgraded.astype(int))
    if srm:
        lost = (treated & (table["hours_week1"] < SRM_HOURS)
                & (rng.random(n) < SRM_DROP_SHARE))
        table = table.where(~lost)
    return table


# Chapter 13: the retention-offer study ----------------------------------------

RETENTION_DATE = np.datetime64("2025-03-31")  # the date of the at-risk snapshot
# The offer's true effect on the logit of 90-day churn, and the true model
# the company used to choose who got an offer. It targets risky customers.
OFFER_EFFECT_LOGIT = -0.8
PROPENSITY = {"intercept": -2.2, "month_to_month": 1.8, "support_calls": 0.5,
              "tenure": -0.03, "electronic": 0.6}


def make_retention_study(n=6000, seed=0):
    """Simulates retention offers made to at-risk customers on RETENTION_DATE.

    Returns (table, truth). Offers went mostly to customers likely to churn,
    so a naive comparison makes the offer look harmful. Every confounder is
    a column of the table, so adjusting for them can recover the truth.
    Both potential outcomes are simulated for every customer; truth holds
    them, the true average effects, and the true propensity model.
    """
    rng = np.random.default_rng(seed)
    # The covariates are drawn as in tinyml's make_churn.
    age = np.clip(np.round(rng.normal(45, 15, n)), 18, 90)
    long_bias = 0.6 * (age - 45) / 15
    logits = np.column_stack([np.full(n, 0.68), 0.3 + 0.5 * long_bias, long_bias])
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    contract_index = (rng.random(n)[:, None] > np.cumsum(probs, axis=1)).sum(axis=1)
    contract = CONTRACTS[contract_index]
    mean_tenure = np.array([14.0, 30.0, 45.0])[contract_index]
    tenure = np.clip(np.round(rng.exponential(mean_tenure)), 1, 72)
    payment = rng.choice(PAYMENTS, n, p=PAYMENT_P)
    region = rng.choice(REGIONS, n, p=REGION_P)
    monthly = np.round(20 + 80 * rng.beta(2.0, 2.5, n), 2)
    calls = rng.poisson(np.clip(0.8 + 0.015 * (monthly - 60) + 0.6 * (age >= 65)
                                + 0.2 * (region == "south"), 0.05, None))
    # Who got an offer: the true propensity score.
    e = _sigmoid(PROPENSITY["intercept"]
                 + PROPENSITY["month_to_month"] * (contract == "month-to-month")
                 + PROPENSITY["support_calls"] * calls
                 + PROPENSITY["tenure"] * tenure
                 + PROPENSITY["electronic"] * (payment == "electronic"))
    offer = rng.random(n) < e
    # 90-day churn without an offer and with one. Sharing one uniform draw
    # per customer means an offer can prevent churn but never cause it.
    z = (-1.6 + 1.5 * (contract == "month-to-month") + 0.3 * (contract == "one-year")
         - 0.045 * tenure + 0.03 * (monthly - 60) + 0.35 * calls
         + 0.5 * (payment == "electronic") - 0.01 * (age - 45))
    p0, p1 = _sigmoid(z), _sigmoid(z + OFFER_EFFECT_LOGIT)
    u = rng.random(n)
    y0, y1 = (u < p0).astype(int), (u < p1).astype(int)
    table = Table(customer_id=np.array([f"R{i:05d}" for i in range(1, n + 1)]),
                  tenure_months=tenure, monthly_charges=monthly, contract=contract,
                  support_calls=calls.astype(float), payment_method=payment,
                  age=age, region=region, offer=offer.astype(int),
                  churned_90d=np.where(offer, y1, y0))
    truth = {"ate": float(np.mean(p1 - p0)), "att": float(np.mean((p1 - p0)[offer])),
             "ate_sample": float(np.mean(y1 - y0)),
             "att_sample": float(np.mean((y1 - y0)[offer])),
             "offer_effect_logit": OFFER_EFFECT_LOGIT,
             "propensity_coef": dict(PROPENSITY), "propensity": e,
             "churned_if_offered": y1, "churned_if_not_offered": y0}
    return table, truth


# Chapters 4 and 6: messy raw exports ------------------------------------------

REGION_SPELLINGS = {"north": ["North", " north", "N", "NORTH", "north "],
                    "south": ["South", "south ", "S", "SOUTH", " South"],
                    "east": ["East", " east", "E", "EAST", "east."],
                    "west": ["West", "west ", "W", "WEST", " West"]}
MISSING_TOKENS = ["", "N/A", "unknown", "-"]
NICKNAMES = {"Robert": "Bob", "William": "Bill", "Elizabeth": "Liz",
             "Michael": "Mike", "Jennifer": "Jen", "Richard": "Rick",
             "Joseph": "Joe", "Thomas": "Tom", "Daniel": "Dan", "Patricia": "Pat"}
MONTH_ABBR = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
              "Oct", "Nov", "Dec"]


def _messy_date(date, style):
    """Writes a date as 2024-03-05, as 03/05/2024 (US order), or as 5 Mar 2024."""
    y, m, d = str(date).split("-")
    written = [f"{y}-{m}-{d}", f"{m}/{d}/{y}", f"{int(d)} {MONTH_ABBR[int(m) - 1]} {y}"]
    return written[style]


def _misspell(rng, name):
    """A plausible variant of a name: a nickname, a typo, capitals, or reordering."""
    first, last = name.split(" ", 1)
    kind = rng.integers(0, 4)
    if kind == 0 and first in NICKNAMES:
        return f"{NICKNAMES[first]} {last}"
    if kind <= 1:
        j = rng.integers(1, len(last) - 1)
        return f"{first} {last[:j]}{last[j + 1]}{last[j]}{last[j + 2:]}"
    if kind == 2:
        return f"{_ascii(first)}  {_ascii(last)}".upper()
    return f"{last}, {first}"


def _maybe(rng, share, value, otherwise):
    """Returns value with probability share, and otherwise the other value."""
    return value if rng.random() < share else otherwise


def write_raw_exports(folder, seed=0, company=None, n=500):
    """Writes deliberately messy files about n of the company's customers.

    The files are customers_export.csv (UTF-8, with mixed formats and
    duplicate customers), partner_signups_latin1.csv (Latin-1 encoded),
    tickets.jsonl (nested JSON, one object per line), and plans.json. Pass
    company, the result of make_company(seed), to avoid regenerating it.
    Returns a dict with the file paths and the truth, including which
    records are duplicates of the same customer.
    """
    rng = np.random.default_rng(seed)
    company = make_company(seed) if company is None else company
    os.makedirs(folder, exist_ok=True)
    people = company["customers"].join(company["subscriptions"], on="customer_id")
    people = people.take(np.sort(rng.choice(people.num_rows, n, replace=False)))
    # The export's total_paid is the total invoiced, whether paid or not.
    billed = company["invoices"].group("customer_id", total=("amount", "sum"))
    people = people.join(billed, on="customer_id", how="left")

    records = []
    for person in people.rows():
        style = rng.integers(0, 3)
        region = _maybe(rng, 0.3, rng.choice(REGION_SPELLINGS[person["region"]]),
                        _maybe(rng, 0.05, rng.choice(MISSING_TOKENS), person["region"]))
        # A spreadsheet drops the leading zero of a zip code it reads as a number.
        zip_code = _maybe(rng, 0.3, person["zip"].lstrip("0"),
                          _maybe(rng, 0.04, rng.choice(MISSING_TOKENS), person["zip"]))
        total = person["total"]
        records.append({
            "customer_id": person["customer_id"], "name": person["name"],
            "email": person["email"],
            "signup_date": _messy_date(person["signup_date"], style),
            "region": region, "zip": zip_code,
            "birth_date": _maybe(rng, 0.08, rng.choice(MISSING_TOKENS),
                                 _messy_date(person["birth_date"], style)),
            "plan": _maybe(rng, 0.2, person["plan"].capitalize(), person["plan"]),
            "monthly_charge": f"${person['monthly_charge']:.2f}",
            "total_paid": ("" if np.isnan(total) else
                           _maybe(rng, 0.7, f"${total:,.2f}", f"{total:.2f}"))})
    # Fuzzy duplicates: the same customer entered again under a new id, with
    # the name, and sometimes the email, written a little differently. Every
    # other field is copied unchanged.
    true_duplicates = []
    for j in rng.choice(n, 25, replace=False):
        copy = dict(records[j], customer_id=f"C9{rng.integers(0, 99999):05d}",
                    name=_misspell(rng, records[j]["name"]))
        copy["email"] = _maybe(rng, 0.5, copy["email"].upper(), copy["email"])
        records.append(copy)
        true_duplicates.append((records[j]["customer_id"], copy["customer_id"]))
    # Exact duplicates: rows exported twice.
    exact = [records[j]["customer_id"] for j in rng.choice(n, 8, replace=False)]
    records += [dict(r) for r in records if r["customer_id"] in exact]
    records = [records[j] for j in rng.permutation(len(records))]
    paths = {"customers": os.path.join(folder, "customers_export.csv")}
    with open(paths["customers"], "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    # A partner's export, in Latin-1 with semicolons and day.month.year dates.
    partner = people.where(people["channel"] == "partner")
    paths["partner"] = os.path.join(folder, "partner_signups_latin1.csv")
    with open(paths["partner"], "w", newline="", encoding="latin-1") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["partner_ref", "full_name", "signup", "email"])
        for k, person in enumerate(partner.rows(), start=1):
            y, m, d = str(person["signup_date"]).split("-")
            writer.writerow([f"P-{k:04d}", person["name"], f"{d}.{m}.{y}",
                             person["email"]])

    # Support tickets as nested JSON, with some parts missing.
    tickets = company["tickets"].join(people.select("customer_id", "region"),
                                      on="customer_id")
    paths["tickets"] = os.path.join(folder, "tickets.jsonl")
    # The csv module ends every line with \r\n, but this file and plans.json
    # are written in text mode, so they get the operating system's line ending.
    with open(paths["tickets"], "w", encoding="utf-8") as f:
        for t in tickets.rows():
            second = int(rng.integers(8 * 3600, 23 * 3600))
            clock = f"{second // 3600:02d}:{second // 60 % 60:02d}:{second % 60:02d}"
            record = {"id": t["ticket_id"],
                      "customer": {"id": t["customer_id"], "region": t["region"]},
                      "opened": f"{t['opened']}T{clock}Z",
                      "tags": [t["category"]] + _maybe(rng, 0.1, ["urgent"], []),
                      "text": t["text"],
                      "resolution": _maybe(rng, 0.05, None,
                                           {"hours": t["hours_to_resolve"]})}
            if rng.random() < 0.1:
                del record["tags"]
            if rng.random() < 0.05:
                del record["customer"]["region"]
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    paths["plans"] = os.path.join(folder, "plans.json")
    plans = {"currency": "USD",
             "plans": [{"name": str(p), "price": float(price), "screens": screens}
                       for p, price, screens in zip(PLANS, PLAN_PRICE, [1, 2, 4])],
             "price_changes": [{"region": PRICE_CHANGE_REGION,
                                "effective": str(PRICE_CHANGE_DATE),
                                "amount": PRICE_CHANGE_AMOUNT}]}
    with open(paths["plans"], "w", encoding="utf-8") as f:
        json.dump(plans, f, indent=2)
    return {"files": paths,
            "rows": {"customers": len(records), "partner": partner.num_rows,
                     "tickets": tickets.num_rows},
            "true_duplicates": true_duplicates, "exact_duplicates": sorted(exact),
            "date_formats": ["%Y-%m-%d", "%m/%d/%Y", "%d %b %Y"],
            "partner_encoding": "latin-1", "partner_date_format": "%d.%m.%Y"}


# Chapter 4: the company's web API ---------------------------------------------

def _json_value(value):
    """Makes a value JSON-ready: dates become ISO strings, NaN becomes null."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def serve_company_api(tables, port=0, retry_after=1):
    """Serves the company's customers and tickets as a paginated JSON API.

    The endpoints are /customers?page=N&per_page=M and
    /tickets?since=YYYY-MM-DD&page=N&per_page=M, with per_page at most 500.
    Each response holds "data" (a list of rows), "page", "per_page",
    "total", and "next_page" (null on the last page). So that clients must
    handle errors, every 7th request gets 429 (too many requests) with a
    Retry-After header, and every 11th gets 503 (service unavailable).
    Returns (server, base_url); server.shutdown() stops the server.
    """
    counter, lock = itertools.count(1), threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            with lock:  # requests arrive on several threads at once
                number = next(counter)
            if number % 7 == 0:
                return self._send(429, {"error": "rate limit exceeded"},
                                  {"Retry-After": str(retry_after)})
            if number % 11 == 0:
                return self._send(503, {"error": "service unavailable"})
            url = urllib.parse.urlparse(self.path)
            query = dict(urllib.parse.parse_qsl(url.query))
            if url.path not in ("/customers", "/tickets"):
                return self._send(404, {"error": f"no endpoint {url.path}"})
            table = tables[url.path[1:]]
            try:
                page = int(query.get("page", 1))
                per_page = int(query.get("per_page", 100))
                if url.path == "/tickets":
                    since = np.datetime64(query.get("since", "1900-01-01"), "D")
                    table = table.where(table["opened"] >= since)
                if page < 1 or not 1 <= per_page <= 500:
                    raise ValueError
            except ValueError:
                return self._send(400, {"error": "bad page, per_page, or since"})
            first = (page - 1) * per_page
            rows = table.take(np.arange(first, min(first + per_page, table.num_rows)))
            data = [{k: _json_value(v) for k, v in row.items()} for row in rows.rows()]
            more = first + per_page < table.num_rows
            self._send(200, {"data": data, "page": page, "per_page": per_page,
                             "total": table.num_rows,
                             "next_page": page + 1 if more else None})

        def _send(self, status, body, headers=None):
            content = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass  # keep the console quiet

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"
