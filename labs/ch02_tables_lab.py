"""Chapter 2 lab: Listings 2.22, 2.23, 2.24, 2.25.

Generated from the chapter by tools/listings.py, so it matches the printed
code; regenerate it rather than editing it. Run it from the book's root
folder, so that figures are written to Figures/, for example:
    python "Instructor Materials/Labs/labs/ch02_tables_lab.py"
"""
import os
import sys

# Make tinyds, in the folder above this one, importable.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


# ---- Listing 2.22 ----
from tinyds.data import make_company

company = make_company(seed=0)
for name, table in company.items():
    print(f"{name:<14} {table.num_rows:>8,} rows  {', '.join(table.columns)}")
customers = company["customers"]
print(customers)
customers.show(5)


# ---- Listing 2.23 ----
year = customers["signup_date"].astype("datetime64[Y]").astype(int) + 1970
by_year = (customers.with_column("year", year)
           .group("year", signups=("customer_id", "size"),
                  first=("signup_date", "min"), last=("signup_date", "max")))
by_year.show()


# ---- Listing 2.24 ----
subs = company["subscriptions"]
joined = subs.join(customers.select("customer_id", "region", "channel"),
                   on="customer_id")
print(joined.num_rows, "rows;", joined.columns)
m2m = joined.with_column("m2m", (joined["contract"] == "month-to-month") * 1.0)
by_region = m2m.group("region", customers=("customer_id", "size"),
                      m2m_share=("m2m", "mean"))
by_region.sort("m2m_share", descending=True).show()


# ---- Listing 2.25 ----
by_plan = subs.group("plan", customers=("customer_id", "size"),
                     mean_charge=("monthly_charge", "mean"),
                     median_charge=("monthly_charge", "median"),
                     low=("monthly_charge", "min"), high=("monthly_charge", "max"),
                     cancelled=("end_date", "count"))
share = by_plan["cancelled"] / by_plan["customers"]
by_plan.with_column("cancelled_share", share).show()
