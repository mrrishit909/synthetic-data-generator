"""Build data/customers.csv: the demonstration table.

Census columns: UCI "Adult" data set (Becker & Kohavi, 1996; 32,561 rows of the 1994 US Census extract; CC BY 4.0),
https://archive.ics.uci.edu/dataset/2/adult . These are real, already-public, de-identified survey records.
PII columns (customer_id, full_name, ssn, phone, email): INVENTED here with Faker, to give the masking engine
something to find. They belong to no real person.
"""
from __future__ import annotations

import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from faker import Faker

URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
COLUMNS = ["age", "workclass", "fnlwgt", "education", "education_num", "marital_status", "occupation", "relationship",
           "race", "sex", "capital_gain", "capital_loss", "hours_per_week", "native_country", "income"]
OUT = Path(__file__).parent / "data" / "customers.csv"


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    cafile = "/etc/ssl/cert.pem" if Path("/etc/ssl/cert.pem").exists() else None
    with urllib.request.urlopen(URL, timeout=120, context=ssl.create_default_context(cafile=cafile)) as r:
        raw = zipfile.ZipFile(io.BytesIO(r.read())).read("adult.data").decode()
    df = pd.read_csv(io.StringIO(raw), names=COLUMNS, skipinitialspace=True, na_values="?")
    fake = Faker("en_US")
    Faker.seed(7)
    n = len(df)
    df.insert(0, "customer_id", range(100_001, 100_001 + n))
    df.insert(1, "full_name", [fake.name() for _ in range(n)])
    df.insert(2, "ssn", [fake.ssn() for _ in range(n)])
    df.insert(3, "phone", [fake.numerify("(###) 555-01##") for _ in range(n)])
    df.insert(4, "email", [fake.email() for _ in range(n)])
    df.to_csv(OUT, index=False)
    print(f"{OUT}: {n:,} rows x {df.shape[1]} columns; missing cells: {int(df.isna().sum().sum()):,}")


if __name__ == "__main__":
    main()
