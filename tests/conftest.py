from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from faker import Faker

os.environ["SYNTH_API_TOKEN"] = "test-token"


@pytest.fixture(scope="session")
def people() -> pd.DataFrame:
    """2,000 invented people with known structure: salary depends on job, grade is determined by job,
    bonus is mostly 0, 3% of cities are missing, one job title appears exactly once."""
    rng = np.random.default_rng(3)
    fake = Faker("en_US")
    Faker.seed(3)
    n = 2000
    job = rng.choice(["analyst", "engineer", "manager", "director"], n, p=[0.4, 0.35, 0.2, 0.05]).astype(object)
    job[0] = "chief astronaut"                                   # a unique, identifying category
    base = pd.Series(job).map({"analyst": 60, "engineer": 90, "manager": 120, "director": 180, "chief astronaut": 400}).to_numpy()
    city = rng.choice(["Tampa", "Orlando", "Miami"], n).astype(object)
    city[rng.random(n) < 0.03] = None
    return pd.DataFrame({
        "customer_id": np.arange(5000, 5000 + n),
        "full_name": [fake.name() for _ in range(n)],
        "ssn": [fake.ssn() for _ in range(n)],
        "email": [fake.email() for _ in range(n)],
        "job": job,
        "grade": pd.Series(job).map({"analyst": 1, "engineer": 2, "manager": 3, "director": 4, "chief astronaut": 5}).to_numpy(),
        "salary": np.round(base * 1000 * rng.lognormal(0, 0.15, n), 2),
        "age": rng.integers(21, 65, n),
        "bonus": np.where(rng.random(n) < 0.8, 0, rng.integers(1, 50, n) * 1000),
        "city": city,
        "senior": np.where(base >= 120, "yes", "no"),
    })
