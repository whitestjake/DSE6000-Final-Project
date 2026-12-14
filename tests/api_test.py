
import os
import requests

key = os.getenv("BLS_API_KEY")
print("Key found:", bool(key))

r = requests.post(
    "https://api.bls.gov/publicAPI/v2/timeseries/data/",
    json={
        "seriesid": ["CUUR0000SA0"],  # CPI-U, all items
        "startyear": "2024",
        "endyear": "2024",
        "registrationkey": key,
    },
)
data = r.json()
print("Status:", data["status"])
print("Messages:", data.get("message"))
