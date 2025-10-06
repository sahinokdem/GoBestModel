import csv
import random
from datetime import timedelta

# === City / Company / Station lists ===
cities = [
    {"id": 4, "name": "Madrid"},
    {"id": 5, "name": "Paris"},
    {"id": 6, "name": "Rome"},
    {"id": 7, "name": "Berlin"},
    {"id": 8, "name": "London"},
    {"id": 9, "name": "Amsterdam"},
    {"id": 3, "name": "Ankara"},
    {"id": 1, "name": "Istanbul"},
    {"id": 10, "name": "Izmir"},
    {"id": 2, "name": "Munich"},
]

companies = [
    {"name": "British Airways", "mode": "Air"},
    {"name": "Renfe", "mode": "Train"},
    {"name": "Trenitalia", "mode": "Train"},
    {"name": "FlixBus", "mode": "Bus"},
    {"name": "Metro Turizm", "mode": "Bus"},
    {"name": "Turkish Airlines", "mode": "Air"},
    {"name": "Deutsche Bahn", "mode": "Train"},
    {"name": "Kamil Koç", "mode": "Bus"},
    {"name": "Air France", "mode": "Air"},
    {"name": "SNCF Voyages", "mode": "Train"},
]

stations = [
    {"name": "Madrid Barajas", "city": "Madrid", "mode": "Air"},
    {"name": "Paris Gare de Lyon", "city": "Paris", "mode": "Train"},
    {"name": "Esenler Bus Terminal", "city": "Istanbul", "mode": "Bus"},
    {"name": "Istanbul Airport", "city": "Istanbul", "mode": "Air"},
    {"name": "Berlin HBF", "city": "Berlin", "mode": "Train"},
    {"name": "Munich ZOB", "city": "Munich", "mode": "Bus"},
    {"name": "London Heathrow", "city": "London", "mode": "Air"},
    {"name": "Amsterdam Sloterdijk", "city": "Amsterdam", "mode": "Bus"},
    {"name": "Rome Termini", "city": "Rome", "mode": "Train"},
    {"name": "Izmir Otogar", "city": "Izmir", "mode": "Bus"},
]

# === Helper ===
def pick_station(city, mode):
    candidates = [s for s in stations if s["city"] == city and s["mode"].lower() == mode.lower()]
    if candidates:
        return random.choice(candidates)["name"]
    else:
        # fallback: any station of that mode
        mode_candidates = [s for s in stations if s["mode"].lower() == mode.lower()]
        return random.choice(mode_candidates)["name"] if mode_candidates else city + " Station"

def generate_dataset(filename, n_rows, start_id=1):
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "itinerary_id", "origin_city", "dest_city",
            "origin_station", "dest_station",
            "company_name", "company_mode",
            "total_price", "total_duration_min", "total_legs",
            "clicked", "booked"
        ])

        for i in range(start_id, start_id + n_rows):
            origin = random.choice(cities)["name"]
            dest = random.choice([c for c in cities if c["name"] != origin])["name"]
            company = random.choice(companies)
            company_name, company_mode = company["name"], company["mode"]

            origin_station = pick_station(origin, company_mode)
            dest_station = pick_station(dest, company_mode)

            price = round(random.uniform(30, 500), 2)
            duration = random.randint(60, 1200)  # minutes
            legs = random.choice([1, 1, 1, 2, 3])  # çoğunlukla 1

            # --- label logic ---
            clicked = 1 if (price < 200 or duration < 300) else 0
            booked = 1 if (clicked == 1 and price < 150 and duration < 240 and legs == 1) else 0

            # noise ekle
            if random.random() < 0.1:
                clicked = 1 - clicked
            if random.random() < 0.05:
                booked = 1 - booked

            writer.writerow([
                i, origin, dest,
                origin_station, dest_station,
                company_name, company_mode,
                price, duration, legs,
                clicked, booked
            ])

# === Generate files ===
generate_dataset("rerank_train.csv", 10000, start_id=1)
generate_dataset("rerank_test.csv", 2000, start_id=20001)

print("Datasets generated: rerank_train.csv (10k), rerank_test.csv (2k)")
