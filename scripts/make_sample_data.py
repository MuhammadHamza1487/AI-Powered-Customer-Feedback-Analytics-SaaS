"""Regenerate sample_data/reviews.csv: synthetic reviews for a fictional shop."""
import csv
import random
from datetime import date, timedelta
from pathlib import Path

PRODUCTS = ["Wireless Headphones", "Smart Watch", "Bluetooth Speaker", "Phone Case"]
# topic -> (positive, neutral, negative) sentences
TOPICS = {
    "delivery": (
        ["Delivery was super fast, the parcel arrived a day early.",
         "Shipping was quick and the courier was polite.",
         "Arrived the next morning and the tracking updates were spot on."],
        ["Delivery took five days, which is what the site said.",
         "The parcel came on Thursday through the regular courier."],
        ["Delivery was two weeks late and nobody updated the tracking.",
         "The courier left my parcel in the rain and the box was soaked.",
         "Shipping took forever and the package was lost once."]),
    "battery": (
        ["Battery life is outstanding, it lasts three full days.",
         "The battery charges in under an hour and keeps going.",
         "I only charge it once a week, the battery is brilliant."],
        ["Battery lasts about a day with normal use.",
         "It charges over USB-C and needs roughly two hours."],
        ["The battery dies after two hours, completely useless.",
         "Battery drains overnight even when switched off.",
         "It stopped charging after a month and the battery is dead."]),
    "support": (
        ["Customer support replied in minutes and solved my problem.",
         "The support agent was patient and sent a replacement right away.",
         "Really helpful support team, they walked me through the setup."],
        ["I contacted support by email and they answered the question.",
         "Support asked for my order number and closed the ticket."],
        ["Customer support ignored my emails for ten days.",
         "The support agent was rude and hung up on me.",
         "I have been waiting on hold with support for an hour, shameful."]),
    "quality": (
        ["Build quality is superb and the material feels premium.",
         "Very sturdy, it survived several drops without a scratch.",
         "Beautiful design and the finish looks expensive."],
        ["The material is plastic and it weighs about what I expected.",
         "It comes in black and white, I ordered the black one."],
        ["It broke after three days, the plastic is cheap and flimsy.",
         "The hinge cracked in the first week, terrible build quality.",
         "Poor material, the coating is already peeling off."]),
    "price": (
        ["Fantastic value for money, cheaper than every competitor.",
         "Got it on discount and it is worth every penny.",
         "Great price for what you get, a real bargain."],
        ["The price is similar to other brands.",
         "I paid the normal price, no discount was available."],
        ["Way overpriced for such basic features.",
         "Not worth the money, I want a refund.",
         "They charged me twice and the refund still has not arrived."]),
}
OPENERS = [""] * 16 + ["Bought this for my partner. ", "Second order from this shop. ",
                         "Ordered one last month. ", "Picked this up for work. "]
CLOSERS = {
    "positive": ["", "", " Would buy again.", " Highly recommended!", " Very happy with it."],
    "neutral": ["", "", " That is all.", " No strong opinion so far."],
    "negative": ["", "", " Very disappointed.", " Avoid.", " I am returning it."],
}
RATINGS = {"positive": [4, 5, 5], "neutral": [3, 3, 4], "negative": [1, 1, 2]}
KINDS = ("positive", "neutral", "negative")


def main():
    rng = random.Random(7)
    start = date(2025, 1, 1)
    rows = []
    for _ in range(300):
        offset = rng.randrange(365)
        topic = rng.choice(list(TOPICS))
        weights = {"delivery": [35, 15, 50], "support": [40, 15, 45]}.get(topic, [60, 15, 25])
        if topic == "delivery" and offset >= 270:  # a story for the trend chart to show
            weights = [10, 10, 80]
        kind = rng.choices(range(3), weights)[0]
        name = KINDS[kind]
        rows.append([
            (start + timedelta(days=offset)).isoformat(), rng.choice(PRODUCTS),
            rng.choice(RATINGS[name]),
            rng.choice(OPENERS) + rng.choice(TOPICS[topic][kind]) + rng.choice(CLOSERS[name]),
        ])
    rows.sort()
    path = Path(__file__).resolve().parent.parent / "sample_data" / "reviews.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["date", "product", "rating", "review"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} reviews to {path}")


if __name__ == "__main__":
    main()
