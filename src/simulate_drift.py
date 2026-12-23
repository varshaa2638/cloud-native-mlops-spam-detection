import csv
import random
import string
from datetime import datetime
from pathlib import Path

INCOMING_PATH = Path("data/incoming.csv")
N_MESSAGES = 200
random.seed(42)

COINS = ["BTC", "ETH", "USDT", "DOGE", "SOL"]

TEMPLATES = [
    "🚨 URGENT!! Your UPI KYC update is pending ⏳ Verify now at http://bit.ly/{code} or your account will be BLOCKED 🔒💸",
    "💰 Earn ₹{amount} daily with {coin} crypto trading!!! Join the airdrop now 🚀🚀 Claim: t.me/{code} 🎁",
    "Dear user, your KYC expires in {n} hrs ⏰ Update at https://kyc-{code}.xyz/verify?id={num} to avoid suspension ❗❗",
    "🎉 Congrats!!! You won {amount} {coin} tokens 🪙 Claim reward → www.{code}.top ✅ Only {n} slots left!!!",
    "⚠️ Bank alert: ₹{amount} debited. If not you, update UPI KYC at https://secure-{code}.in/{num} 📲 NOW!!!",
]


def code(k=6):
    return "".join(random.choices(string.ascii_lowercase + string.digits, k=k))


def make_message():
    return random.choice(TEMPLATES).format(
        code=code(),
        amount=random.randint(500, 99999),
        coin=random.choice(COINS),
        n=random.randint(2, 48),
        num=random.randint(100000, 999999),
    )


INCOMING_PATH.parent.mkdir(exist_ok=True)
new_file = not INCOMING_PATH.exists()

with open(INCOMING_PATH, "a", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    if new_file:
        writer.writerow(["timestamp", "message", "label"])
    for _ in range(N_MESSAGES):
        writer.writerow([datetime.now().isoformat(), make_message(), "spam"])

print(f"Added {N_MESSAGES} drifted messages to {INCOMING_PATH}")