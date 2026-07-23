import requests
import json
import time

url = "http://127.0.0.1:8000"
login = requests.post(url + "/auth/login", json={"email":"admin@example.com","password":"admin@123"}, timeout=10)
token = login.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}

query = "How do step increases and annual salary increments work according to the handbook?"
print(f"Sending query: '{query}'...")

start = time.time()
res = requests.post(url + "/chat", headers=headers, json={"query": query}, timeout=90)
elapsed = time.time() - start

print(f"Response Status: {res.status_code} in {elapsed:.2f} seconds")
if res.ok:
    data = res.json()
    print('\n=== GENERATED ANSWER ===\n')
    print(data.get("answer"))
    print('\n=== SOURCES ===\n', data.get("sources"))
    print('=== PAGE NUMBERS ===\n', data.get("page_numbers"))
    print('=== CONFIDENCE ===\n', data.get("confidence"))
    print('=== LATENCY REPORT ===\n', json.dumps(data.get("metadata", {}).get("latency_report", {}), indent=2))
else:
    print('Error:', res.text)
