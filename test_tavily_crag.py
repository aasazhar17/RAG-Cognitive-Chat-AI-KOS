import requests
import json

url = "http://127.0.0.1:8000"
login = requests.post(url + "/auth/login", json={"email":"admin@example.com","password":"admin@123"}, timeout=10)
token = login.json()["access_token"]
headers = {"Authorization": f"Bearer {token}"}

query = "What is the latest status of Quantum Computing advancements in 2025?"
print(f"Sending web query to test CRAG + Tavily: '{query}'...")

res = requests.post(url + "/chat", headers=headers, json={"query": query}, timeout=90)
print('Response Status:', res.status_code)
if res.ok:
    data = res.json()
    print('\n=== GENERATED ANSWER ===\n')
    print(data.get("answer"))
    print('\n=== SOURCES ===\n', data.get("sources"))
    print('=== PAGE NUMBERS ===\n', data.get("page_numbers"))
    print('=== CONFIDENCE ===\n', data.get("confidence"))
    print('=== CACHE STATUS ===\n', data.get("cache_status"))
    print('=== LATENCY ===\n', data.get("response_time_ms"), 'ms')
else:
    print('Error:', res.text)
