import requests
import time

BASE = 'http://127.0.0.1:8000'
headers = {
    'Authorization': 'Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ1c3ItbW9jay0zMDQ1NjcxNDY5IiwiZW1haWwiOiJ0ZXN0QGV4YW1wbGUuY29tIiwicm9sZSI6ImF1dGhlbnRpY2F0ZWQiLCJ1c2VyX21ldGFkYXRhIjp7Im5hbWUiOiJ0ZXN0In19.kY4aXsQ49uSLiTWd88uoYjDntbmPRTiL6G_UfxIhMZE',
    'Content-Type': 'application/json'
}
payload = {'query': "What is the company's mission?"}

print('START', time.time())
try:
    start = time.time()
    resp = requests.post(f'{BASE}/chat', json=payload, headers=headers, timeout=30)
    elapsed = time.time() - start
    print('STATUS', resp.status_code)
    print('ELAPSED', elapsed)
    print('TEXT', resp.text)
except Exception as exc:
    print('ERROR', repr(exc))
print('END', time.time())
