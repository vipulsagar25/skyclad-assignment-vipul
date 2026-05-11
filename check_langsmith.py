"""
LangSmith Connection Diagnostic
Run: python check_langsmith.py
"""
import os
import requests
from dotenv import load_dotenv

load_dotenv()

# -- 1. Check that all required env vars are set --------------------------------
REQUIRED_VARS = [
    "LANGCHAIN_TRACING_V2",
    "LANGCHAIN_API_KEY",
    "LANGCHAIN_PROJECT",
]

print("=" * 55)
print("  LangSmith Environment Check")
print("=" * 55)

all_set = True
for var in REQUIRED_VARS:
    value = os.getenv(var, "")
    if not value:
        print(f"  [MISSING] {var}")
        all_set = False
    else:
        # Mask API key: show first 8 chars only
        if "API_KEY" in var and len(value) > 8:
            display = value[:8] + "..."
        else:
            display = value
        print(f"  [OK] {var} = {display}")

print()

if not all_set:
    print("Fix: Set the missing variables in your .env file.")
    exit(1)

# -- 2. Direct API call to verify the key is valid ----------------------------
print("Testing LangSmith API key...")
api_key = os.getenv("LANGCHAIN_API_KEY", "")
project  = os.getenv("LANGCHAIN_PROJECT", "")

try:
    response = requests.get(
        "https://api.smith.langchain.com/api/v1/me",
        headers={"x-api-key": api_key},
        timeout=10
    )

    if response.status_code == 200:
        data = response.json()
        username = data.get("username") or data.get("email") or "unknown"
        print(f"  [OK] LangSmith connection OK -- key is valid")
        print(f"  Authenticated as: {username}")
        print(f"  Project traces will appear under: {project}")
        print()
        print("Next steps:")
        print("  1. Ensure LANGCHAIN_TRACING_V2=true in your .env")
        print("  2. Restart the server: python run_api.py")
        print("  3. Send a chat message and check https://smith.langchain.com")

    elif response.status_code in (401, 403):
        print("  [FAIL] Key is invalid or expired.")
        print("     Get a new API key at: https://smith.langchain.com/settings")
        print(f"     (HTTP {response.status_code}: {response.text[:200]})")

    else:
        print(f"  [WARN] Unexpected status {response.status_code}: {response.text[:300]}")

except requests.exceptions.ConnectionError:
    print("  [FAIL] Could not reach api.smith.langchain.com -- check your internet connection.")
except requests.exceptions.Timeout:
    print("  [FAIL] Request timed out after 10s -- LangSmith may be unreachable.")
except Exception as e:
    print(f"  [FAIL] Unexpected error: {e}")

print("=" * 55)

