#!/usr/bin/env python3
"""
API key management script.

Usage:
    python scripts/generate_keys.py create --name "my-app" --rate-limit 120
    python scripts/generate_keys.py list
"""

import argparse
import json
from src.api.auth import AuthManager


def main():
    parser = argparse.ArgumentParser(description="InferKit API Key Management")
    sub = parser.add_subparsers(dest="command")

    # Create key
    create_p = sub.add_parser("create", help="Create a new API key")
    create_p.add_argument("--name", required=True, help="Key name/description")
    create_p.add_argument("--rate-limit", type=int, default=60, help="Requests per minute")
    create_p.add_argument("--db", default="data/keys.db", help="Database path")

    # List keys
    list_p = sub.add_parser("list", help="List all API keys")
    list_p.add_argument("--db", default="data/keys.db", help="Database path")

    args = parser.parse_args()
    auth = AuthManager(db_path=args.db)

    if args.command == "create":
        raw_key, api_key = auth.create_key(args.name, args.rate_limit)
        print(f"\n{'='*60}")
        print(f"API Key Created")
        print(f"{'='*60}")
        print(f"Name:      {api_key.name}")
        print(f"Key ID:    {api_key.key_id}")
        print(f"Rate limit: {api_key.rate_limit} req/min")
        print(f"\n🔑 Raw Key (save this, won't be shown again):")
        print(f"   {raw_key}")
        print(f"{'='*60}")

    elif args.command == "list":
        keys = auth.list_keys()
        print(f"\n{'='*60}")
        print(f"API Keys ({len(keys)} total)")
        print(f"{'='*60}")
        for k in keys:
            status = "✅" if k["is_active"] else "❌"
            print(f"  {status} {k['name']} ({k['key_id']}) — {k['total_requests']} requests, {k['rate_limit']} req/min")

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
