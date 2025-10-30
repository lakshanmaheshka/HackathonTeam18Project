#!/usr/bin/env python3
"""
Test script to verify Gemini model is working
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.api_manager import configure_gemini_with_fallback
import google.generativeai as genai


def test_gemini_model():
    print("Testing Gemini Model...")
    print("=" * 50)

    try:
        # Configure Gemini
        api_key = configure_gemini_with_fallback()
        print(f"✅ Configured with API key ending in: ...{api_key[-4:]}")

        # Test model
        model = genai.GenerativeModel("gemini-2.5-flash")
        print("✅ Model created successfully")

        # Test simple generation
        response = model.generate_content(
            "Hello, can you respond with 'Test successful'?"
        )
        print(f"✅ Model response: {response.text}")

        return True

    except Exception as e:
        print(f"❌ Error: {e}")
        return False


if __name__ == "__main__":
    success = test_gemini_model()
    if success:
        print("\n🎉 Gemini model test PASSED!")
    else:
        print("\n💥 Gemini model test FAILED!")
