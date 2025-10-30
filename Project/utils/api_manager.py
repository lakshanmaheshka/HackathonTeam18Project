import os
import random
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def get_gemini_api_key():
    """
    Get a random Gemini API key from the available keys.
    This helps with load balancing and rate limit management.
    """
    api_keys = []

    # Try to get all available API keys
    for i in range(1, 5):  # Assuming you have GEMINI_API_KEY_1 to GEMINI_API_KEY_4
        key = os.getenv(f"GEMINI_API_KEY_{i}")
        if key and key.strip():
            api_keys.append(key.strip())

    # Fallback to single GEMINI_API_KEY if multiple keys not found
    if not api_keys:
        single_key = os.getenv("GEMINI_API_KEY")
        if single_key and single_key.strip():
            api_keys.append(single_key.strip())

    if not api_keys:
        raise ValueError("No Gemini API keys found in environment variables")

    # Return a random key for load balancing
    return random.choice(api_keys)


def configure_gemini():
    """
    Configure Gemini with a random API key.
    """
    import google.generativeai as genai

    api_key = get_gemini_api_key()
    genai.configure(api_key=api_key)
    return api_key


def get_all_api_keys():
    """
    Get all available API keys for fallback purposes.
    """
    api_keys = []

    # Try to get all available API keys
    for i in range(1, 5):
        key = os.getenv(f"GEMINI_API_KEY_{i}")
        if key and key.strip():
            api_keys.append(key.strip())

    # Fallback to single GEMINI_API_KEY if multiple keys not found
    if not api_keys:
        single_key = os.getenv("GEMINI_API_KEY")
        if single_key and single_key.strip():
            api_keys.append(single_key.strip())

    return api_keys


def configure_gemini_with_fallback():
    """
    Configure Gemini with fallback mechanism if one key fails.
    """
    import google.generativeai as genai

    api_keys = get_all_api_keys()

    if not api_keys:
        raise ValueError("No Gemini API keys found in environment variables")

    # Try each key until one works
    for api_key in api_keys:
        try:
            genai.configure(api_key=api_key)
            # Test the configuration by creating a model
            model = genai.GenerativeModel("gemini-2.5-flash")
            return api_key
        except Exception as e:
            print(f"Failed to configure with API key ending in ...{api_key[-4:]}: {e}")
            continue

    raise ValueError("All API keys failed to configure")
