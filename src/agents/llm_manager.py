"""
Multi-API Key & Provider LLM Client Manager
Project: NLP-05 Agentic AI for Automated Research Paper Analysis

Supports:
1. NVIDIA NIM API (Primary - OpenAI-compatible endpoint at https://integrate.api.nvidia.com/v1)
   Models: meta/llama-3.3-70b-instruct, nvidia/llama-3.1-nemotron-70b-instruct
2. Google GenAI (Fallback - google-genai SDK)
   Models: gemini-2.5-flash, gemini-1.5-flash
3. Provenance Tracking (GENUINE_LLM vs HEURISTIC_FALLBACK)
"""

import os
import time
import random
import re
import json

# Try importing OpenAI client for NVIDIA NIM
try:
    from openai import OpenAI
    _OPENAI_AVAILABLE = True
except ImportError:
    OpenAI = None
    _OPENAI_AVAILABLE = False

# Try importing Google GenAI for secondary fallback
try:
    from google import genai
    from google.genai import types as genai_types
    from google.genai import errors as genai_errors
    _GENAI_AVAILABLE = True
except ImportError:
    genai = None
    genai_types = None
    genai_errors = None
    _GENAI_AVAILABLE = False


class LLMManager:
    """
    Unified LLM Manager with NVIDIA NIM primary support,
    key rotation, model fallback, and provenance tracking.
    """
    def __init__(self, api_keys=None, preferred_models=None):
        self._load_dotenv_safe()
        
        # 1. Resolve NVIDIA API Keys (Primary)
        self.nvidia_keys = self._resolve_keys(api_keys, env_vars=["NVIDIA_API_KEY", "NVIDIA_API_KEYS", "NVAPI_KEY"])
        
        # 2. Resolve Gemini API Keys (Secondary Fallback)
        self.gemini_keys = self._resolve_keys(None, env_vars=["GEMINI_API_KEY", "GEMINI_API_KEYS", "GOOGLE_API_KEY"])

        # Models to attempt on NVIDIA NIM
        self.preferred_nvidia_models = preferred_models or [
            "nvidia/nemotron-3.5-bolt-e4b",
            "nvidia/nemotron-3.5-lightning-30b-a3b",
            "meta/muse-glimmer-30b"
        ]
        
        # Gemini fallback models
        self.preferred_gemini_models = [
            "gemini-2.5-flash",
            "gemini-1.5-flash"
        ]

        self.last_used_model = None
        self.last_provider = None
        self.last_error = None
        self._rejected_keys = set()
        self._missing_models = set()
        self.generation_mode = "HEURISTIC_FALLBACK"

        # Log active provider at initialization
        if self.nvidia_keys:
            masked = f"...{self.nvidia_keys[0][-6:]}" if len(self.nvidia_keys[0]) > 6 else "***"
            print(f"   [LLM-INIT] NVIDIA NIM Provider Active (Key: {masked}, Model: {self.preferred_nvidia_models[0]})")
        elif self.gemini_keys:
            masked = f"...{self.gemini_keys[0][-6:]}" if len(self.gemini_keys[0]) > 6 else "***"
            print(f"   [LLM-INIT] Google Gemini Fallback Provider Active (Key: {masked})")
        else:
            print(f"   [LLM-INIT] No API keys found (NVIDIA_API_KEY / GEMINI_API_KEY). Rule-based Heuristic Engine will be used.")

    @property
    def keys(self):
        """Returns any active keys (NVIDIA or Gemini) for backward compatibility."""
        return self.nvidia_keys or self.gemini_keys

    def _load_dotenv_safe(self):
        try:
            from dotenv import load_dotenv, find_dotenv
            env_file = find_dotenv(usecwd=True)
            if env_file:
                load_dotenv(env_file, override=True)
        except Exception:
            pass

    def _resolve_keys(self, custom_keys, env_vars):
        keys = []
        if custom_keys:
            if isinstance(custom_keys, str):
                keys.extend([k.strip().strip('"').strip("'") for k in custom_keys.split(",") if k.strip()])
            elif isinstance(custom_keys, list):
                keys.extend([k.strip().strip('"').strip("'") for k in custom_keys if k and isinstance(k, str) and k.strip()])

        for var in env_vars:
            val = os.environ.get(var, "")
            if val:
                for k in val.split(","):
                    cleaned = k.strip().strip('"').strip("'")
                    if cleaned and cleaned not in keys:
                        keys.append(cleaned)
        return keys

    def generate_text(self, prompt: str, system_instruction: str = None, max_retries: int = 3, max_tokens: int = 8192, timeout: float = 120.0) -> str:
        """
        Executes text generation. Tries NVIDIA NIM first, then Gemini, then returns None for Heuristic fallback.
        """
        self.last_used_model = self.last_provider = self.last_error = None
        # Try NVIDIA NIM first
        if self.nvidia_keys and _OPENAI_AVAILABLE:
            for key in self.nvidia_keys:
                if key in self._rejected_keys:
                    continue
                client = OpenAI(
                    base_url="https://integrate.api.nvidia.com/v1",
                    api_key=key,
                    timeout=timeout,
                    max_retries=0,
                )
                messages = []
                if system_instruction:
                    messages.append({"role": "system", "content": system_instruction})
                messages.append({"role": "user", "content": prompt})

                for model in self.preferred_nvidia_models:
                    if key in self._rejected_keys:
                        break
                    if (key, model) in self._missing_models:
                        continue
                    for attempt in range(max_retries):
                        try:
                            completion = client.chat.completions.create(
                                model=model,
                                messages=messages,
                                temperature=0.2,
                                top_p=0.7,
                                max_tokens=max_tokens
                            )
                            if completion and completion.choices:
                                msg = completion.choices[0].message
                                text = msg.content
                                if not text and getattr(msg, "reasoning_content", None):
                                    text = msg.reasoning_content
                                if text:
                                    self.last_used_model = model
                                    self.last_provider = "NVIDIA_NIM"
                                    self.generation_mode = "GENUINE_LLM"
                                    return text.strip()
                        except Exception as e:
                            self.last_error = f"NVIDIA NIM error ({model}): {e}"
                            status = getattr(e, "status_code", None)
                            if status == 401:
                                self._rejected_keys.add(key)
                                break
                            if status == 404:
                                self._missing_models.add((key, model))
                                break
                            if status is not None and 400 <= status < 500 and status not in (408, 409, 429):
                                break
                            if attempt + 1 < max_retries:
                                time.sleep(1.5 ** attempt)
                            continue

        # Secondary fallback: Gemini
        if self.gemini_keys and _GENAI_AVAILABLE:
            for key in self.gemini_keys:
                try:
                    client = genai.Client(api_key=key, http_options={"timeout": int(timeout * 1000)})
                    config = genai_types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        max_output_tokens=max_tokens,
                    )

                    for model in self.preferred_gemini_models:
                        try:
                            res = client.models.generate_content(
                                model=model,
                                contents=prompt,
                                config=config
                            )
                            if res and getattr(res, "text", None):
                                self.last_used_model = model
                                self.last_provider = "GOOGLE_GEMINI"
                                self.generation_mode = "GENUINE_LLM"
                                return res.text.strip()
                        except Exception as e:
                            self.last_error = f"Gemini error ({model}): {e}"
                            continue
                except Exception as e:
                    self.last_error = f"Gemini client error: {e}"
                    continue

        self.generation_mode = "HEURISTIC_FALLBACK"
        return None

    def generate_structured_json(self, prompt: str, system_instruction: str = None, max_retries: int = 3, response_schema=None, **generation_options):
        """
        Generates and parses a JSON response from the LLM with robust multi-pass error correction.
        """
        augmented_prompt = prompt + "\n\nCRITICAL: Return ONLY a valid JSON object matching the requested schema. No markdown formatting, no conversational text."
        raw_text = self.generate_text(augmented_prompt, system_instruction=system_instruction, max_retries=max_retries, **generation_options)
        
        if not raw_text:
            return None

        # Clean ```json code fence blocks anywhere in text
        cleaned = re.sub(r'```json\s*', '', raw_text, flags=re.IGNORECASE)
        cleaned = re.sub(r'```\s*', '', cleaned).strip()

        # Locate JSON block (outermost { ... } or [ ... ])
        json_obj = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if json_obj:
            cleaned = json_obj.group(0)
        else:
            json_arr = re.search(r'\[.*\]', cleaned, re.DOTALL)
            if json_arr:
                cleaned = json_arr.group(0)

        # Remove trailing commas that break standard json.loads
        cleaned = re.sub(r',\s*([\]}])', r'\1', cleaned)

        try:
            return json.loads(cleaned)
        except Exception as e:
            # Fallback 1: try ast.literal_eval for single-quoted Python-style dicts
            try:
                import ast
                val = ast.literal_eval(cleaned)
                if isinstance(val, (dict, list)):
                    return val
            except Exception:
                pass
            self.last_error = f"JSON parse error: {e}"
            return None


# Backward-compatible alias for existing agent imports
GeminiLLMManager = LLMManager
