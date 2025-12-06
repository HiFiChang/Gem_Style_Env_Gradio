import time
import requests
import hashlib
import os
from openai import OpenAI

from typing import Optional, List, Dict, Any, Union

 
def openai_llm_inference(
        provider: str,
        model: str, 
        messages: List[dict],
        temperature: float = None, 
        stop_strs: Optional[List[str]] = None,
        max_tokens: int = None,
        api_key: str | None = None,
        base_url: str | None = None):
    
    if provider == "openai":
        client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"), base_url=base_url or os.getenv("OPENAI_BASE_URL"))
    else:
        raise ValueError(f"Invalid provider: {provider}.")
    retries = 0
    max_retries = 10
    while retries < max_retries:
        try:
            response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        stop=stop_strs,
                        temperature=temperature,
                        max_tokens=max_tokens
                    )
            output=response.choices[0].message.content
            return output
        except KeyboardInterrupt:
            print("Operation canceled by user.")
            break
        except Exception as e:
            print(f"Someting wrong:{e}. Retrying in {retries*10+10} seconds...")
            time.sleep(retries*10) 
            retries += 1
    return ''
    
    
def llm_inference(model, messages, provider, api_key: str | None = None, base_url: str | None = None):
    return openai_llm_inference(
        provider=provider,
        model=model, 
        messages=messages,
        temperature=0.7, 
        api_key=api_key,
        base_url=base_url,
    )
