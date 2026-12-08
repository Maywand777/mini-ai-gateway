"""A very small AI gateway: one protected endpoint in front of a language model."""

import logging
import os
import secrets
import threading
import time
import uuid
from collections import deque

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from app.model import get_model

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("gateway")


class RateLimiter:
    """Allows at most `max_requests` in any window of `window_seconds`."""

    def __init__(self, max_requests, window_seconds=60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._times = deque()
        self._lock = threading.Lock()

    def allow(self):
        with self._lock:
            now = time.monotonic()
            while self._times and now - self._times[0] >= self.window_seconds:
                self._times.popleft()
            if len(self._times) >= self.max_requests:
                return False
            self._times.append(now)
            return True


limiter = RateLimiter(int(os.getenv("RATE_LIMIT_PER_MINUTE", "10")))
app = FastAPI(title="Mini AI Gateway")


def check_access(x_api_key: str = Header(default="")):
    # The key comes from the environment, so it is never stored in the code.
    expected = os.getenv("GATEWAY_API_KEY", "")
    if not expected:
        raise HTTPException(503, "The gateway has no API key configured")
    # compare_digest takes the same time for any wrong guess (no timing leak).
    if not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        log.warning("rejected request: missing or wrong API key")
        raise HTTPException(401, "Invalid API key")
    if not limiter.allow():
        log.warning("rejected request: rate limit reached")
        raise HTTPException(429, "Too many requests", headers={"Retry-After": "60"})


class GenerateRequest(BaseModel):
    # Limits on input and output keep one request from using all the compute.
    prompt: str = Field(min_length=1, max_length=2000)
    max_new_tokens: int = Field(default=64, ge=1, le=128)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/v1/generate", dependencies=[Depends(check_access)])
def generate(body: GenerateRequest, model=Depends(get_model)):
    request_id = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    answer = model.generate(body.prompt, body.max_new_tokens)
    # Log sizes and timing only: prompts can contain personal data.
    log.info(
        "request=%s prompt_chars=%d answer_chars=%d seconds=%.2f",
        request_id, len(body.prompt), len(answer), time.perf_counter() - start,
    )
    return {"id": request_id, "model": model.name, "answer": answer}
