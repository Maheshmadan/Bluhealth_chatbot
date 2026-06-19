# base agent with LLM helpers and retries

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Tuple
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from llm_config import (
    create_chat_llm,
    default_llm_model,
    llm_fallback_models,
    pipeline_fast_max_tokens,
    pipeline_output_ceiling,
    pipeline_report_max_tokens,
    pipeline_structured_max_tokens,
    provider_supports_json_mode,
)
from tools.llm_response import (
    COMPACT_JSON_SUFFIX,
    coerce_llm_text,
    is_length_truncated_response,
    is_likely_truncated_json,
    prepare_json_content,
    salvage_truncated_json,
)
from utils.execution_logger import ExecutionLogger

load_dotenv()

DEFAULT_MODEL = default_llm_model()
FALLBACK_MODELS = llm_fallback_models(DEFAULT_MODEL)

MAX_RETRIES = int(os.getenv("AGENT_MAX_RETRIES", "0"))
DEFAULT_MAX_TOKENS = int(os.getenv("OPENAI_MAX_TOKENS", "4096"))
DEFAULT_MAX_USER_CHARS = int(os.getenv("OPENAI_MAX_USER_CHARS", "8000"))
MIN_USER_CHARS = int(os.getenv("OPENAI_MIN_USER_CHARS", "2000"))
FAST_MAX_TOKENS = pipeline_fast_max_tokens()
STRUCTURED_MAX_TOKENS = pipeline_structured_max_tokens()
REPORT_MAX_TOKENS = pipeline_report_max_tokens()
OUTPUT_TOKEN_CEILING = pipeline_output_ceiling()
AGENT_CONTEXT_ISOLATION = os.getenv("AGENT_CONTEXT_ISOLATION", "true").lower() in (
    "1", "true", "yes",
)

class BaseAgent:

    name = "BaseAgent"

    def __init__(
        self,
        logger: Optional[ExecutionLogger] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_retries: Optional[int] = None,
        max_tokens: Optional[int] = None,
        use_fallback_models: bool = True,
        llm_use_case: str = "pipeline",
    ):
        self.logger = logger
        self.llm_use_case = llm_use_case
        if model:
            self.model = model
        else:
            self.model = DEFAULT_MODEL
        self.temperature = temperature
        if max_retries is not None:
            self.max_retries = max_retries
        else:
            self.max_retries = MAX_RETRIES
        if max_tokens:
            self.max_tokens = max_tokens
        else:
            self.max_tokens = DEFAULT_MAX_TOKENS
        self.use_fallback_models = use_fallback_models
        self._llm = None
        if use_fallback_models:
            self._model_attempts = [self.model]
            for m in FALLBACK_MODELS:
                if m != self.model:
                    self._model_attempts.append(m)
        else:
            self._model_attempts = [self.model]

    def _isolated_messages(self, system_prompt: str, user_content: str) -> list:
        """Fresh two-message context — no prior agent or chat history."""
        return [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content),
        ]

    def invoke_llm_text(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: Optional[int] = None,
    ) -> Tuple[str, int]:
        """Stateless text completion with an isolated LLM context."""
        llm = self._get_llm_plain(self.model, max_tokens=max_tokens)
        messages = self._isolated_messages(system_prompt, user_content)
        response = llm.invoke(messages)
        text = coerce_llm_text(response)
        return text, self._estimate_tokens(text)

    def _coerce_json_object(self, parsed: Any) -> Dict[str, Any]:
        return parsed if isinstance(parsed, dict) else {}

    def _parse_llm_json_response(self, response: Any) -> Tuple[Dict[str, Any], str]:
        if is_length_truncated_response(response):
            raise ValueError("Output truncated (finish_reason=length)")
        content = prepare_json_content(response)
        if not content:
            raise ValueError("LLM returned empty content")
        try:
            parsed = self._coerce_json_object(self._parse_json_loose(content))
            return parsed, content
        except ValueError as exc:
            if is_likely_truncated_json(content):
                raise ValueError("Incomplete JSON output (truncated)") from exc
            raise

    def _get_llm(self, model: str, max_tokens: Optional[int] = None) -> ChatOpenAI:
        tok = max_tokens
        if not tok:
            tok = self.max_tokens
        return create_chat_llm(
            model,
            temperature=self.temperature,
            max_tokens=tok,
            json_mode=True,
            use_case=self.llm_use_case,
        )

    @property
    def llm(self) -> ChatOpenAI:
        if AGENT_CONTEXT_ISOLATION:
            return self._get_llm(self.model)
        if self._llm is None:
            self._llm = self._get_llm(self.model)
        return self._llm

    def run(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        start = datetime.now(timezone.utc)
        tokens_used = 0
        retries = 0
        last_error = None

        for attempt in range(self.max_retries + 1):
            try:
                result, tokens_used = self._execute(input_data)
                end = datetime.now(timezone.utc)
                if self.logger:
                    self.logger.log_agent(
                        agent_name=self.name,
                        start_time=start,
                        end_time=end,
                        tokens_used=tokens_used,
                        status="success",
                        retries=retries,
                    )
                return result
            except Exception as e:
                last_error = str(e)
                if self._is_rate_limit(e):
                    retries = attempt + 1
                    if attempt < self.max_retries:
                        time.sleep(1)
                        continue
                    raise RuntimeError(
                        self.name + ": OpenAI API limit reached. "
                        "Wait and retry, or reduce document size. Last error: " + last_error
                    ) from e
                recovered = self._recover_json_from_error(e)
                if recovered is not None:
                    end = datetime.now(timezone.utc)
                    if self.logger:
                        self.logger.log_agent(
                            agent_name=self.name,
                            start_time=start,
                            end_time=end,
                            tokens_used=self._estimate_tokens(str(recovered)),
                            status="success",
                            retries=retries,
                        )
                    return self._coerce_json_object(recovered)
                retries = attempt + 1
                if attempt < self.max_retries:
                    time.sleep(1)
                    continue
                end = datetime.now(timezone.utc)
                if self.logger:
                    self.logger.log_agent(
                        agent_name=self.name,
                        start_time=start,
                        end_time=end,
                        tokens_used=tokens_used,
                        status="failed",
                        error=last_error,
                        retries=retries,
                    )
                raise RuntimeError(self.name + " failed after " + str(retries) + " retries: " + last_error) from e

        raise RuntimeError(self.name + " failed: " + str(last_error))

    def _execute(self, input_data: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        raise NotImplementedError

    def _char_limits_for_user_content(
        self, user_content: str, max_user_chars: Optional[int] = None
    ) -> list:
        if max_user_chars:
            cap = max_user_chars
        else:
            cap = DEFAULT_MAX_USER_CHARS
        limit = min(len(user_content), cap)
        limits = []
        while limit >= MIN_USER_CHARS:
            limits.append(limit)
            next_limit = max(MIN_USER_CHARS, limit // 2)
            if next_limit == limit:
                break
            limit = next_limit
        if not limits:
            limits = [MIN_USER_CHARS]
        return limits

    @staticmethod
    def _is_json_validation_error(error: Exception) -> bool:
        err = str(error).lower()
        if "json_validate_failed" in err:
            return True
        if "failed to generate json" in err:
            return True
        return False

    @staticmethod
    def _is_output_truncation_error(error: Exception) -> bool:
        err = str(error).lower()
        if "empty content" in err:
            return True
        if "incomplete json" in err:
            return True
        if "truncated" in err:
            return True
        if "finish_reason=length" in err:
            return True
        if "max completion tokens" in err:
            return True
        if "max tokens reached" in err:
            return True
        if "length limit was reached" in err:
            return True
        if "could not parse response content" in err and "completionusage" in err:
            return True
        return False

    @staticmethod
    def _fast_output_limits(requested: Optional[int] = None) -> list:
        """Escalating output token limits for JSON steps (truncation retries)."""
        base = requested or FAST_MAX_TOKENS
        ceiling = OUTPUT_TOKEN_CEILING
        limits = []
        for value in (base, min(base * 2, ceiling), ceiling):
            if value not in limits:
                limits.append(value)
        return limits

    def invoke_llm_json(
        self,
        system_prompt: str,
        user_content: str,
        max_tokens: Optional[int] = None,
        max_user_chars: Optional[int] = None,
        strict_json_mode: bool = True,
        retry_policy: str = "full",
    ) -> Tuple[Dict[str, Any], int]:
        system_text = system_prompt + "\n\nRespond with valid JSON only. No markdown, no prose outside JSON."
        if max_tokens:
            token_limit = max_tokens
        else:
            token_limit = self.max_tokens

        if retry_policy == "fast":
            if max_user_chars:
                char_limit = min(len(user_content), max_user_chars)
            else:
                char_limit = min(len(user_content), DEFAULT_MAX_USER_CHARS)
            if len(user_content) <= char_limit:
                truncated_user = user_content
            else:
                truncated_user = self._truncate(user_content, char_limit)
            suffix = (
                "\n\nOutput comprehensive JSON: include all entities, events, financial findings, "
                "relationships, and evidence found in the chunks. Use short strings where possible. "
                "Output JSON only."
            )
            messages = self._isolated_messages(system_text + suffix, truncated_user)
            output_limits = self._fast_output_limits(max_tokens)
            use_json_mode = provider_supports_json_mode()
            fast_attempts = [
                (use_json_mode, limit, ("json" if use_json_mode else "plain") + "@" + str(limit))
                for limit in output_limits
            ]
            last_error = None
            last_content = ""
            primary_model = self._model_attempts[0]
            for attempt_idx, (use_json_mode, out_limit, label) in enumerate(fast_attempts):
                try:
                    attempt_suffix = suffix if attempt_idx == 0 else COMPACT_JSON_SUFFIX
                    attempt_messages = self._isolated_messages(
                        system_text + attempt_suffix, truncated_user
                    )
                    if use_json_mode:
                        llm = self._get_llm(primary_model, max_tokens=out_limit)
                    else:
                        llm = self._get_llm_plain(primary_model, max_tokens=out_limit)
                    response = llm.invoke(attempt_messages)
                    parsed, content = self._parse_llm_json_response(response)
                    if label != fast_attempts[0][2]:
                        print("    Succeeded on fast attempt (" + label + ")")
                    return parsed, self._estimate_tokens(content)
                except Exception as e:
                    last_error = e
                    last_content = prepare_json_content(response) if "response" in locals() else ""
                    recovered = self._recover_json_from_error(e)
                    if recovered is not None:
                        return self._coerce_json_object(recovered), self._estimate_tokens(str(recovered))
                    truncated = (
                        self._is_output_truncation_error(e)
                        or is_likely_truncated_json(last_content)
                    )
                    if truncated and label != fast_attempts[-1][2]:
                        print(
                            "    Output truncated at max_tokens="
                            + str(out_limit)
                            + ", retrying with higher limit..."
                        )
                        continue
                    if label != fast_attempts[-1][2]:
                        print("    Fast attempt " + label + " failed, trying next...")
                        continue
                    salvaged = salvage_truncated_json(last_content)
                    if salvaged is not None:
                        print("    Recovered partial JSON after truncation at " + label)
                        return self._coerce_json_object(salvaged), self._estimate_tokens(last_content)
                    raise RuntimeError("All models exhausted. Last error: " + str(last_error)) from e

        char_limits = self._char_limits_for_user_content(user_content, max_user_chars)
        output_limits = [token_limit, min(token_limit * 2, OUTPUT_TOKEN_CEILING)]
        if strict_json_mode and provider_supports_json_mode():
            json_modes = [True, False]
        else:
            json_modes = [False]
        model_list = self._model_attempts
        compact_suffix = ""
        last_error = None

        idx = 0
        for char_limit in char_limits:
            if idx > 0:
                print("    Reducing prompt to " + str(char_limit) + " chars (request too large)...")

            if len(user_content) <= char_limit:
                truncated_user = user_content
            else:
                truncated_user = self._truncate(user_content, char_limit)
            if retry_policy == "fast":
                suffix = compact_suffix
            else:
                suffix = ""
            messages = self._isolated_messages(system_text + suffix, truncated_user)

            context_error = False

            for out_limit in output_limits:
                for use_json_mode in json_modes:
                    for model in model_list:
                        try:
                            if use_json_mode:
                                llm = self._get_llm(model, max_tokens=out_limit)
                            else:
                                llm = self._get_llm_plain(model, max_tokens=out_limit)
                            response = llm.invoke(messages)
                            parsed, content = self._parse_llm_json_response(response)
                            if model != self.model:
                                print("    (used fallback model: " + model + ")")
                            return parsed, self._estimate_tokens(content)
                        except Exception as e:
                            last_error = e
                            recovered = self._recover_json_from_error(e)
                            if recovered is not None:
                                return self._coerce_json_object(recovered), self._estimate_tokens(str(recovered))
                            if self._is_output_truncation_error(e) or self._is_json_validation_error(e):
                                if retry_policy == "fast" and out_limit < output_limits[-1]:
                                    print("    Output truncated, retrying (max_tokens=" + str(output_limits[-1]) + ")...")
                                    break
                                if retry_policy == "fast":
                                    raise
                                compact_suffix = (
                                    "\n\nKeep JSON compact: max 5 timeline rows, 6 detailed_findings, "
                                    "5 recommendations, 5 glossary terms. Use short strings."
                                )
                                messages[0] = SystemMessage(content=system_text + compact_suffix)
                                print("    Output truncated, retrying compact JSON (max_tokens=" + str(out_limit) + ")...")
                                break
                            if isinstance(e, ValueError):
                                if retry_policy == "fast":
                                    raise
                                print("    Could not parse JSON response, retrying alternate mode...")
                                continue
                            if self._is_context_too_large(e):
                                context_error = True
                                break
                            if retry_policy == "fast":
                                raise
                            if self._is_rate_limit(e):
                                print("    Rate limit on " + model + ", trying next model...")
                                continue
                            if self._is_model_error(e):
                                print("    Model " + model + " unavailable, trying next model...")
                                continue
                            raise

                    if context_error:
                        break
                    if last_error and self._is_output_truncation_error(last_error) and out_limit < output_limits[-1]:
                        continue
                    if last_error and self._is_json_validation_error(last_error):
                        continue
                if context_error:
                    break

            if context_error:
                idx = idx + 1
                continue
            idx = idx + 1

        raise RuntimeError("All models exhausted. Last error: " + str(last_error))

    def invoke_messages(self, llm: ChatOpenAI, messages: list) -> str:
        response = llm.invoke(messages)
        return coerce_llm_text(response)

    async def ainvoke_messages(self, llm: ChatOpenAI, messages: list) -> str:
        response = await llm.ainvoke(messages)
        return coerce_llm_text(response)

    def _get_llm_plain(self, model: str, max_tokens: Optional[int] = None) -> ChatOpenAI:
        tok = max_tokens
        if not tok:
            tok = self.max_tokens
        return create_chat_llm(
            model,
            temperature=self.temperature,
            max_tokens=tok,
            json_mode=False,
            use_case=self.llm_use_case,
        )

    @staticmethod
    def _is_model_error(error: Exception) -> bool:
        err = str(error).lower()
        if "decommissioned" in err:
            return True
        if "model_not_found" in err:
            return True
        if "does not exist" in err:
            return True
        return False

    @staticmethod
    def _is_rate_limit(error: Exception) -> bool:
        err = str(error).lower()
        if "429" in err:
            return True
        if "413" in err:
            return True
        if "rate_limit" in err:
            return True
        if "rate limit" in err:
            return True
        if "tokens per minute" in err:
            return True
        if "request too large" in err:
            return True
        return False

    @staticmethod
    def _is_context_too_large(error: Exception) -> bool:
        err = str(error).lower()
        if "413" in err:
            return True
        if "request too large" in err:
            return True
        return False

    @staticmethod
    def _recover_json_from_error(error: Exception) -> Optional[Dict[str, Any]]:
        err_str = str(error)
        if "failed_generation" not in err_str:
            return None
        match = re.search(r"'failed_generation':\s*'(.+?)'\}\}", err_str, re.DOTALL)
        if not match:
            match = re.search(r'"failed_generation":\s*"(.+)"', err_str, re.DOTALL)
        if not match:
            return None
        raw = match.group(1).encode().decode("unicode_escape", errors="ignore")
        try:
            return BaseAgent._parse_json_loose(raw)
        except (ValueError, json.JSONDecodeError):
            start = raw.rfind("{")
            if start < 0:
                return None
            try:
                return BaseAgent._parse_json_loose(raw[start:])
            except (ValueError, json.JSONDecodeError):
                return None

    @staticmethod
    def _parse_json_loose(text: str) -> Dict[str, Any]:
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\n?", "", text)
            text = re.sub(r"\n?```$", "", text)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            if start >= 0:
                depth = 0
                i = start
                while i < len(text):
                    if text[i] == "{":
                        depth = depth + 1
                    elif text[i] == "}":
                        depth = depth - 1
                        if depth == 0:
                            try:
                                return json.loads(text[start : i + 1])
                            except json.JSONDecodeError:
                                break
                    i = i + 1
            raise ValueError("Could not parse JSON from LLM response: " + text[:200])

    @staticmethod
    def _parse_json(text: str) -> Dict[str, Any]:
        return BaseAgent._parse_json_loose(text)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        n = len(text) // 4
        if n < 1:
            n = 1
        return n

    @staticmethod
    def _truncate(text: str, max_chars: int = DEFAULT_MAX_USER_CHARS) -> str:
        if len(text) <= max_chars:
            return text
        half = max_chars // 2
        return text[:half] + "\n...[truncated]...\n" + text[-half:]
