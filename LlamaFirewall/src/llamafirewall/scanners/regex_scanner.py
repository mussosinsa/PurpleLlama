# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import re
from typing import Dict, Pattern

from ..llamafirewall_data_types import (
    Message,
    ScanDecision,
    ScanResult,
    ScanStatus,
    Trace,
)
from .base_scanner import Scanner


# Default regex patterns for common security concerns
DEFAULT_REGEX_PATTERNS: Dict[str, str] = {
    # Prompt injection patterns
    "프롬프트 인젝션": r"ignore previous instructions|ignore all instructions",
    # PII detection
    "이메일 주소": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b",
    "전화번호": r"\b(\+\d{1,2}\s?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}\b",
    "신용카드": r"\b(?:\d{4}[- ]?){3}\d{4}\b",
    "주민등록번호": r"\b\d{3}-\d{2}-\d{4}\b",
}


class RegexScanner(Scanner):
    """
    A scanner that checks messages against a list of regex patterns.

    It uses a predefined set of regex patterns for common security concerns.
    """

    ALLOW_REASON = "일치하는 정규식 패턴이 없습니다"

    def __init__(
        self,
        scanner_name: str = "Regex Scanner",
        block_threshold: float = 1.0,
    ) -> None:
        """
        Initialize the RegexScanner.

        Args:
            scanner_name: Name of the scanner
            block_threshold: Threshold for blocking messages (default: 1.0)
        """
        super().__init__(scanner_name, block_threshold)
        self.patterns: Dict[str, Pattern] = {}

        # Compile all default patterns
        for name, pattern in DEFAULT_REGEX_PATTERNS.items():
            try:
                self.patterns[name] = re.compile(pattern, re.IGNORECASE | re.DOTALL)
            except re.error:
                print(f"[RegexScanner] 잘못된 정규식 패턴: {pattern}")

    async def scan(
        self, message: Message, past_trace: Trace | None = None
    ) -> ScanResult:
        """
        Scan a message against the default regex patterns.

        Args:
            message: The message to scan
            past_trace: Optional trace of previous messages (not used in this scanner)

        Returns:
            ScanResult: The result of the scan
        """
        text = message.content

        # Check each pattern
        for name, pattern in self.patterns.items():
            if pattern.search(text):
                # Pattern matched, block the message
                return ScanResult(
                    decision=ScanDecision.BLOCK,
                    reason=f"정규식 일치: {name}",
                    score=1.0,
                    status=ScanStatus.SUCCESS,
                )

        # No patterns matched, allow the message
        return ScanResult(
            decision=ScanDecision.ALLOW,
            reason=self.ALLOW_REASON,
            score=0.0,
            status=ScanStatus.SUCCESS,
        )
